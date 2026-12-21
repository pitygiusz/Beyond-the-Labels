"""Ways to combine a tabular classifier with a TDM (Section 4.1) and their tuning (Section 4.2).

p_tab is the classifier, p_tdm the decision model, both (n, K). weight is the share of the TDM:
p = (1 - weight) * p_tab + weight * p_tdm.
"""
import numpy as np

from .metrics import log_loss


def weighted_average(p_tab, p_tdm, weight):
    """Returns the probabilities and, for every row, whether the TDM was needed."""
    p = (1.0 - weight) * p_tab + weight * p_tdm
    # With weight 0 the TDM is not needed for any row, otherwise it is needed for every row.
    tdm_used = np.full(len(p), weight > 0)
    return p, tdm_used


def confidence_cascade(p_tab, p_tdm, threshold, mix=0.5):
    """Keep the classifier when its top probability >= threshold, otherwise average it with the TDM."""
    unsure = p_tab.max(axis=1) < threshold
    averaged = (1.0 - mix) * p_tab + mix * p_tdm
    p = p_tab.copy()
    p[unsure] = averaged[unsure]
    return p, unsure


def combine(method, p_tab, p_tdm, value, mix=0.5):
    """method "cascade" uses value as the threshold, anything else uses it as the weight."""
    if method == "cascade":
        return confidence_cascade(p_tab, p_tdm, value, mix)
    return weighted_average(p_tab, p_tdm, value)


def choose_value(method, candidates, y, p_tab, p_tdm, mix=0.5):
    """Pick the value with the lowest validation log loss; ties go to fewer TDM calls, then to the smaller value.

    Returns the chosen value and its validation log loss.
    """
    losses = []
    calls = []
    for value in candidates:
        p, tdm_used = combine(method, p_tab, p_tdm, value, mix)
        losses.append(log_loss(y, p))
        calls.append(int(tdm_used.sum()))
    best_loss = min(losses)

    chosen = None
    for i, value in enumerate(candidates):
        if not np.isclose(losses[i], best_loss, rtol=1e-9, atol=1e-12):
            continue
        if chosen is None or calls[i] < calls[chosen] or (calls[i] == calls[chosen] and value < candidates[chosen]):
            chosen = i
    return float(candidates[chosen]), losses[chosen]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TDMCalibrator:
    """Logistic calibrator: L2 logistic regression on log p_tdm, fitted on the labelled rows."""

    def __init__(self, C=1.0, eps=1e-4):
        self.C = C
        self.eps = eps

    def features(self, p_tdm):
        return np.log(np.clip(np.asarray(p_tdm, dtype=float), self.eps, 1.0))

    def fit(self, p_tdm, y):
        from sklearn.linear_model import LogisticRegression
        self.n_classes_ = np.asarray(p_tdm).shape[1]
        self.model_ = LogisticRegression(C=self.C, max_iter=5000)
        self.model_.fit(self.features(p_tdm), np.asarray(y, dtype=int))
        return self

    def transform(self, p_tdm):
        raw = self.model_.predict_proba(self.features(p_tdm))
        # A class that was missing from the labelled rows gets probability 0.
        out = np.zeros((len(raw), self.n_classes_))
        out[:, self.model_.classes_] = raw
        return out


class IdentityPriorCalibrator:
    """Identity-prior calibrator: p = softmax(t * log p_tdm + b).

    Fitted by log likelihood with the penalty strength * ((t - 1)^2 + |b|^2), so with few rows
    the TDM stays almost unchanged (t = 1, b = 0).
    """

    def __init__(self, strength=1.0, eps=1e-4):
        self.strength = strength
        self.eps = eps

    def logits(self, p_tdm):
        return np.log(np.clip(np.asarray(p_tdm, dtype=float), self.eps, 1.0))

    def fit(self, p_tdm, y):
        from scipy.optimize import minimize
        z = self.logits(p_tdm)
        y = np.asarray(y, dtype=int)
        n, k = z.shape
        onehot = np.eye(k)[y]

        # theta = [t, b_1, ..., b_K]. Returns the penalised negative log likelihood and its gradient.
        def objective(theta):
            t = theta[0]
            b = theta[1:]
            p = softmax(t * z + b)
            nll = -np.sum(np.log(np.clip(p[np.arange(n), y], 1e-15, 1)))
            penalty = self.strength * ((t - 1) ** 2 + np.sum(b ** 2))

            # Gradient of the log likelihood with respect to the logits is p - onehot.
            diff = p - onehot
            grad_t = np.sum(diff * z) + 2 * self.strength * (t - 1)
            grad_b = diff.sum(axis=0) + 2 * self.strength * b
            return nll + penalty, np.concatenate([[grad_t], grad_b])

        start = np.concatenate([[1.0], np.zeros(k)])  # t = 1, b = 0: the TDM unchanged
        bounds = [(0.0, None)] + [(None, None)] * k     # t >= 0
        result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds)
        self.temperature_ = float(result.x[0])
        self.bias_ = result.x[1:]
        return self

    def transform(self, p_tdm):
        return softmax(self.temperature_ * self.logits(p_tdm) + self.bias_)


def make_calibrator(kind="identity", strength=1.0):
    """"identity": IdentityPriorCalibrator(strength), "logistic": TDMCalibrator(C=strength)."""
    if kind == "identity":
        return IdentityPriorCalibrator(strength)
    if kind == "logistic":
        return TDMCalibrator(strength)
    raise ValueError(f"Unknown calibrator {kind!r}.")


def calibrated_out_of_fold(p_tdm, y, folds, kind="identity", strength=1.0):
    """Calibrated TDM probabilities where no row is calibrated with its own label."""
    out = np.full(np.asarray(p_tdm).shape, np.nan)
    for train_pos, val_pos in folds:
        calibrator = make_calibrator(kind, strength).fit(p_tdm[train_pos], y[train_pos])
        out[val_pos] = calibrator.transform(p_tdm[val_pos])
    return out


def tdm_feature_block(p_tdm):
    """Binary: one column with p(positive). Multiclass: one column per class."""
    p_tdm = np.asarray(p_tdm, dtype=float)
    if p_tdm.shape[1] == 2:
        return p_tdm[:, [1]]
    return p_tdm


class TDMFeatureClassifier:
    """A tabular classifier with the TDM probability as an extra feature."""

    def __init__(self, base):
        self.base = base

    def fit(self, X, y, p_tdm):
        self.base.fit(X, y, extra=tdm_feature_block(p_tdm))
        return self

    def predict_proba(self, X, p_tdm):
        return self.base.predict_proba(X, extra=tdm_feature_block(p_tdm))
