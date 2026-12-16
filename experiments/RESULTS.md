# Results so far

Status as of 14 December 2026. All numbers come from the files in `results/`; the commands to
reproduce them are at the end.

**Short version.** The planned TDM (basal) was unavailable, so all runs use **Jev 1.13**
(TypeSafe, via OpenRouter) as the typed decision model. Combining Jev with TabPFN lowers log
loss at 8–16 labelled rows on most datasets and makes no difference at 64 rows. No improvement
over TabPFN is statistically significant after correction for multiple comparisons. With
LightGBM, averaging and the cascade are significantly better than both LightGBM and Jev at 32–64
rows, but still worse than TabPFN alone. At 8 rows, most of the mean gain with TabPFN is also
obtained by averaging with constant class frequencies instead of Jev. Recalibrating Jev on the
labelled rows, an extension we added during the study, removes the harm on German and reduces it
on Breast. It still has to be confirmed on data it was not developed on.

---

## 1. Setup in brief

| Item | Value |
|---|---|
| Datasets | the 12 from the plan: Adult, Bank, Blood, Breast, California, Car, Diabetes, German, Heart, Jungle chess, Telco, Titanic |
| Seeds | 11, 22, 33 |
| Label budgets | 8, 16, 32, 64 rows: nested stratified subsets of a 128-row pool, at least 4 rows per class |
| Validation | stratified 4-fold split of the budget rows, shared by all methods; used to choose `w` and `τ` |
| Test set | fixed stratified 70/30 split (official split for Adult); capped at 2000 rows (see §2) |
| Classifiers | Logistic regression, Random Forest, LightGBM, TabPFN-3.5 (weights `tabpfn-v3.5-20260909`) |
| TDM | `typesafe/jev-1.13` (snapshot `jev-1.13-20260917`), zero-shot, one request per row |
| Combinations | equal averaging (w = 0.5), weighted averaging (w ∈ {0, .25, .5, .75, 1}), confidence cascade (τ ∈ {.5, …, 1}), TDM probability as a feature; each with LightGBM and with TabPFN |
| Primary metric | log loss; Brier score and balanced accuracy also recorded |

## 2. Deviations from the project plan

1. **Jev instead of basal.** The fabryka.ai engine returned HTTP 503 for `basal-2.0-max` ("not
   enabled yet") and for `basal-3.0-max` ("Basal engine is unavailable") on 13–14 December. The
   pipeline supports both (`--tdm basal|jev`), so basal can be run as soon as it is back.
2. **Test sets capped at 2000 rows** for Adult (of 16 281), Bank (13 564), Jungle chess (13 446),
   California (6 192) and Telco (2 113): a fixed stratified sample, chosen to fit the API budget.
   Full sizes are recorded in each `meta.json`.
3. **Budget 8 is skipped for Car (4 classes) and Jungle chess (3 classes)**: with at least 4 rows
   per class it cannot be met. Tests at budget 8 therefore use 10 datasets.
4. **Data decisions not fixed in the plan:**
   - Diabetes: zeros in glucose, blood pressure, skin fold, insulin and BMI treated as missing,
     like the zeros in Heart.
   - California: positive class = median house value above the dataset median ($179,700).
   - Jungle chess: the TDM gets a written description ("White has a panther on file 7, rank 4");
     the classifiers get the numeric codes.
5. **Data sources:**
   - Diabetes from OpenML (id 37); Kaggle refused the download.
   - Titanic from a CC0 copy of the competition `train.csv` (891 rows); the competition data
     needs the rules to be accepted.
   - Jungle chess from OpenML (id 41027); California and Breast from scikit-learn.
6. **LightGBM settings lowered for tiny data** (`min_child_samples=2`, `min_data_in_bin=1`):
   with the library defaults it makes no split on 8–64 rows. No other tuning was done.
7. **Additions beyond the plan**, reported separately:
   - recalibration of the TDM on the budget rows (§3);
   - a test for row-level memorisation of the datasets by the TDM: scoring jittered rows of
     Adult, Bank and Titanic changed nothing (`results/contamination_check.csv`).

## 3. Results

Mean log loss, averaged over seeds per dataset and then over datasets; budget 8 covers 10
datasets. Source: `results/jev_combined.csv`. "(cal.)" means Jev was first recalibrated on the
budget rows: p = softmax(t · log p_Jev + b), penalised towards t = 1, b = 0, so with few rows Jev
stays almost unchanged and with more rows its bias and confidence are corrected (down to t = 0,
Jev ignored). The Friedman test rejects equal performance at every budget (p < 1e-8).

| Method | 8 rows | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|
| Jev (zero-shot) | 0.695 | 0.724 | 0.724 | 0.724 |
| Jev, calibrated | 0.585 | 0.579 | 0.549 | 0.536 |
| Logistic regression | 0.727 | 0.648 | 0.532 | 0.495 |
| Random Forest | 0.598 | 0.584 | 0.547 | 0.493 |
| LightGBM | 0.970 | 0.868 | 0.740 | 0.666 |
| TabPFN-3.5 | 0.653 | 0.622 | 0.509 | 0.453 |
| TabPFN + equal averaging | **0.564** | 0.575 | 0.529 | 0.500 |
| TabPFN + weighted averaging | 0.613 | 0.580 | 0.497 | 0.451 |
| TabPFN + cascade | 0.619 | 0.583 | 0.495 | 0.449 |
| TabPFN + Jev as feature | 0.639 | 0.586 | 0.494 | **0.442** |
| TabPFN + equal averaging (cal.) | 0.574 | **0.556** | 0.502 | 0.467 |
| TabPFN + weighted averaging (cal.) | 0.609 | 0.569 | **0.490** | 0.451 |
| TabPFN + cascade (cal.) | 0.619 | 0.576 | 0.491 | 0.446 |
| LightGBM + equal averaging | 0.597 | 0.584 | 0.541 | 0.521 |
| LightGBM + weighted averaging | 0.622 | 0.594 | 0.553 | 0.506 |
| LightGBM + cascade | 0.642 | 0.647 | 0.565 | 0.517 |
| LightGBM + Jev as feature | 0.937 | 0.831 | 0.735 | 0.663 |
| LightGBM + equal averaging (cal.) | 0.600 | 0.562 | 0.507 | 0.482 |
| LightGBM + weighted averaging (cal.) | 0.615 | 0.574 | 0.522 | 0.479 |
| LightGBM + cascade (cal.) | 0.648 | 0.618 | 0.537 | 0.483 |

## 4. Statistical comparison

Wilcoxon signed-rank test across datasets on the mean over seeds. p values are **uncorrected**;
the plan asks for Holm correction.

| Budget | Comparison | Wins | Median change of log loss | p |
|---|---|---|---|---|
| 8 | TabPFN + equal averaging (cal.) vs TabPFN | 8/10 | −10.9 % | 0.064 |
| 8 | TabPFN + equal averaging (cal.) vs RF | 8/10 | −5.0 % | 0.105 |
| 8 | TabPFN + cascade (cal.) vs TabPFN | 8/10 | −5.7 % | 0.039 |
| 8 | TabPFN + equal averaging vs TabPFN | 8/10 | −14.2 % | 0.160 |
| 8 | TabPFN + weighted averaging vs TabPFN | 8/10 | −4.3 % | 0.027 |
| 16 | TabPFN + equal averaging (cal.) vs TabPFN | 8/12 | −7.1 % | 0.092 |
| 16 | TabPFN + cascade (cal.) vs TabPFN | 9/12 | −4.9 % | 0.016 |
| 16 | TabPFN + equal averaging vs TabPFN | 7/12 | −8.2 % | 0.301 |
| 32 | TabPFN + equal averaging (cal.) vs TabPFN | 8/12 | −4.1 % | 0.301 |
| 32 | TabPFN + cascade (cal.) vs TabPFN | 10/12 | −2.4 % | 0.034 |
| 32 | TabPFN + Jev as feature vs TabPFN | 9/12 | −2.0 % | 0.042 |
| 64 | TabPFN + equal averaging (cal.) vs TabPFN | 6/12 | −0.4 % | 0.970 |
| 64 | TabPFN + equal averaging vs TabPFN | 4/12 | +2.5 % | 0.077 |
| 64 | TabPFN + equal averaging (cal.) vs TabPFN + equal averaging | 11/12 | −3.7 % | 0.002 |

**Reading.**

- No comparison against TabPFN or RF stays below 0.05 after Holm correction.
- LightGBM + averaging (equal or weighted) and LightGBM + cascade are significantly better than
  LightGBM at every budget, and also better than Jev at 32 and 64 rows (Holm-corrected
  p ≤ 0.031). All tests: `results/wilcoxon_holm.csv`.
- With 10–12 datasets the test has little power: winning on 8 of 10 gives p ≈ 0.03–0.16.
- The calibrator was designed after seeing these test results. Its p values are therefore
  optimistic, even though its strength was fixed in advance.

## 5. Conclusions so far

1. **RQ1 (does the combination beat both models alone?).**
   - At 8–16 rows the combination with TabPFN lowers log loss on most datasets: median −11 % at
     8 rows and −7 % at 16 rows (calibrated equal averaging).
   - At 64 rows there is no difference.
   - None of these effects is statistically significant.
   - The combination with LightGBM does beat both of its parts significantly at 32–64 rows, but
     TabPFN alone is better still.
   - Jev alone is the best method on Adult and Bank at 8 rows.
2. **RQ2 (which combination works best?).**
   - With the raw TDM it depends on the budget: equal averaging at 8–16 rows; cascade, weighted
     averaging or Jev as a feature at 32–64 rows.
   - Weighted averaging chosen on 8 out-of-fold rows is noisy and often worse than w = 0.5.
   - LightGBM is a weak base at these budgets, so its combinations "win" easily.
3. **Where Jev helps.**
   - It helps where world knowledge maps to the features: Adult, Bank, Heart, Telco, Titanic.
   - The gain on Blood at 8 rows is not knowledge: Jev cannot rank the donors (AUC 0.50). It only
     predicts a realistic, low donation rate.
   - It hurts where it has no signal or misreads the features: German, Breast, Jungle chess.
   - Recalibration on the budget rows removes the harm on German and reduces it on Breast. TabPFN + calibrated Jev with
     equal averaging is the only method in the top ranks at every budget.
4. **Effect of the per-class minimum.** "At least 4 rows per class" turns budget 8 on imbalanced
   data into 50/50 samples, for example 4 + 4 rows on Bank, where 12 % are positive. All
   classifiers and the calibrator learn this wrong class rate; zero-shot Jev does not. A
   control (`prior_control.py`) confirms the effect: averaging TabPFN with the constant class
   frequencies of the train split lowers the mean log loss at 8 rows from 0.653 to 0.579, against
   0.564 with Jev. We keep the plan's rule and report it as a limitation.
5. **Contamination.** There is no evidence of memorised rows on Adult, Bank and Titanic.
   Dataset-level knowledge cannot be ruled out.

## 6. Open questions and options

- **Confirm on unseen data.** Freeze the calibrated equal-averaging method as it is and test it
  on data it was not developed on:
  - newer datasets, e.g. Kaggle Playground episodes released after September 2026, which are
    synthetic rows with real-world structure;
  - basal, once it is back;
  - more seeds, which is the weakest option because the datasets stay the same.
- **basal.** Re-check availability. Then run the full grid with `--tdm basal --tdm-model
  basal-3.0-max`, or ask the team whether 3.0 replaces 2.0 in the report.
- **Statistics.** Add Wilcoxon–Holm post-hoc tests and critical-difference diagrams to
  `analyze.py`.
- **Prompt sensitivity.** German may depend on the question wording. Any change must be decided
  up front for all datasets, not tuned on test results.
- **Budget 8 for multi-class datasets.** Keep it skipped, or lower the minimum for them.
- **Latency and cost** of the cascade are recorded (`tdm_call_rate`, `mean_latency_ms`) but not
  analysed yet.

## 7. Reproduce

```bash
cd experiments
python preprocess/heart.py && python preprocess/build.py      # raw data: see script docstrings
python run_experiments.py --data-dir data/processed --tdm jev --datasets heart ... --out results/jev_all.csv
python run_experiments.py ... --tdm jev --offline --models lightgbm tabpfn --out results/jev_idcal.csv
python contamination_check.py --datasets adult bank titanic
python analyze.py results/jev_combined.csv              # table in §3
python tests/test_btl.py
```

TDM answers are cached in `tdm_cache/`, and `--offline` reruns without API calls. Per-run
probabilities of the calibrated run are in `results/predictions/jev_idcal/`, so new combinations can be
evaluated without retraining. Data, cache and predictions are git-ignored.
