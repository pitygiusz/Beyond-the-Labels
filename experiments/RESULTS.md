# Results so far

Status as of 17 December 2026. All numbers come from the files in `results/`. Details are in the
project report (`../report/main.pdf`).

**Short version.** Jev 1.13, a typed decision model (TDM), is combined with TabPFN and LightGBM on
24 datasets. When Jev is recalibrated on the few labelled rows, all three combinations with TabPFN
are significantly better than TabPFN alone at 8, 16 and 32 rows (median −3 to −9 % log loss, Holm
correction). At 64 rows the difference is not significant. From 16 rows on, the gain cannot be
explained by better class rates alone; at 8 rows this is open.

## 1. Setup

| Item | Value |
|---|---|
| First 12 datasets (project plan) | Adult, Bank, Blood, Breast, California, Car, Diabetes, German, Heart, Jungle chess, Telco, Titanic |
| New 12 datasets (on Kaggle after the Jev release) | labels of the test rows not known before the release: Brazil election, Football, FDA recalls, Stack Overflow, Steam; possibly public earlier: GB road accidents, Google Play, NHANES diabetes, PakWheels, Smartphone, Tokyo rents, YRBS |
| Seeds and budgets | 11, 22, 33; 8, 16, 32, 64 labelled rows, at least 4 per class |
| Test set | 70/30 split, at most 2000 rows; Adult: official split; FDA recalls: split at the Jev release date |
| Classifiers | logistic regression, Random Forest, LightGBM, TabPFN-3.5 |
| TDM | `typesafe/jev-1.13`, zero-shot, one request per row |
| Combinations | equal averaging, weighted averaging, cascade, Jev as a feature; "(cal.)": Jev recalibrated on the labelled rows |
| Tests | two-sided Wilcoxon signed-rank on seed means, Holm within each budget (16 planned, 12 calibrated tests) |

Budget 8 covers 22 datasets, because Car and Jungle chess have too many classes for it. The planned
TDM (basal) was unavailable.

## 2. Mean log loss on all 24 datasets

| Method | 8 rows | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|
| Jev (zero-shot) | 1.006 | 0.995 | 0.995 | 0.995 |
| Jev (cal.) | 0.585 | 0.541 | 0.510 | 0.500 |
| Logistic regression | 0.733 | 0.617 | 0.547 | 0.521 |
| Random Forest | 0.620 | 0.556 | 0.524 | 0.502 |
| LightGBM | 1.010 | 0.835 | 0.745 | 0.658 |
| TabPFN-3.5 | 0.654 | 0.578 | 0.498 | 0.460 |
| TabPFN + equal averaging | **0.569** | 0.551 | 0.513 | 0.495 |
| TabPFN + weighted averaging | 0.622 | 0.552 | 0.487 | 0.452 |
| TabPFN + cascade | 0.617 | 0.556 | 0.488 | 0.455 |
| TabPFN + Jev as feature | 0.640 | 0.551 | 0.481 | 0.450 |
| TabPFN + equal averaging (cal.) | 0.586 | **0.529** | 0.481 | 0.456 |
| TabPFN + weighted averaging (cal.) | 0.605 | 0.536 | 0.478 | 0.450 |
| TabPFN + cascade (cal.) | 0.611 | 0.542 | **0.477** | **0.446** |
| LightGBM + equal averaging | 0.611 | 0.582 | 0.560 | 0.539 |
| LightGBM + weighted averaging | 0.662 | 0.606 | 0.571 | 0.525 |
| LightGBM + cascade | 0.698 | 0.636 | 0.583 | 0.536 |
| LightGBM + Jev as feature | 1.001 | 0.803 | 0.730 | 0.662 |
| LightGBM + equal averaging (cal.) | 0.615 | 0.541 | 0.496 | 0.473 |
| LightGBM + weighted averaging (cal.) | 0.635 | 0.546 | 0.504 | 0.469 |
| LightGBM + cascade (cal.) | 0.658 | 0.592 | 0.521 | 0.475 |

Jev returns probabilities of exactly 0 on some rows, which inflates its own log loss. With a floor
of 0.005 its mean is 0.764 instead of 0.995 (16 or more rows). No test of a calibrated method
changes, and one of the 64 planned tests does (`rounding_check.py`).

## 3. Change against TabPFN alone

Median change of log loss, Holm-corrected p in brackets, significant results in bold. All tests,
also for LightGBM and against Jev alone: `results/wilcoxon_holm.csv`.

| TabPFN + ... | 8 rows | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|
| equal averaging | **−11.1 % (p = 0.024)** | −4.5 % (p = 0.566) | −2.2 % (p = 1.000) | +2.5 % (p = 0.157) |
| weighted averaging | −3.5 % (p = 0.055) | −0.8 % (p = 0.388) | −0.1 % (p = 0.468) | +0.0 % (p = 0.889) |
| cascade | **−5.2 % (p = 0.015)** | −1.9 % (p = 0.388) | −1.1 % (p = 0.307) | −0.1 % (p = 0.976) |
| Jev as feature | **−1.3 % (p = 0.020)** | −0.5 % (p = 0.220) | **−1.4 % (p = 0.001)** | **−1.0 % (p = 0.043)** |
| equal averaging (cal.) | **−8.9 % (p = 0.002)** | **−6.3 % (p = 0.002)** | **−4.3 % (p = 0.013)** | −1.6 % (p = 0.320) |
| weighted averaging (cal.) | **−6.1 % (p = 0.004)** | **−2.7 % (p = 0.014)** | **−3.3 % (p = 0.013)** | −0.6 % (p = 0.320) |
| cascade (cal.) | **−5.3 % (p = 0.003)** | **−3.7 % (p < 0.001)** | **−3.0 % (p < 0.001)** | −1.1 % (p = 0.053) |

- Calibrated combinations also beat Jev alone at 16, 32 and 64 rows, so at 16 and 32 rows they are
  better than both of their parts. At 8 rows no combination is significantly better than Jev alone.
- LightGBM with averaging or the cascade is significantly better than LightGBM at every budget
  (−21 to −41 %), but the same combinations with TabPFN have a lower mean loss.
- On the first 12 datasets alone, 0 of 28 tests against TabPFN were significant. On the new 12
  alone, 13 of 28 are. The effects have a similar size in both halves; the test has more power now.

## 4. Control: class frequencies instead of Jev

Jev is replaced by a constant, the true class frequencies. The table shows the median change when
the constant is replaced by calibrated Jev in the combination with TabPFN
(`results/prior_control_tests.csv`).

| TabPFN + ... | 8 rows | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|
| equal averaging (cal.) | +1.8 % (p = 1.000) | **−4.7 % (p = 0.011)** | **−7.5 % (p < 0.001)** | **−8.2 % (p < 0.001)** |
| weighted averaging (cal.) | −2.4 % (p = 0.115) | **−2.6 % (p = 0.016)** | **−5.1 % (p < 0.001)** | **−1.1 % (p = 0.019)** |
| cascade (cal.) | −2.8 % (p = 0.062) | **−3.8 % (p = 0.002)** | **−3.9 % (p < 0.001)** | **−1.8 % (p = 0.004)** |

Without calibration, equal averaging with Jev is not significantly better than with the constant at
any budget. For LightGBM the constant alone already gives −21 to −41 %.

## 5. Conclusions

1. **RQ1.** With recalibration, the combination with TabPFN beats both parts at 16 and 32 rows.
2. **RQ2.** Recalibration matters more than the choice of method. Calibrated equal averaging has the
   best average rank at 8–32 rows, the calibrated cascade at 64 rows.
3. **Where Jev helps.** It ranks rows well on 18 of 24 datasets (AUC 0.69–0.97), but its class rate
   is often wrong, which a few labelled rows can correct. It has little signal on Blood, German,
   Google Play, Jungle chess, GB road accidents and Steam, and it hurts on Breast.
4. **Memorisation.** No sign of memorised rows on Adult, Bank, Heart and Titanic
   (`results/contamination_check.csv`, `results/contamination_heart_jev.csv`).

**Caveats.** The calibrator was designed after seeing results on the first 12 datasets, and the new
12 were added because the first results were not significant, so the p values are somewhat
optimistic. The new datasets were chosen for their everyday meaning, which favours Jev. "At least 4
rows per class" distorts class rates at small budgets.

## 6. Reproduce

`python reproduce.py` computes the final results from scratch (two API keys, about $0.75, several
hours). The separate steps, with stored Jev answers:

```bash
cd experiments
python preprocess/heart.py && python preprocess/build.py && python preprocess/build_new.py
python run_experiments.py --data-dir data/processed --tdm jev --datasets brazil steam ... --out results/jev_new.csv
python derive_results.py      # results/jev_combined.csv (first 12 datasets)
python prior_control.py       # control with class frequencies
python rounding_check.py      # sensitivity to rounded zeros
python report_assets.py       # tests, tables and figures of the report
python tests/test_btl.py
```

Data, the Jev answer cache and saved predictions are git-ignored. Logs are in `results/logs/`.
