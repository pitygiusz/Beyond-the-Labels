# Results so far

Status as of 24 December 2026. All numbers come from the files in `results/`. Details are in the
project report (`../report/main.pdf`).

**Short version.** Jev 1.13, a typed decision model (TDM), is combined with TabPFN and LightGBM on
24 datasets. When Jev is recalibrated on the few labelled rows, all three combinations with TabPFN
are significantly better than TabPFN alone at 8, 16 and 32 rows (median −3 to −9 % log loss, Holm
correction). At 64 rows the difference is not significant, and at 128 rows it is gone. From 16 rows on, the gain cannot be
explained by better class rates alone; at 8 rows this is open.

## 1. Setup

| Item | Value |
|---|---|
| First 12 datasets (project plan) | Adult, Bank, Blood, Breast, California, Car, Diabetes, German, Heart, Jungle chess, Telco, Titanic |
| New 12 datasets (on Kaggle after the Jev release) | labels of the test rows not known before the release: Brazil election, Football, FDA recalls, Stack Overflow, Steam; possibly public earlier: GB road accidents, Google Play, NHANES diabetes, PakWheels, Smartphone, Tokyo rents, YRBS |
| Seeds and budgets | 11, 22, 33; 8, 16, 32, 64 labelled rows, at least 4 per class; 128 rows added later as an extension |
| Test set | 70/30 split, at most 2000 rows; Adult: official split; FDA recalls: split at the Jev release date |
| Classifiers | logistic regression, Random Forest, LightGBM, TabPFN-3.5 |
| TDM | `typesafe/jev-1.13`, zero-shot, one request per row |
| Combinations | equal averaging, weighted averaging, cascade, Jev as a feature; "(cal.)": Jev recalibrated on the labelled rows |
| Tests | two-sided Wilcoxon signed-rank on seed means, Holm within each budget (16 planned, 12 calibrated tests) |

Budget 8 covers 22 datasets, because Car and Jungle chess have too many classes for it. The planned
TDM (basal) was unavailable.

## 2. Mean log loss on all 24 datasets

| Method | 8 rows | 16 rows | 32 rows | 64 rows | 128 rows |
|---|---|---|---|---|---|
| Jev (zero-shot) | 1.006 | 0.995 | 0.995 | 0.995 | 0.995 |
| Jev (cal.) | 0.585 | 0.541 | 0.510 | 0.500 | 0.495 |
| Logistic regression | 0.733 | 0.617 | 0.547 | 0.521 | 0.476 |
| Random Forest | 0.620 | 0.556 | 0.524 | 0.502 | 0.490 |
| LightGBM | 1.010 | 0.835 | 0.745 | 0.658 | 0.605 |
| TabPFN-3.5 | 0.654 | 0.578 | 0.498 | 0.460 | 0.433 |
| TabPFN + equal averaging | **0.569** | 0.551 | 0.513 | 0.495 | 0.483 |
| TabPFN + weighted averaging | 0.622 | 0.552 | 0.487 | 0.452 | 0.428 |
| TabPFN + cascade | 0.617 | 0.556 | 0.488 | 0.455 | 0.430 |
| TabPFN + Jev as feature | 0.640 | 0.551 | 0.481 | 0.450 | 0.428 |
| TabPFN + equal averaging (cal.) | 0.586 | **0.529** | 0.481 | 0.456 | 0.441 |
| TabPFN + weighted averaging (cal.) | 0.605 | 0.536 | 0.478 | 0.450 | 0.426 |
| TabPFN + cascade (cal.) | 0.611 | 0.542 | **0.477** | **0.446** | **0.423** |
| LightGBM + equal averaging | 0.611 | 0.582 | 0.560 | 0.539 | 0.524 |
| LightGBM + weighted averaging | 0.662 | 0.606 | 0.571 | 0.525 | 0.504 |
| LightGBM + cascade | 0.698 | 0.636 | 0.583 | 0.536 | 0.520 |
| LightGBM + Jev as feature | 1.001 | 0.803 | 0.730 | 0.662 | 0.599 |
| LightGBM + equal averaging (cal.) | 0.615 | 0.541 | 0.496 | 0.473 | 0.455 |
| LightGBM + weighted averaging (cal.) | 0.635 | 0.546 | 0.504 | 0.469 | 0.451 |
| LightGBM + cascade (cal.) | 0.658 | 0.592 | 0.521 | 0.475 | 0.456 |

Jev returns probabilities of exactly 0 on some rows, which inflates its own log loss. With a floor
of 0.005 its mean is 0.764 instead of 0.995 (16 or more rows). No test of a calibrated method
changes, and one of the 64 planned tests does (`rounding_check.py`).

## 3. Change against TabPFN alone

Median change of log loss, Holm-corrected p in brackets, significant results in bold. All tests,
also for LightGBM and against Jev alone: `results/wilcoxon_holm.csv`.

| TabPFN + ... | 8 rows | 16 rows | 32 rows | 64 rows | 128 rows |
|---|---|---|---|---|---|
| equal averaging | **−11.1 % (p = 0.024)** | −4.5 % (p = 0.566) | −2.2 % (p = 1.000) | +2.5 % (p = 0.157) | **+6.9 % (p < 0.001)** |
| weighted averaging | −3.5 % (p = 0.055) | −0.8 % (p = 0.388) | −0.1 % (p = 0.468) | +0.0 % (p = 0.889) | +0.0 % (p = 0.669) |
| cascade | **−5.2 % (p = 0.015)** | −1.9 % (p = 0.388) | −1.1 % (p = 0.307) | −0.1 % (p = 0.976) | +0.2 % (p = 0.279) |
| Jev as feature | **−1.3 % (p = 0.020)** | −0.5 % (p = 0.220) | **−1.4 % (p = 0.001)** | **−1.0 % (p = 0.043)** | −0.4 % (p = 0.211) |
| equal averaging (cal.) | **−8.9 % (p = 0.002)** | **−6.3 % (p = 0.002)** | **−4.3 % (p = 0.013)** | −1.6 % (p = 0.320) | +0.7 % (p = 0.322) |
| weighted averaging (cal.) | **−6.1 % (p = 0.004)** | **−2.7 % (p = 0.014)** | **−3.3 % (p = 0.013)** | −0.6 % (p = 0.320) | +0.1 % (p = 0.996) |
| cascade (cal.) | **−5.3 % (p = 0.003)** | **−3.7 % (p < 0.001)** | **−3.0 % (p < 0.001)** | −1.1 % (p = 0.053) | +0.0 % (p = 0.996) |

- At 128 rows no combination beats TabPFN, and raw equal averaging is significantly worse.
- Calibrated combinations also beat Jev alone from 16 rows on, so at 16 and 32 rows they are
  better than both of their parts. At 8 rows no combination is significantly better than Jev alone.
- LightGBM with averaging or the cascade is significantly better than LightGBM at every budget
  (−21 to −41 % up to 64 rows, −14 to −26 % at 128), but the same combinations with TabPFN have a lower mean loss.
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

## 5. Newer decision models

Same rows, seeds and classifiers. Median change of calibrated equal averaging against TabPFN
(`results/tdm_comparison.csv`, `results/tdm_comparison_b128.csv`), significant results in bold.

| Decision model | Log loss alone | 8 rows | 16 rows | 32 rows | 64 rows | 128 rows |
|---|---|---|---|---|---|---|
| Jev 1.13 | 0.995 | **−8.9 %** | **−6.3 %** | **−4.3 %** | −1.6 % | +0.7 % |
| Jev 1.16 | 0.633 | **−9.5 %** | **−7.0 %** | **−5.4 %** | **−2.3 %** | +0.6 % |
| Gemini Decision 2 | 0.447 | **−23.0 %** | **−17.6 %** | **−14.3 %** | **−11.8 %** | **−5.8 %** |
| *Without Titanic, Heart, Diabetes:* Jev 1.13 | 1.052 | **−7.4 %** | **−4.7 %** | **−4.3 %** | −1.5 % | +0.7 % |
| Jev 1.16 | 0.642 | **−9.5 %** | **−6.0 %** | **−5.4 %** | −2.8 % | +0.4 % |
| Gemini Decision 2 | 0.456 | **−20.5 %** | **−17.3 %** | **−12.4 %** | **−8.7 %** | **−5.6 %** |

## 6. Memorisation

Share of correct answers, chance is 25 % (`results/memorisation_*.csv`). Bold: significantly better
than chance and than a classifier trained for the same task.

| Test | Dataset | Jev 1.13 | Jev 1.16 | Gemini | Classifier |
|---|---|---|---|---|---|
| Which row is the original? | Titanic | 24 % | **79 %** | **95 %** | 32 % |
| | Heart | 25 % | 31 % | **87 %** | 27 % |
| | Diabetes | 17 % | **71 %** | **79 %** | 17 % |
| | German | 28 % | **42 %** | 35 % | 20 % |
| Which row comes next? | Titanic | 29 % | 30 % | **70 %** | 25 % |
| | Diabetes | 26 % | **41 %** | **52 %** | 19 % |

No other dataset (10 in the first test, 12 in the second) gave a significant result. Jev 1.13 shows
no sign of memorised rows in any test. Gemini knows at least Titanic, Heart and Diabetes, so its
results are probably too optimistic. Not detecting memorisation does not prove its absence.

## 7. Conclusions

1. **RQ1.** With recalibration, the combination with TabPFN beats both parts at 16 and 32 rows.
2. **RQ2.** Recalibration matters more than the choice of method. Calibrated equal averaging has the
   best average rank at 8–32 rows, the calibrated cascade at 64 rows.
3. **Where Jev helps.** It ranks rows well on 18 of 24 datasets (AUC 0.69–0.97), but its class rate
   is often wrong, which a few labelled rows can correct. It has little signal on Blood, German,
   Google Play, Jungle chess, GB road accidents and Steam, and it hurts on Breast.
4. **Memorisation.** None found for Jev 1.13, but both newer models recognise rows of popular
   benchmarks. The conclusions hold without these datasets.

**Caveats.** The calibrator was designed after seeing results on the first 12 datasets, and the new
12 were added because the first results were not significant, so the p values are somewhat
optimistic. The new datasets were chosen for their everyday meaning, which favours Jev. "At least 4
rows per class" distorts class rates at small budgets.

## 8. Reproduce

`python reproduce.py` computes the final results from scratch (two API keys, about $0.75, several
hours). The separate steps, with stored Jev answers:

```bash
cd experiments
python preprocess/heart.py && python preprocess/build.py && python preprocess/build_new.py
python run_experiments.py --data-dir data/processed --tdm jev --datasets brazil steam ... --out results/jev_new.csv
python derive_results.py      # results/jev_combined.csv (first 12 datasets)
python prior_control.py       # control with class frequencies
python rounding_check.py      # sensitivity to rounded zeros
python run_other_tdm.py --tdm-model typesafe/jev-1.16 --out results/jev116.csv   # newer models
python memorisation_tests.py quiz nextrow --tdm-model typesafe/jev-1.13          # memorisation
python report_assets.py       # tests, tables and figures of the report
python tests/test_btl.py
```

Data, the Jev answer cache and saved predictions are git-ignored. Logs are in `results/logs/`.
