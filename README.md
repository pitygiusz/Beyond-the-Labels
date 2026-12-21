# Beyond-the-Labels

Can a typed decision model (TDM) help a tabular classifier when only 8 to 64 labelled rows are available? We combine the zero-shot TDM Jev 1.13 with LightGBM and TabPFN-3.5 (averaging, a confidence cascade, and the TDM probability as a feature) and compare them on 24 datasets.

## Repository

```
report/                  LaTeX report, tables/ and figures/ are made by experiments/report_assets.py
experiments/
  btl/                   the code: data, models, TDM client, ensembles, experiment pipeline
  preprocess/            download.py gets the raw data; build.py and build_new.py turn it into data/processed/
  results/               results of all experiments and their logs
  run_experiments.py     runs the experiments
  report_assets.py       tables and figures for the report
  analyze.py, derive_results.py, prior_control.py, rounding_check.py, contamination_check.py
                         additional analyses (see the report, Section 5)
  tests/test_btl.py      tests on small synthetic data
```

## Setup

We used Python 3.12.

```bash
cd experiments
pip install -r requirements.txt
```

The experiments need two keys. Put them in `experiments/.env`:

```
OPENROUTER_API_KEY=...   # for Jev, through OpenRouter
TABPFN_TOKEN=...         # for TabPFN; accept its licence first
```

**Note for macOS.** With the pip packages, LightGBM and PyTorch (used by TabPFN) each bring their
own OpenMP library, and Python can crash with a segmentation fault when TabPFN runs after LightGBM.
If that happens, start the run with one OpenMP thread:

```bash
OMP_NUM_THREADS=1 python run_experiments.py
```

## Data

The data is not in the repository. Download it and build the processed datasets:

```bash
cd experiments
python preprocess/download.py     # raw files of all 24 datasets into data/raw/ (about 600 MB)
python preprocess/build.py        # first 12 datasets
python preprocess/build_new.py    # 12 newer datasets
```

This writes `data/processed/<name>/` with `train.csv`, `test.csv` and `meta.json` for every dataset.
The sources of all datasets are listed in `preprocess/download.py`.

## Running the experiments

With the datasets built (see Data), one command runs everything in the report: all 24 datasets,
Jev and all classifiers. At the end it prints the log loss of every method and the significance tests.

```bash
cd experiments
python run_experiments.py
```

Jev answers are saved in `tdm_cache/`, so running it again costs nothing, and an interrupted run
continues where it stopped. With `--no-cache` every Jev request is sent again.

Smaller runs:

```bash
python run_experiments.py --datasets heart adult --out results/my_run.csv
python run_experiments.py --datasets heart --no-tdm --models logreg rf lightgbm
python analyze.py results/my_run.csv      # ranks, wins and Friedman test
python report_assets.py                   # tables and figures of the report
```

`run_experiments.py --help` shows all options, for example `--offline` (only Jev answers that are
already in `tdm_cache/`).

## Tests

```bash
cd experiments
python tests/test_btl.py
```
