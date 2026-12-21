"""Run the experiments: every method of Table 3 for each dataset, seed and budget.

Build the datasets first (python preprocess/build.py and python preprocess/build_new.py).

    python run_experiments.py                                   # everything in the report (all 24 datasets)
    python run_experiments.py --datasets heart adult --out results/my_run.csv
    python run_experiments.py --datasets heart --no-tdm --models logreg rf lightgbm

Needs OPENROUTER_API_KEY (for Jev) and TABPFN_TOKEN in the environment or in experiments/.env.
Jev answers are cached in tdm_cache/, so a rerun costs nothing; --no-cache sends every request again.
A full run without the cache sends about 37,700 requests (about $0.75) and takes several hours.
Finished (dataset, seed, budget) runs in --out are skipped, so an interrupted run can be continued.
At the end the log loss of every method and the significance tests are printed.
"""
import argparse
import logging
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

from analyze import method_label, per_dataset
from btl import (TDM_SETTINGS, DecisionClient, DecisionTDM, ExperimentConfig, ExperimentRunner, TabularDataset,
                 TDMError, export_tabpfn_token, load_api_key)
from report_assets import BUDGETS, CALIBRATED, PLANNED, name, test_rows

HERE = Path(__file__).resolve().parent


def print_summary(path):
    """Log loss of every method and, for a full run, the Wilcoxon tests with Holm correction."""
    results = pd.read_csv(path)
    results["model"] = results.apply(method_label, axis=1)
    cell = results.groupby(["budget", "dataset", "model"]).log_loss
    mean = cell.mean().groupby(["budget", "model"]).mean().unstack(0)
    std = cell.std().groupby(["budget", "model"]).mean().unstack(0)
    table = mean.map("{:.3f}".format) + " ± " + std.map("{:.3f}".format)
    print("\nLog loss (mean over datasets ± standard deviation across seeds)")
    print(table.rename(index=name).to_string())

    # The tests compare each combination with Jev and with its classifier, at every budget.
    if not {"TDM", "lightgbm", "tabpfn"} <= set(results.model) or set(results.budget) != set(BUDGETS):
        return
    for title, methods in (("planned", PLANNED), ("calibrated", CALIBRATED)):
        tests = test_rows(per_dataset(results, "log_loss"), methods)
        print(f"\nWilcoxon tests with Holm correction, {title} combinations against their parts")
        print(tests.round(4).to_string(index=False))


def main():
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data" / "processed")
    parser.add_argument("--datasets", nargs="+", default=None, help="Default: every dataset in --data-dir.")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "results.csv",
                        help="CSV with results; finished (dataset, seed, budget) runs are skipped on rerun.")
    parser.add_argument("--models", nargs="+", default=list(defaults.standalone_models))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(defaults.seeds))
    parser.add_argument("--budgets", nargs="+", type=int, default=list(defaults.budgets))
    parser.add_argument("--no-tdm", action="store_true", help="Standalone classifiers only.")
    parser.add_argument("--tdm", choices=sorted(TDM_SETTINGS), default="jev",
                        help="Decision model API: jev (OpenRouter) or basal (fabryka.ai).")
    parser.add_argument("--tdm-model", default=None, help="Override the model id, e.g. basal-3.0-max.")
    parser.add_argument("--offline", action="store_true", help="Use cached TDM answers only; no API calls.")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "tdm_cache")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write cached TDM answers.")
    parser.add_argument("--calibrator", choices=["identity", "logistic"], default=defaults.calibrator,
                        help="Recalibration of the TDM on budget rows.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export_tabpfn_token(HERE / ".env")
    if "tabpfn" in args.models and not os.getenv("TABPFN_TOKEN"):
        raise SystemExit("TABPFN_TOKEN is not set (environment or experiments/.env).")

    datasets = args.datasets
    if datasets is None:
        datasets = sorted(p.name for p in args.data_dir.iterdir() if (p / "meta.json").is_file())

    # LightGBM and TabPFN are combined with the TDM, if they are among the selected models.
    ensemble_models = [m for m in defaults.ensemble_models if m in args.models]
    config = replace(defaults, seeds=tuple(args.seeds), budgets=tuple(args.budgets),
                     standalone_models=tuple(args.models), ensemble_models=tuple(ensemble_models),
                     calibrator=args.calibrator)
    # Probabilities of every run are saved next to the results, e.g. results/predictions/my_run/.
    predictions_dir = args.out.parent / "predictions" / args.out.stem

    tdm = None
    client = None
    if not args.no_tdm:
        key = load_api_key(HERE / ".env", TDM_SETTINGS[args.tdm]["key_env"])
        cache_dir = None if args.no_cache else args.cache_dir
        try:
            client = DecisionClient(args.tdm, api_key=key, model=args.tdm_model, cache_dir=cache_dir,
                                    offline=args.offline)
            if not args.offline:
                client.check()
                logging.info("%s (%s) answered the availability check.", client.name, client.model)
        except TDMError as exc:
            raise SystemExit(f"{args.tdm} is not available: {exc}") from None
        tdm = DecisionTDM(client)

    runner = ExperimentRunner(config, tdm=tdm, results_path=args.out, predictions_dir=predictions_dir)
    for dataset in datasets:
        runner.run_dataset(TabularDataset.from_directory(args.data_dir / dataset))
    if client is not None:
        logging.info("TDM API calls: %d, reported cost: %.6f credits.", client.api_calls, client.total_cost)
    if args.out.is_file():
        logging.info("Results in %s", args.out)
        print_summary(args.out)


if __name__ == "__main__":
    main()
