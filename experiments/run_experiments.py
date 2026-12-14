"""Run the full experiment grid on processed datasets.

Each dataset is a directory ``<data-dir>/<name>/`` with train/test tables and
meta.json (see ``btl.data.TabularDataset.from_directory``).

    python run_experiments.py --data-dir data/processed --datasets heart diabetes
    python run_experiments.py --data-dir data/processed --datasets heart --no-tdm --models logreg rf lightgbm
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from btl import (TDM_CLIENTS, DecisionTDM, ExperimentConfig, ExperimentRunner, TabularDataset, TDMError,
                 export_tabpfn_token, load_api_key)

HERE = Path(__file__).resolve().parent


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "results.csv",
                        help="CSV with results; finished (dataset, seed, budget) runs are skipped on rerun.")
    parser.add_argument("--models", nargs="+", default=list(defaults.standalone_models))
    parser.add_argument("--ensemble-models", nargs="+", default=None,
                        help="Base classifiers combined with the TDM (default: lightgbm tabpfn, if selected).")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(defaults.seeds))
    parser.add_argument("--budgets", nargs="+", type=int, default=list(defaults.budgets))
    parser.add_argument("--no-tdm", action="store_true", help="Standalone classifiers only.")
    parser.add_argument("--tdm", choices=sorted(TDM_CLIENTS), default="basal",
                        help="Decision model API: basal (fabryka.ai) or jev (OpenRouter).")
    parser.add_argument("--tdm-model", default=None, help="Override the model id, e.g. basal-3.0-max.")
    parser.add_argument("--offline", action="store_true", help="Use cached TDM answers only; no API calls.")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "tdm_cache")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel TDM requests.")
    parser.add_argument("--calibrator", choices=["identity", "logistic"], default=defaults.calibrator,
                        help="Recalibration of the TDM on budget rows.")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="Where to store per-run probabilities (default: results/predictions/<out name>).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export_tabpfn_token(HERE / ".env")
    ensemble_models = args.ensemble_models
    if ensemble_models is None:
        ensemble_models = [m for m in defaults.ensemble_models if m in args.models]
    config = replace(defaults, seeds=tuple(args.seeds), budgets=tuple(args.budgets),
                     standalone_models=tuple(args.models), ensemble_models=tuple(ensemble_models),
                     calibrator=args.calibrator)
    predictions_dir = args.predictions_dir or args.out.parent / "predictions" / args.out.stem

    tdm, client = None, None
    if not args.no_tdm:
        client_cls = TDM_CLIENTS[args.tdm]
        kwargs = {"model": args.tdm_model} if args.tdm_model else {}
        client = client_cls(api_key=load_api_key(HERE / ".env", client_cls.key_env),
                            cache_dir=args.cache_dir, offline=args.offline, **kwargs)
        if not args.offline:
            try:
                client.check()
            except TDMError as exc:
                raise SystemExit(f"{client.name} ({client.model}) is not answering: {exc}") from None
            logging.info("%s (%s) answered the availability check.", client.name, client.model)
        tdm = DecisionTDM(client, max_workers=args.max_workers)

    runner = ExperimentRunner(config, tdm=tdm, results_path=args.out, predictions_dir=predictions_dir)
    for name in args.datasets:
        runner.run_dataset(TabularDataset.from_directory(args.data_dir / name))
    if client is not None:
        logging.info("TDM API calls: %d, reported cost: %.6f credits.", client.api_calls, client.total_cost)
    logging.info("Results in %s", args.out)


if __name__ == "__main__":
    main()
