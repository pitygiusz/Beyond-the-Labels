"""Compute the final results of the report from scratch.

    pip install -r requirements.txt
    python reproduce.py

Needs OPENROUTER_API_KEY and TABPFN_TOKEN in the environment or in experiments/.env.
Downloads the 24 datasets, asks Jev about every row, trains and evaluates all methods,
writes results/final_results.csv and prints the log loss table and the significance tests.
Nothing is read from earlier runs. One run sends about 37,700 paid requests (about $0.75).
"""
from __future__ import annotations

import io
import logging
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests

from analyze import method_label, per_dataset
from btl import (DecisionTDM, ExperimentRunner, JevClient, TabularDataset, TDMError, export_tabpfn_token,
                 load_api_key)
from preprocess import build, build_new, heart
from report_assets import CALIBRATED, PLANNED, name, test_rows

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "final_results.csv"
UCI = "https://archive.ics.uci.edu/static/public/"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {  # diabetes, jungle, california and breast are downloaded by scikit-learn
    "adult": UCI + "2/adult.zip",
    "bank": UCI + "222/bank+marketing.zip",
    "blood": UCI + "176/blood+transfusion+service+center.zip",
    "car": UCI + "19/car+evaluation.zip",
    "german": UCI + "144/statlog+german+credit+data.zip",
    "heart": KAGGLE + "fedesoriano/heart-failure-prediction",
    "telco": KAGGLE + "blastchar/telco-customer-churn",
    "titanic": KAGGLE + "yasserh/titanic-dataset",
}  # the twelve newer datasets are downloaded by preprocess/build_new.py
DATASETS = sorted([*build.BUILDERS, "heart", *build_new.BUILDERS])


def prepare_data(root: Path) -> None:
    """Download the raw files and build <root>/processed/<dataset>/."""
    for dataset, url in SOURCES.items():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        folder = root / "raw" / dataset
        zipfile.ZipFile(io.BytesIO(response.content)).extractall(folder)
        for inner in folder.glob("*.zip"):  # Bank is a zip inside a zip
            zipfile.ZipFile(inner).extractall(folder)
    for module in (build, build_new.build):  # build_new imports build under its own name
        module.RAW, module.OUT = root / "raw", root / "processed"
    heart.RAW, heart.OUT = root / "raw" / "heart" / "heart.csv", root / "processed" / "heart"
    heart.main()
    for builder in [*build.BUILDERS.values(), *build_new.BUILDERS.values()]:
        builder()


def report(results: pd.DataFrame) -> None:
    results = results.assign(model=results.apply(method_label, axis=1))
    cell = results.groupby(["budget", "dataset", "model"]).log_loss
    mean = cell.mean().groupby(["budget", "model"]).mean().unstack(0)
    std = cell.std().groupby(["budget", "model"]).mean().unstack(0)
    table = mean.map("{:.3f}".format) + " ± " + std.map("{:.3f}".format)
    print("\nLog loss (mean over datasets ± standard deviation across seeds)")
    print(table.rename(index=name).to_string())
    for title, methods in (("planned", PLANNED), ("calibrated", CALIBRATED)):
        tests = test_rows(per_dataset(results, "log_loss"), methods)
        print(f"\nWilcoxon tests with Holm correction, {title} combinations against their parts")
        print(tests.round(4).to_string(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    export_tabpfn_token(HERE / ".env")
    if not os.getenv("TABPFN_TOKEN"):
        raise SystemExit("TABPFN_TOKEN is not set.")
    try:
        client = JevClient(api_key=load_api_key(HERE / ".env", JevClient.key_env))
        client.check()
    except TDMError as exc:
        raise SystemExit(f"Jev is not available: {exc}") from None
    runner = ExperimentRunner(tdm=DecisionTDM(client))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        prepare_data(Path(tmp))
        for dataset in DATASETS:
            rows += runner.run_dataset(TabularDataset.from_directory(Path(tmp) / "processed" / dataset))
            pd.DataFrame(rows).to_csv(OUT, index=False)
    logging.info("Jev requests: %d, cost: $%.3f. Results in %s", client.api_calls, client.total_cost, OUT)
    report(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
