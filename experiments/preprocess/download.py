"""Download the raw data of all 24 datasets into data/raw/<name>/.

    python preprocess/download.py               # all datasets
    python preprocess/download.py adult tokyo   # selected ones

Datasets that already have a folder in data/raw/ are skipped. Breast cancer is included in
scikit-learn, so there is nothing to download. Then run preprocess/build.py and build_new.py.
"""
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UCI = "https://archive.ics.uci.edu/static/public/"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"

# name -> download link. Zip files are unpacked into data/raw/<name>/.
SOURCES = {
    # First 12 datasets (project plan).
    "adult": UCI + "2/adult.zip",
    "bank": UCI + "222/bank+marketing.zip",
    "blood": UCI + "176/blood+transfusion+service+center.zip",
    "car": UCI + "19/car+evaluation.zip",
    "german": UCI + "144/statlog+german+credit+data.zip",
    "heart": KAGGLE + "fedesoriano/heart-failure-prediction",
    "telco": KAGGLE + "blastchar/telco-customer-churn",
    "titanic": KAGGLE + "yasserh/titanic-dataset",
    "diabetes": "https://www.openml.org/data/download/37/dataset_37_diabetes.arff",
    "jungle": "https://www.openml.org/data/download/18631418",
    "california": "https://ndownloader.figshare.com/files/5976036",  # cal_housing.tgz from StatLib
    # 12 newer datasets, all from Kaggle, at the dataset version we used.
    "brazil": KAGGLE + "pedrozampier/brazil-elections-2026-clean-tse-data?datasetVersionNumber=15",
    "steam": KAGGLE + "josehzz/steam-games-jan2024-nov2026-with-ai-tags?datasetVersionNumber=1",
    "football": KAGGLE + "nazarini/2026-global-multi-sport-results-odds-and-tv-rights?datasetVersionNumber=1",
    "stackoverflow": KAGGLE + "kaitoland/stack-overflow-2026-developer-trust-in-ai?datasetVersionNumber=2",
    "recalls": KAGGLE + "puneetgani/openfda-drug-and-device-recalls-enforcement-report?datasetVersionNumber=1",
    "tokyo": KAGGLE + "anindyo237/tokyo-apartment-rental-prices-2026?datasetVersionNumber=13",
    "pakwheels": KAGGLE + "danishjmeo/pakistan-used-cars-dataset-prices-and-specs-2026?datasetVersionNumber=1",
    "smartphone": KAGGLE + "ismrahik/smartphone-addiction-in-adolescents-survey-data?datasetVersionNumber=1",
    "yrbs": KAGGLE + "kavyadhyani/teen-mental-health-social-media-cdc-yrbs-2025?datasetVersionNumber=2",
    "gplay": KAGGLE + "fliarbi/google-play-apps-2026?datasetVersionNumber=2",
    "nhanes": KAGGLE + "cavgarcia/new-stroke-prediction-dataset-nhanes-survey-data?datasetVersionNumber=4",
    "gbroads": KAGGLE + "zehrakamaci/great-britain-road-accidents-2021-2025?datasetVersionNumber=2",
}


def download(name):
    folder = RAW / name
    if folder.is_dir():
        print(f"{name:13s} already in {folder}")
        return
    response = requests.get(SOURCES[name], timeout=600)
    response.raise_for_status()
    folder.mkdir(parents=True)

    if name == "diabetes":
        (folder / "dataset_37_diabetes.arff").write_bytes(response.content)
    elif name == "jungle":
        (folder / "jungle_chess_2pcs_raw_endgame_complete.arff").write_bytes(response.content)
    elif name == "california":
        # Only cal_housing.data is needed from the archive.
        with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
            data = archive.extractfile("CaliforniaHousing/cal_housing.data").read()
        (folder / "cal_housing.data").write_bytes(data)
    else:
        zipfile.ZipFile(io.BytesIO(response.content)).extractall(folder)
        for inner in folder.glob("*.zip"):  # Bank is a zip inside a zip
            zipfile.ZipFile(inner).extractall(folder)
    print(f"{name:13s} downloaded ({len(response.content) // 1024} KB)")


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = list(SOURCES)
    for name in names:
        download(name)
