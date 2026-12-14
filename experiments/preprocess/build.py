"""Build data/processed/<name>/ for every benchmark (project plan, Sections 5-7).

    python preprocess/build.py            # all datasets
    python preprocess/build.py adult car  # selected ones

Raw sources (each in its own folder under data/raw/):
  adult     UCI 2       adult.data / adult.test (official split)
  bank      UCI 222     bank-full.csv
  german    UCI 144     german.data
  car       UCI 19      car.data
  blood     UCI 176     transfusion.data
  telco     Kaggle blastchar/telco-customer-churn
  titanic   Kaggle yasserh/titanic-dataset (copy of the competition train.csv, 891 rows)
  diabetes  OpenML 37   (Pima Indians diabetes)
  jungle    OpenML 41027 (jungle_chess_2pcs_raw_endgame_complete)
  california, breast    scikit-learn loaders
  heart     see preprocess/heart.py

Shared rules: identifiers dropped; coded categories mapped to readable labels;
physiologically impossible zeros set to missing; stratified 70/30 split with seed
2026 unless the source has an official test split; test sets larger than
MAX_TEST_ROWS are cut to a fixed stratified sample of that size (TDM API budget).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SEED = 2026
TEST_SIZE = 0.3
MAX_TEST_ROWS = 2000


def save(name: str, df: pd.DataFrame, target: str, class_values: list, class_names: list[str],
         task_instructions: str, context: str, categorical: list[str], feature_labels: dict[str, str],
         test: pd.DataFrame | None = None, text_column: str | None = None, notes: str = "") -> None:
    """Split (unless ``test`` is given), cap the test set, write CSVs and meta.json."""
    if test is None:
        train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[target], random_state=SEED)
        split = {"test_size": TEST_SIZE, "seed": SEED, "stratified": True}
    else:
        train, split = df, {"official": True}
    full_test_rows = len(test)
    if len(test) > MAX_TEST_ROWS:
        test, _ = train_test_split(test, train_size=MAX_TEST_ROWS, stratify=test[target], random_state=SEED)
        split["test_sampled_from"] = full_test_rows
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    meta = {
        "name": name, "target": target, "class_values": class_values, "class_names": class_names,
        "task_instructions": task_instructions, "context": context,
        "categorical_features": categorical, "feature_labels": feature_labels, "split": split,
    }
    if text_column:
        meta["text_column"] = text_column
    if notes:
        meta["notes"] = notes
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    shares = test[target].astype(str).value_counts(normalize=True).round(3).to_dict()
    print(f"{name:11s} train {len(train):6d}  test {len(test):5d} (of {full_test_rows})  "
          f"features {len(feature_labels):2d}  test classes {shares}")


def strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.select_dtypes(include="object"):
        df[column] = df[column].str.strip()
    return df


def mapped(series: pd.Series, mapping: dict) -> pd.Series:
    out = series.map(mapping)
    unmapped = series[out.isna() & series.notna()].unique()
    if len(unmapped):
        raise ValueError(f"{series.name}: unmapped values {list(unmapped)[:5]}")
    return out


# --------------------------------------------------------------------- datasets
def adult() -> None:
    columns = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
               "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
               "native_country", "income"]
    kwargs = dict(names=columns, na_values="?", skipinitialspace=True)
    train = strip_strings(pd.read_csv(RAW / "adult" / "adult.data", **kwargs))
    test = strip_strings(pd.read_csv(RAW / "adult" / "adult.test", skiprows=1, **kwargs))
    test["income"] = test["income"].str.rstrip(".")  # adult.test labels end with "."
    train, test = train.dropna(subset=["income"]), test.dropna(subset=["income"])
    categorical = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex",
                   "native_country"]
    labels = {"age": "age", "workclass": "work class", "fnlwgt": "census sampling weight",
              "education": "highest education level", "education_num": "years of education",
              "marital_status": "marital status", "occupation": "occupation", "relationship": "relationship",
              "race": "race", "sex": "sex", "capital_gain": "capital gain in USD",
              "capital_loss": "capital loss in USD", "hours_per_week": "hours worked per week",
              "native_country": "native country"}
    save("adult", train, "income", ["<=50K", ">50K"], ["income at most $50K per year", "income above $50K per year"],
         "Does this person earn more than $50,000 per year?", "A person from the 1994 US census.",
         categorical, labels, test=test)


def bank() -> None:
    df = pd.read_csv(RAW / "bank" / "bank-full.csv", sep=";")
    categorical = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
    labels = {"age": "age", "job": "job", "marital": "marital status", "education": "education",
              "default": "has credit in default", "balance": "average yearly balance in euros",
              "housing": "has a housing loan", "loan": "has a personal loan",
              "contact": "contact communication type", "day": "day of the month of the last contact",
              "month": "month of the last contact", "duration": "duration of the last call in seconds",
              "campaign": "number of contacts during this campaign",
              "pdays": "days since the last contact in a previous campaign (-1 means never contacted)",
              "previous": "number of contacts before this campaign",
              "poutcome": "outcome of the previous campaign"}
    save("bank", df, "y", ["no", "yes"],
         ["will not subscribe to a term deposit", "will subscribe to a term deposit"],
         "Will this client subscribe to a term deposit?",
         "A client of a Portuguese bank was contacted in a phone marketing campaign.", categorical, labels)


GERMAN_CODES = {
    "checking_account": {"A11": "below 0 DM", "A12": "0 to 200 DM", "A13": "200 DM or more, or salary assignments",
                         "A14": "no checking account"},
    "credit_history": {"A30": "no credits taken or all credits paid back duly",
                       "A31": "all credits at this bank paid back duly",
                       "A32": "existing credits paid back duly till now", "A33": "delay in paying off in the past",
                       "A34": "critical account or other credits existing at other banks"},
    "purpose": {"A40": "new car", "A41": "used car", "A42": "furniture or equipment", "A43": "radio or television",
                "A44": "domestic appliances", "A45": "repairs", "A46": "education", "A47": "vacation",
                "A48": "retraining", "A49": "business", "A410": "other"},
    "savings": {"A61": "below 100 DM", "A62": "100 to 500 DM", "A63": "500 to 1000 DM", "A64": "1000 DM or more",
                "A65": "unknown or no savings account"},
    "employment_since": {"A71": "unemployed", "A72": "less than 1 year", "A73": "1 to 4 years",
                         "A74": "4 to 7 years", "A75": "7 years or more"},
    "personal_status_sex": {"A91": "male, divorced or separated", "A92": "female, divorced, separated or married",
                            "A93": "male, single", "A94": "male, married or widowed", "A95": "female, single"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {"A121": "real estate", "A122": "building society savings agreement or life insurance",
                 "A123": "car or other property", "A124": "unknown or no property"},
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {"A171": "unemployed or unskilled non-resident", "A172": "unskilled resident",
            "A173": "skilled employee or official",
            "A174": "management, self-employed or highly qualified employee"},
    "telephone": {"A191": "none", "A192": "yes, registered under the customer's name"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}


def german() -> None:
    columns = ["checking_account", "duration_months", "credit_history", "purpose", "credit_amount", "savings",
               "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
               "residence_since", "property", "age", "other_installment_plans", "housing", "existing_credits",
               "job", "people_liable", "telephone", "foreign_worker", "risk"]
    df = pd.read_csv(RAW / "german" / "german.data", sep=" ", names=columns)
    for column, codes in GERMAN_CODES.items():
        df[column] = mapped(df[column], codes)
    labels = {"checking_account": "status of the checking account", "duration_months": "credit duration in months",
              "credit_history": "credit history", "purpose": "purpose of the credit",
              "credit_amount": "credit amount in DM", "savings": "savings account or bonds",
              "employment_since": "present employment since",
              "installment_rate": "installment rate in percentage of disposable income",
              "personal_status_sex": "personal status and sex", "other_debtors": "other debtors or guarantors",
              "residence_since": "years at present residence", "property": "most valuable property",
              "age": "age in years", "other_installment_plans": "other installment plans", "housing": "housing",
              "existing_credits": "number of existing credits at this bank", "job": "job",
              "people_liable": "number of people the applicant provides maintenance for",
              "telephone": "telephone", "foreign_worker": "foreign worker"}
    save("german", df, "risk", [1, 2], ["good credit risk", "bad credit risk"],
         "Is this loan applicant a good or a bad credit risk?", "A loan applicant at a German bank.",
         list(GERMAN_CODES), labels)


def car() -> None:
    columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
    df = pd.read_csv(RAW / "car" / "car.data", names=columns, dtype=str)
    level = {"vhigh": "very high", "high": "high", "med": "medium", "low": "low"}
    df["buying"], df["maint"] = mapped(df["buying"], level), mapped(df["maint"], level)
    df["doors"] = mapped(df["doors"], {"2": "2", "3": "3", "4": "4", "5more": "5 or more"})
    df["persons"] = mapped(df["persons"], {"2": "2", "4": "4", "more": "more than 4"})
    df["lug_boot"] = mapped(df["lug_boot"], {"small": "small", "med": "medium", "big": "big"})
    df["safety"] = mapped(df["safety"], {"low": "low", "med": "medium", "high": "high"})
    labels = {"buying": "buying price", "maint": "maintenance cost", "doors": "number of doors",
              "persons": "passenger capacity", "lug_boot": "luggage boot size", "safety": "estimated safety"}
    save("car", df, "class", ["unacc", "acc", "good", "vgood"], ["unacceptable", "acceptable", "good", "very good"],
         "How acceptable is this car to a buyer?", "A car model was evaluated.", columns[:-1], labels)


def blood() -> None:
    df = pd.read_csv(RAW / "blood" / "transfusion.data")
    df.columns = ["recency", "frequency", "monetary", "time", "donated"]
    labels = {"recency": "months since the last donation", "frequency": "total number of donations",
              "monetary": "total blood donated in c.c.", "time": "months since the first donation"}
    save("blood", df, "donated", [0, 1], ["did not donate blood in March 2007", "donated blood in March 2007"],
         "Did this donor donate blood in March 2007?",
         "A donor of the Blood Transfusion Service Center in Hsin-Chu City, Taiwan.", [], labels)


def telco() -> None:
    df = pd.read_csv(RAW / "telco" / "WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")  # blank for tenure 0
    df["SeniorCitizen"] = mapped(df["SeniorCitizen"], {0: "No", 1: "Yes"})
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in df.columns if c not in numeric + ["Churn"]]
    labels = {c: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", c).lower() for c in df.columns if c != "Churn"}
    labels.update({"tenure": "tenure in months", "MonthlyCharges": "monthly charges in USD",
                   "TotalCharges": "total charges in USD"})
    save("telco", df, "Churn", ["No", "Yes"], ["will stay with the provider", "will leave the provider"],
         "Will this customer leave the telecom provider?", "A customer of a telecom provider.", categorical, labels)


def titanic() -> None:
    df = pd.read_csv(RAW / "titanic" / "Titanic-Dataset.csv").drop(columns=["PassengerId", "Name", "Ticket"])
    df["Pclass"] = mapped(df["Pclass"], {1: "first", 2: "second", 3: "third"})
    df["Embarked"] = mapped(df["Embarked"], {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"})
    labels = {"Pclass": "ticket class", "Sex": "sex", "Age": "age in years",
              "SibSp": "number of siblings or spouses aboard", "Parch": "number of parents or children aboard",
              "Fare": "fare in pounds", "Cabin": "cabin number", "Embarked": "port of embarkation"}
    save("titanic", df, "Survived", [0, 1], ["did not survive", "survived"],
         "Did this passenger survive the sinking of the Titanic?", "A passenger of the Titanic.",
         ["Pclass", "Sex", "Cabin", "Embarked"], labels)


def diabetes() -> None:
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=37, as_frame=True, data_home=RAW / "openml", parser="auto").frame
    df["class"] = df["class"].astype(str)
    for column in ["plas", "pres", "skin", "insu", "mass"]:  # 0 is physiologically impossible
        df[column] = df[column].astype(float).replace(0.0, np.nan)
    labels = {"preg": "number of pregnancies", "plas": "plasma glucose two hours after an oral glucose tolerance test",
              "pres": "diastolic blood pressure in mm Hg", "skin": "triceps skin fold thickness in mm",
              "insu": "two-hour serum insulin in mu U/ml", "mass": "body mass index",
              "pedi": "diabetes pedigree function", "age": "age in years"}
    save("diabetes", df, "class", ["tested_negative", "tested_positive"], ["no diabetes", "diabetes"],
         "Does this patient have diabetes?",
         "A female patient of Pima Indian heritage, at least 21 years old, was examined.", [], labels,
         notes="Zeros in plas, pres, skin, insu and mass are treated as missing values.")


def california() -> None:
    from sklearn.datasets import fetch_california_housing
    df = fetch_california_housing(as_frame=True, data_home=RAW / "openml").frame
    threshold = float(df["MedHouseVal"].median())
    df["above_median"] = (df["MedHouseVal"] > threshold).astype(int)
    df = df.drop(columns=["MedHouseVal"])
    dollars = f"${threshold * 100_000:,.0f}"
    labels = {"MedInc": "median income in tens of thousands of USD", "HouseAge": "median house age in years",
              "AveRooms": "average number of rooms per household",
              "AveBedrms": "average number of bedrooms per household", "Population": "population",
              "AveOccup": "average number of household members", "Latitude": "latitude", "Longitude": "longitude"}
    save("california", df, "above_median", [0, 1],
         [f"median house value at most {dollars}", f"median house value above {dollars}"],
         f"Is the median house value in this block group above {dollars}?",
         "A block group in California from the 1990 US census.", [], labels,
         notes=f"Binary target: median house value above the dataset median ({dollars}).")


def breast() -> None:
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df["diagnosis"] = np.where(df.pop("target") == 0, "malignant", "benign")
    labels = {c: c for c in data.feature_names}
    save("breast", df, "diagnosis", ["benign", "malignant"], ["benign", "malignant"],
         "Is this breast mass malignant or benign?",
         "Measurements of cell nuclei from a digitised image of a fine needle aspirate of a breast mass.",
         [], labels)


PIECES = {0: "rat", 4: "panther", 5: "tiger", 6: "lion", 7: "elephant"}


def jungle() -> None:
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=41027, as_frame=True, data_home=RAW / "openml", parser="auto").frame
    df["class"] = df["class"].astype(str)
    df.columns = [c.replace("_piece0", "") for c in df.columns]

    def describe(side: str, row) -> str:
        piece = PIECES[int(row[f"{side}_strength"])]
        return f"{side.capitalize()} has a {piece} on file {int(row[f'{side}_file']) + 1}, rank {int(row[f'{side}_rank']) + 1}."

    # Strength codes mean nothing in text, so the TDM gets a hand-written description.
    intro = "An endgame of Jungle chess (Dou Shou Qi) on the 7x9 board with one piece per side."
    df["text"] = [f"{intro} {describe('white', r)} {describe('black', r)}" for _, r in df.iterrows()]
    labels = {"white_strength": "white piece strength", "white_file": "white piece file",
              "white_rank": "white piece rank", "black_strength": "black piece strength",
              "black_file": "black piece file", "black_rank": "black piece rank"}
    save("jungle", df, "class", ["w", "b", "d"], ["white wins", "black wins", "draw"],
         "What is the outcome of this position with perfect play?",
         "", [], labels, text_column="text",
         notes="Endgame of Jungle chess (Dou Shou Qi) with one piece per side on the 7x9 board; "
               "strength codes 0/4/5/6/7 = rat/panther/tiger/lion/elephant.")


BUILDERS = {f.__name__: f for f in (adult, bank, german, car, blood, telco, titanic, diabetes, california,
                                     breast, jungle)}

if __name__ == "__main__":
    names = sys.argv[1:] or list(BUILDERS)
    for name in names:
        BUILDERS[name]()
