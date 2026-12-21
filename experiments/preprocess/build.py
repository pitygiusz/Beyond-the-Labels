"""Build data/processed/<name>/ for every benchmark (project plan, Sections 5-7).

    python preprocess/build.py            # all datasets
    python preprocess/build.py adult car  # selected ones

Raw sources (each in its own folder under data/raw/, downloaded by preprocess/download.py):
  adult     UCI 2       adult.data / adult.test (official split)
  bank      UCI 222     bank-full.csv
  german    UCI 144     german.data
  car       UCI 19      car.data
  blood     UCI 176     transfusion.data
  telco     Kaggle blastchar/telco-customer-churn
  titanic   Kaggle yasserh/titanic-dataset (copy of the competition train.csv, 891 rows)
  diabetes  OpenML 37   dataset_37_diabetes.arff (Pima Indians diabetes)
  jungle    OpenML 41027 jungle_chess_2pcs_raw_endgame_complete.arff
  california StatLib    cal_housing.data (from cal_housing.tgz)
  breast    included in scikit-learn
  heart     Kaggle fedesoriano/heart-failure-prediction (heart.csv)

Shared rules: identifiers dropped; coded categories mapped to readable labels;
physiologically impossible zeros set to missing; stratified 70/30 split with seed
2026 unless the source has an official test split; test sets larger than
MAX_TEST_ROWS are cut to a fixed stratified sample of that size (TDM API budget).
"""
import io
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


def save(name, df, target, class_values, class_names, task_instructions, context, categorical, feature_labels,
         test=None, text_column=None, notes=""):
    """Split into train and test (unless test is given), cut the test set, write the CSVs and meta.json."""
    if test is None:
        train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[target], random_state=SEED)
        split = {"test_size": TEST_SIZE, "seed": SEED, "stratified": True}
    else:
        train = df
        split = {"official": True}

    # Fewer test rows means fewer paid TDM requests.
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


def read_arff(path):
    """Read an ARFF file from OpenML: column names from the @attribute lines, values after @data."""
    lines = Path(path).read_text().splitlines()
    names = []
    data_start = None
    for i, line in enumerate(lines):
        if line.lower().startswith("@attribute"):
            names.append(line.split()[1].strip("'"))
        if line.lower().startswith("@data"):
            data_start = i + 1
            break
    data = "\n".join(lines[data_start:])
    return pd.read_csv(io.StringIO(data), names=names, na_values="?")


def strip_strings(df):
    for column in df.select_dtypes(include="object"):
        df[column] = df[column].str.strip()
    return df


def mapped(series, mapping):
    """Replace codes by readable labels; stops if a code has no label."""
    out = series.map(mapping)
    unmapped = series[out.isna() & series.notna()].unique()
    if len(unmapped):
        raise ValueError(f"{series.name}: unmapped values {list(unmapped)[:5]}")
    return out


# --------------------------------------------------------------------- datasets
def adult():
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


def bank():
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


def german():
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


def car():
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


def blood():
    df = pd.read_csv(RAW / "blood" / "transfusion.data")
    df.columns = ["recency", "frequency", "monetary", "time", "donated"]
    labels = {"recency": "months since the last donation", "frequency": "total number of donations",
              "monetary": "total blood donated in c.c.", "time": "months since the first donation"}
    save("blood", df, "donated", [0, 1], ["did not donate blood in March 2007", "donated blood in March 2007"],
         "Did this donor donate blood in March 2007?",
         "A donor of the Blood Transfusion Service Center in Hsin-Chu City, Taiwan.", [], labels)


def telco():
    df = pd.read_csv(RAW / "telco" / "WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")  # blank for tenure 0
    df["SeniorCitizen"] = mapped(df["SeniorCitizen"], {0: "No", 1: "Yes"})
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in df.columns if c not in numeric + ["Churn"]]
    # CamelCase column names become words, e.g. PaperlessBilling -> "paperless billing".
    labels = {}
    for column in df.columns:
        if column != "Churn":
            labels[column] = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column).lower()
    labels.update({"tenure": "tenure in months", "MonthlyCharges": "monthly charges in USD",
                   "TotalCharges": "total charges in USD"})
    save("telco", df, "Churn", ["No", "Yes"], ["will stay with the provider", "will leave the provider"],
         "Will this customer leave the telecom provider?", "A customer of a telecom provider.", categorical, labels)


def titanic():
    df = pd.read_csv(RAW / "titanic" / "Titanic-Dataset.csv").drop(columns=["PassengerId", "Name", "Ticket"])
    df["Pclass"] = mapped(df["Pclass"], {1: "first", 2: "second", 3: "third"})
    df["Embarked"] = mapped(df["Embarked"], {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"})
    labels = {"Pclass": "ticket class", "Sex": "sex", "Age": "age in years",
              "SibSp": "number of siblings or spouses aboard", "Parch": "number of parents or children aboard",
              "Fare": "fare in pounds", "Cabin": "cabin number", "Embarked": "port of embarkation"}
    save("titanic", df, "Survived", [0, 1], ["did not survive", "survived"],
         "Did this passenger survive the sinking of the Titanic?", "A passenger of the Titanic.",
         ["Pclass", "Sex", "Cabin", "Embarked"], labels)


def diabetes():
    df = read_arff(RAW / "diabetes" / "dataset_37_diabetes.arff")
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


def california():
    # cal_housing.data has no header; the column order is given in cal_housing.domain.
    columns = ["longitude", "latitude", "housingMedianAge", "totalRooms", "totalBedrooms", "population",
               "households", "medianIncome", "medianHouseValue"]
    raw = pd.read_csv(RAW / "california" / "cal_housing.data", names=columns)
    # The usual features of this dataset (as in scikit-learn): totals become averages per household.
    df = pd.DataFrame({
        "MedInc": raw.medianIncome,
        "HouseAge": raw.housingMedianAge,
        "AveRooms": raw.totalRooms / raw.households,
        "AveBedrms": raw.totalBedrooms / raw.households,
        "Population": raw.population,
        "AveOccup": raw.population / raw.households,
        "Latitude": raw.latitude,
        "Longitude": raw.longitude,
        "MedHouseVal": raw.medianHouseValue / 100000.0,  # in units of $100,000
    })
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


def breast():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df["diagnosis"] = np.where(df.pop("target") == 0, "malignant", "benign")
    labels = {}
    for column in data.feature_names:  # the names are already readable, e.g. "mean radius"
        labels[column] = column
    save("breast", df, "diagnosis", ["benign", "malignant"], ["benign", "malignant"],
         "Is this breast mass malignant or benign?",
         "Measurements of cell nuclei from a digitised image of a fine needle aspirate of a breast mass.",
         [], labels)


PIECES = {0: "rat", 4: "panther", 5: "tiger", 6: "lion", 7: "elephant"}


def describe_piece(side, row):
    """E.g. "White has a lion on file 3, rank 5." (files and ranks are counted from 1)."""
    piece = PIECES[int(row[f"{side}_strength"])]
    file = int(row[f"{side}_file"]) + 1
    rank = int(row[f"{side}_rank"]) + 1
    return f"{side.capitalize()} has a {piece} on file {file}, rank {rank}."


def jungle():
    df = read_arff(RAW / "jungle" / "jungle_chess_2pcs_raw_endgame_complete.arff")
    df["class"] = df["class"].astype(str)
    df.columns = [c.replace("_piece0", "") for c in df.columns]

    # Strength codes mean nothing in text, so the TDM gets a hand-written description.
    intro = "An endgame of Jungle chess (Dou Shou Qi) on the 7x9 board with one piece per side."
    texts = []
    for _, row in df.iterrows():
        texts.append(f"{intro} {describe_piece('white', row)} {describe_piece('black', row)}")
    df["text"] = texts
    labels = {"white_strength": "white piece strength", "white_file": "white piece file",
              "white_rank": "white piece rank", "black_strength": "black piece strength",
              "black_file": "black piece file", "black_rank": "black piece rank"}
    save("jungle", df, "class", ["w", "b", "d"], ["white wins", "black wins", "draw"],
         "What is the outcome of this position with perfect play?",
         "", [], labels, text_column="text",
         notes="Endgame of Jungle chess (Dou Shou Qi) with one piece per side on the 7x9 board; "
               "strength codes 0/4/5/6/7 = rat/panther/tiger/lion/elephant.")


HEART_CODES = {
    "Sex": {"M": "male", "F": "female"},
    "ChestPainType": {"TA": "typical angina", "ATA": "atypical angina", "NAP": "non-anginal pain",
                      "ASY": "asymptomatic"},
    "FastingBS": {0: "no", 1: "yes"},
    "RestingECG": {"Normal": "normal", "ST": "ST-T wave abnormality", "LVH": "left ventricular hypertrophy"},
    "ExerciseAngina": {"N": "no", "Y": "yes"},
    "ST_Slope": {"Up": "upsloping", "Flat": "flat", "Down": "downsloping"},
}


def heart():
    df = pd.read_csv(RAW / "heart" / "heart.csv")
    for column in ("RestingBP", "Cholesterol"):  # 0 is physiologically impossible
        df[column] = df[column].astype(float).replace(0.0, np.nan)
    for column, codes in HEART_CODES.items():
        df[column] = mapped(df[column], codes)
    labels = {"Age": "age in years", "Sex": "sex", "ChestPainType": "chest pain type",
              "RestingBP": "resting blood pressure in mm Hg", "Cholesterol": "serum cholesterol in mg/dl",
              "FastingBS": "fasting blood sugar above 120 mg/dl",
              "RestingECG": "resting electrocardiogram result", "MaxHR": "maximum heart rate achieved",
              "ExerciseAngina": "exercise-induced angina",
              "Oldpeak": "ST depression induced by exercise relative to rest",
              "ST_Slope": "slope of the peak exercise ST segment"}
    save("heart", df, "HeartDisease", [0, 1], ["no heart disease", "heart disease"],
         "Does this patient have heart disease?", "A patient was examined for cardiovascular disease.",
         list(HEART_CODES), labels)


BUILDERS = {"adult": adult, "bank": bank, "german": german, "car": car, "blood": blood, "telco": telco,
            "titanic": titanic, "diabetes": diabetes, "california": california, "breast": breast,
            "jungle": jungle, "heart": heart}

if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = list(BUILDERS)
    for name in names:
        BUILDERS[name]()
