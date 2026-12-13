"""Heart disease (Kaggle fedesoriano/heart-failure-prediction) -> data/processed/heart.

Raw: data/raw/heart/heart.csv (918 rows). Download:
    kaggle datasets download -d fedesoriano/heart-failure-prediction --unzip -p data/raw/heart

Steps (project plan, Sections 6-7):
- RestingBP == 0 and Cholesterol == 0 are physiologically impossible -> missing;
- coded categories expanded to readable labels (also used by the tabular models);
- fixed stratified 70/30 train/test split, seed 2026.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "heart" / "heart.csv"
OUT = ROOT / "data" / "processed" / "heart"
SPLIT_SEED = 2026
TEST_SIZE = 0.3

CATEGORY_LABELS = {
    "Sex": {"M": "male", "F": "female"},
    "ChestPainType": {"TA": "typical angina", "ATA": "atypical angina",
                      "NAP": "non-anginal pain", "ASY": "asymptomatic"},
    "FastingBS": {0: "no", 1: "yes"},
    "RestingECG": {"Normal": "normal", "ST": "ST-T wave abnormality",
                   "LVH": "left ventricular hypertrophy"},
    "ExerciseAngina": {"N": "no", "Y": "yes"},
    "ST_Slope": {"Up": "upsloping", "Flat": "flat", "Down": "downsloping"},
}
FEATURE_LABELS = {
    "Age": "age in years",
    "Sex": "sex",
    "ChestPainType": "chest pain type",
    "RestingBP": "resting blood pressure in mm Hg",
    "Cholesterol": "serum cholesterol in mg/dl",
    "FastingBS": "fasting blood sugar above 120 mg/dl",
    "RestingECG": "resting electrocardiogram result",
    "MaxHR": "maximum heart rate achieved",
    "ExerciseAngina": "exercise-induced angina",
    "Oldpeak": "ST depression induced by exercise relative to rest",
    "ST_Slope": "slope of the peak exercise ST segment",
}
TARGET = "HeartDisease"


def main() -> None:
    df = pd.read_csv(RAW)
    assert df.shape == (918, 12), df.shape
    for column in ("RestingBP", "Cholesterol"):
        df[column] = df[column].astype(float).replace(0.0, np.nan)
    for column, mapping in CATEGORY_LABELS.items():
        mapped = df[column].map(mapping)
        assert mapped.notna().all(), f"unmapped values in {column}"
        df[column] = mapped

    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SPLIT_SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    meta = {
        "name": "heart",
        "target": TARGET,
        "class_values": [0, 1],
        "class_names": ["no heart disease", "heart disease"],
        "task_instructions": "Does this patient have heart disease?",
        "context": "A patient was examined for cardiovascular disease.",
        "categorical_features": list(CATEGORY_LABELS),
        "feature_labels": FEATURE_LABELS,
        "split": {"test_size": TEST_SIZE, "seed": SPLIT_SEED, "stratified": True},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"train {len(train)} ({train[TARGET].mean():.1%} positive), "
          f"test {len(test)} ({test[TARGET].mean():.1%} positive) -> {OUT}")
    print("missing:", df.isna().sum()[lambda s: s > 0].to_dict())


if __name__ == "__main__":
    main()
