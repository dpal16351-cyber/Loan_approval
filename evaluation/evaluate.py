"""Train and score a separate offline reference model; never load the live model."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

SEED = 42
CATEGORIES = ["education", "self_employed"]
NUMERIC = [
    "no_of_dependents", "income_annum", "loan_amount", "loan_term",
    "cibil_score", "residential_assets_value", "commercial_assets_value",
    "luxury_assets_value", "bank_asset_value",
]
FEATURES = CATEGORIES + NUMERIC
TARGET = "loan_status"
DATASET_SHA256 = "4b5cd093d178378f4cfa8c107adb6e599b88be9d8a3b51f3b99c0d5914154e54"


def score(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_approved": f1_score(y, pred, zero_division=0),
        "precision_approved": precision_score(y, pred, zero_division=0),
        "recall_approved": recall_score(y, pred, zero_division=0),
        "confusion_matrix_rejected_approved": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def evaluate(csv_path):
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if sha != DATASET_SHA256:
        raise ValueError(f"CSV does not match the benchmark snapshot: {sha}")
    df = pd.read_csv(csv_path)
    raw_rows = len(df)
    df.columns = df.columns.str.strip()
    df = df.loc[:, FEATURES + [TARGET]].copy()  # Do not use the record identifier.
    for col in CATEGORIES + [TARGET]:
        df[col] = df[col].str.strip()
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df.isna().any().any() or not np.isfinite(df[NUMERIC].to_numpy()).all():
        raise ValueError("Missing or non-finite inputs in snapshot.")
    if set(df[TARGET]) != {"Approved", "Rejected"}:
        raise ValueError("Unexpected class labels.")
    df = df.drop_duplicates().sort_values(FEATURES + [TARGET]).reset_index(drop=True)
    X = df.loc[:, FEATURES]
    y = df[TARGET].map({"Rejected": 0, "Approved": 1})
    groups = X.groupby(FEATURES, sort=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(X, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise RuntimeError("Overlapping feature groups in train and test.")
    if len(np.unique(y.iloc[train])) != 2 or len(np.unique(y.iloc[test])) != 2:
        raise RuntimeError("Both classes must occur in both splits.")
    prep = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORIES)],
        remainder="passthrough",
    )
    model = make_pipeline(
        prep,
        XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1,
        ),
    )
    model.fit(X.iloc[train], y.iloc[train])
    baseline = DummyClassifier(strategy="most_frequent").fit(X.iloc[train], y.iloc[train])
    return {
        "dataset_sha256": sha,
        "positive_class": "Approved",
        "seed": SEED,
        "split": "first of five shuffled stratified group folds; 11 input features define a group",
        "raw_rows": raw_rows,
        "unique_labeled_rows": len(df),
        "unique_feature_groups": int(groups.nunique()),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_approved": int(y.iloc[test].sum()),
        "test_rejected": int(len(test) - y.iloc[test].sum()),
        "reference_xgboost": score(y.iloc[test], model.predict(X.iloc[test])),
        "majority_baseline": score(y.iloc[test], baseline.predict(X.iloc[test])),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="The original Kaggle CSV (see README).")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv), indent=2))
