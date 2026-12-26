"""Loading, cleaning, splitting and preprocessing for the Telco churn data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED = ROOT / "data" / "processed"
CLEAN_PATH = PROCESSED / "telco_clean.csv"
MODELS = ROOT / "models"
VIZ = ROOT / "visualizations"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
ID_COL, TARGET = "customerID", "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def load_raw(path=RAW_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place your CSV there.")
    return pd.read_csv(path)


def inspect(df):
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes.to_string())
    print("\nNumeric summary:\n", df.describe().T.to_string())
    print("\nCategorical summary:\n", df.describe(exclude="number").T.to_string())
    missing = df.isna().sum()
    blanks = df.apply(lambda s: s.astype(str).str.strip().eq("").sum())
    print("\nNaN values:", int(missing.sum()))
    print("Blank strings:\n", blanks[blanks > 0].to_string())
    print("\nFully duplicated rows:", int(df.duplicated().sum()))
    print("Duplicated customerID:", int(df[ID_COL].duplicated().sum()))
    print("Rows identical apart from customerID:",
          int(df.drop(columns=ID_COL).duplicated().sum()))


def clean(df):
    """Deterministic, row-wise cleaning. Nothing here is learned from the data."""
    df = df.drop_duplicates().copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # A customer with zero months of tenure has not been billed yet.
    df.loc[df["TotalCharges"].isna() & df["tenure"].eq(0), "TotalCharges"] = 0.0
    return df.reset_index(drop=True)


def split(df):
    X = df[FEATURES]
    y = df[TARGET].map({"No": 0, "Yes": 1})
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def build_preprocessor():
    """Unfitted transformer; fitted inside each model pipeline to avoid leakage."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def add_service_count(X):
    X = X.copy()
    X["ServiceCount"] = X[SERVICES].eq("Yes").sum(axis=1)
    return X


def main():
    for folder in (PROCESSED, MODELS, VIZ, REPORTS):
        folder.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    inspect(raw)
    df = clean(raw)
    df.to_csv(CLEAN_PATH, index=False)
    X_train, X_test, y_train, y_test = split(df)
    print(f"\nCleaned: {df.shape} -> {CLEAN_PATH.relative_to(ROOT)}")
    print(f"Train {X_train.shape}, test {X_test.shape}")
    print(f"Churn rate: train {y_train.mean():.4f}, test {y_test.mean():.4f}")
    pre = build_preprocessor().fit(X_train)
    print("Encoded feature count:", len(pre.get_feature_names_out()))


if __name__ == "__main__":
    main()
