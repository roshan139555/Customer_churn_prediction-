"""Predict churn and segment for one customer.

  python src/predict.py --sample 0            # a real record from the dataset
  python src/predict.py --json customer.json  # your own customer
  python src/predict.py --interactive         # type the values
"""
import argparse
import json
import math

import joblib
import pandas as pd

from data_preprocessing import CATEGORICAL, CLEAN_PATH, FEATURES, MODELS, NUMERIC, SERVICES

YN = ["Yes", "No"]
NET = ["Yes", "No", "No internet service"]
ALLOWED = {
    "gender": ["Female", "Male"], "SeniorCitizen": [0, 1], "Partner": YN, "Dependents": YN,
    "PhoneService": YN, "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"], **{s: NET for s in SERVICES},
    "Contract": ["Month-to-month", "One year", "Two year"], "PaperlessBilling": YN,
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}


def validate(record):
    """Return a clean dict of model features, or raise ValueError listing every problem."""
    if not isinstance(record, dict):
        raise ValueError("Input must be a JSON object of feature names and values.")
    r = {k: v for k, v in record.items() if k not in ("customerID", "Churn")}
    errors = []
    if str(r.get("TotalCharges", "")).strip() == "" and str(r.get("tenure")) == "0":
        r["TotalCharges"] = 0.0
    missing = [f for f in FEATURES if f not in r or str(r[f]).strip() == ""]
    unknown = sorted(set(r) - set(FEATURES))
    if missing:
        errors.append(f"Missing fields: {', '.join(missing)}")
    if unknown:
        errors.append(f"Unknown fields: {', '.join(unknown)}")
    if errors:
        raise ValueError("\n".join(errors))

    for col in NUMERIC:
        try:
            r[col] = float(r[col])
            if not math.isfinite(r[col]) or r[col] < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{col} must be a non-negative number, got {record.get(col)!r}")
    if str(r["SeniorCitizen"]) in ("0", "1"):
        r["SeniorCitizen"] = int(r["SeniorCitizen"])
    for col in CATEGORICAL:
        if r[col] not in ALLOWED[col]:
            errors.append(f"{col} must be one of {ALLOWED[col]}, got {r[col]!r}")

    if not errors:
        no_net = r["InternetService"] == "No"
        for s in SERVICES:
            if (r[s] == "No internet service") != no_net:
                errors.append(f"{s} is inconsistent with InternetService={r['InternetService']}")
        if (r["MultipleLines"] == "No phone service") != (r["PhoneService"] == "No"):
            errors.append("MultipleLines is inconsistent with PhoneService")
    if errors:
        raise ValueError("\n".join(errors))
    return {f: r[f] for f in FEATURES}


def load_artifacts():
    paths = [MODELS / n for n in
             ("churn_pipeline.joblib", "cluster_preprocessor.joblib", "kmeans_model.joblib")]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run: python run_all.py")
    return [joblib.load(p) for p in paths]  # only load model files you trust


def predict(record):
    X = pd.DataFrame([validate(record)])
    churn_model, cluster_pre, km = load_artifacts()
    probability = float(churn_model.predict_proba(X)[0, 1])
    cluster = int(km["model"].predict(cluster_pre.transform(X))[0])
    return {"churn": "Yes" if churn_model.predict(X)[0] == 1 else "No",
            "churn_probability": probability, "cluster": cluster,
            "segment": km["segment_names"][cluster]}


def ask():
    record = {}
    for f in FEATURES:
        hint = f" {ALLOWED[f]}" if f in ALLOWED else ""
        record[f] = input(f"{f}{hint}: ").strip()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", type=int, help="row number in the cleaned dataset")
    group.add_argument("--json", help="path to a JSON file")
    group.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    try:
        actual = None
        if args.sample is not None:
            df = pd.read_csv(CLEAN_PATH)
            if not 0 <= args.sample < len(df):
                raise ValueError(f"--sample must be between 0 and {len(df) - 1}")
            record = df.iloc[[args.sample]].to_dict("records")[0]
            actual = record["Churn"]
        elif args.json:
            with open(args.json) as fh:
                record = json.load(fh)
        else:
            record = ask()
        result = predict(record)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Error: {exc}")

    print(f"Churn prediction : {result['churn']}")
    print(f"Churn probability: {result['churn_probability']:.1%} (class-weighted risk score)")
    print(f"Customer segment : {result['segment']} (cluster {result['cluster']})")
    if actual:
        print(f"Actual churn     : {actual}")


if __name__ == "__main__":
    main()
