"""GridSearchCV on the model chosen by train_models.py; saves the tuned pipeline."""
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV

from data_preprocessing import CLEAN_PATH, MODELS, RANDOM_STATE, REPORTS, VIZ, split
from train_models import CV, evaluate, get_models, make_pipeline

GRIDS = {
    "Random Forest": {"model__n_estimators": [300], "model__max_depth": [6, 10, None],
                      "model__min_samples_leaf": [5, 10, 20],
                      "model__max_features": ["sqrt", 0.3]},
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                            "model__class_weight": [None, "balanced"]},
    "Support Vector Machine": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
    "Decision Tree": {"model__max_depth": [3, 4, 5, 7, 10], "model__min_samples_leaf": [1, 10, 30, 60]},
    "K-Nearest Neighbors": {"model__n_neighbors": [5, 11, 21, 31, 51],
                            "model__weights": ["uniform", "distance"]},
}


def run():
    MODELS.mkdir(exist_ok=True)
    name = json.loads((REPORTS / "selected_model.json").read_text())["name"]
    X_train, X_test, y_train, y_test = split(pd.read_csv(CLEAN_PATH))

    baseline = make_pipeline(get_models()[name]).fit(X_train, y_train)
    search = GridSearchCV(make_pipeline(get_models()[name]), GRIDS[name],
                          scoring="f1", cv=CV, n_jobs=-1)
    search.fit(X_train, y_train)  # training data only
    best = search.best_estimator_
    if not hasattr(best, "predict_proba"):  # SVM needs calibration to give probabilities
        from sklearn.calibration import CalibratedClassifierCV
        best = CalibratedClassifierCV(best, cv=CV).fit(X_train, y_train)

    comparison = pd.DataFrame({"baseline": evaluate(baseline, X_test, y_test)[0],
                               "tuned": evaluate(best, X_test, y_test)[0]})
    comparison["change"] = comparison["tuned"] - comparison["baseline"]
    comparison.round(4).to_csv(REPORTS / "tuning_comparison.csv")
    summary = {"model": name, "best_params": search.best_params_,
               "best_cv_f1": round(float(search.best_score_), 4),
               "mean_predicted_probability_test": round(float(best.predict_proba(X_test)[:, 1].mean()), 4),
               "actual_churn_rate_test": round(float(y_test.mean()), 4)}
    (REPORTS / "tuning_summary.json").write_text(json.dumps(summary, indent=2))
    joblib.dump(best, MODELS / "churn_pipeline.joblib", compress=3)

    # Explanatory only (computed on test data, not used for any choice).
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=RANDOM_STATE)
    top = pd.Series(imp.importances_mean, index=X_test.columns).nlargest(10)
    top.round(4).to_csv(REPORTS / "feature_importance.csv", header=["auc_drop"])
    fig, ax = plt.subplots(figsize=(8, 5))
    top[::-1].plot.barh(ax=ax)
    ax.set(title="Top churn predictors (permutation importance)",
           xlabel="Drop in ROC-AUC when shuffled", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(VIZ / "17_feature_importance.png", dpi=150)
    plt.close(fig)
    return summary, comparison, top


def main():
    summary, comparison, top = run()
    print(json.dumps(summary, indent=2))
    print(comparison.round(4).to_string())
    print(top.round(4).to_string())


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
