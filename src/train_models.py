"""Train five baseline classifiers, cross-validate on train, report on test.

Model selection uses cross-validation only. Test metrics are reported, not used to choose.
"""
import json

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (CLEAN_PATH, RANDOM_STATE, REPORTS, VIZ,
                                build_preprocessor, split)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def get_models():
    """class_weight='balanced' offsets the 73/27 imbalance (KNN has no such option)."""
    w, rs = "balanced", RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, class_weight=w),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight=w, random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight=w, random_state=rs),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Support Vector Machine": SVC(class_weight=w, random_state=rs),
    }


def make_pipeline(model):
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def scores_of(pipe, X):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def evaluate(pipe, X, y):
    pred = pipe.predict(X)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, scores_of(pipe, X))}, pred


def run():
    VIZ.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = split(pd.read_csv(CLEAN_PATH))
    cv_rows, test_rows, reports, fitted = {}, {}, {}, {}
    cm_fig, cm_axes = plt.subplots(2, 3, figsize=(13, 8))
    roc_fig, roc_ax = plt.subplots(figsize=(8, 6))

    for ax, (name, model) in zip(cm_axes.flat, get_models().items()):
        pipe = make_pipeline(model)
        cv = cross_validate(pipe, X_train, y_train, cv=CV, scoring=SCORING)
        cv_rows[name] = {m: cv[f"test_{m}"].mean() for m in SCORING}
        cv_rows[name]["f1_std"] = cv["test_f1"].std()
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        test_rows[name], pred = evaluate(pipe, X_test, y_test)
        reports[name] = classification_report(y_test, pred, target_names=["No", "Yes"])
        ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["No", "Yes"],
                                                ax=ax, colorbar=False)
        ax.set(title=name, xlabel="Predicted churn", ylabel="Actual churn")
        ax.grid(False)
        RocCurveDisplay.from_predictions(y_test, scores_of(pipe, X_test), name=name, ax=roc_ax)

    cm_axes.flat[-1].axis("off")
    cm_fig.suptitle("Confusion matrices (test set)")
    cm_fig.tight_layout()
    cm_fig.savefig(VIZ / "13_confusion_matrices.png", dpi=150)
    roc_ax.plot([0, 1], [0, 1], "k--", lw=1)
    roc_ax.set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    roc_fig.tight_layout()
    roc_fig.savefig(VIZ / "14_roc_curves.png", dpi=150)

    cv_table = pd.DataFrame(cv_rows).T.sort_values("f1", ascending=False)
    test_table = pd.DataFrame(test_rows).T.loc[cv_table.index]
    for table, label, fname in [(cv_table[SCORING], "5-fold CV on training set", "15_model_comparison_cv"),
                                (test_table, "Test set", "16_model_comparison_test")]:
        ax = table.plot.bar(figsize=(12, 6), rot=15)
        ax.set(title=f"Model comparison: {label}", xlabel="Model", ylabel="Score", ylim=(0, 1))
        ax.legend(ncol=5, loc="upper center")
        ax.figure.tight_layout()
        ax.figure.savefig(VIZ / f"{fname}.png", dpi=150)
    plt.close("all")

    cv_table.round(4).to_csv(REPORTS / "cv_comparison.csv")
    test_table.round(4).to_csv(REPORTS / "test_comparison.csv")
    (REPORTS / "classification_reports.txt").write_text(
        "\n\n".join(f"{n}\n{r}" for n, r in reports.items()))
    (REPORTS / "selected_model.json").write_text(json.dumps({"name": cv_table.index[0]}))
    return cv_table, test_table, reports


def main():
    cv_table, test_table, reports = run()
    print("Cross-validation (training data):\n", cv_table.round(4).to_string())
    print("\nTest set:\n", test_table.round(4).to_string())
    for name, report in reports.items():
        print(f"\n{name}\n{report}")
    print("Selected by CV F1:", cv_table.index[0])


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
