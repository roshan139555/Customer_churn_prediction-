# Customer Churn Prediction and Segmentation

## Overview
An end-to-end Python project on the IBM Telco Customer Churn data: cleaning, SQL analysis,
EDA, five classifiers, hyperparameter tuning, K-Means segmentation and a command-line predictor.

## Problem statement
A telecom company loses customers. Which customers are likely to leave, and what kinds of
customers does it have?

## Objectives
- Find factors associated with churn.
- Flag likely churners, favouring recall and F1 over accuracy.
- Group customers into segments that can be acted on.

## Dataset
`data/raw/Telco-Customer-Churn.csv`: 7,043 customers, 21 columns, target `Churn`
(1,869 churners, 26.54%). Supplied as `WA_Fn-UseC_-Telco-Customer-Churn.csv` and renamed only.

## Technologies
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SQLite/SQL, Jupyter, Joblib.

## Architecture
```
raw CSV -> cleaning -> telco_clean.csv -> SQLite queries / EDA
                              |-> 80:20 stratified split -> 5 models (CV) -> GridSearchCV -> churn_pipeline.joblib
                              |-> cluster preprocessing -> K-Means -> segment models
                                                    predict.py uses both
```
`src/` holds the logic, `notebooks/` presents it, `sql/` the queries, `visualizations/` 23 charts,
`reports/` the result tables, `tests/` input validation and prediction tests.

## Installation (EndeavourOS)
```bash
sudo pacman -S --needed python
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
```

## Execution
```bash
python run_all.py                       # all stages; also builds the models on your machine
python src/predict.py --sample 2
python src/predict.py --json sample_customer.json
python src/predict.py --interactive
python -m unittest discover -s tests
jupyter lab                             # open notebooks/
```
Run `run_all.py` first: saved models are tied to the library versions that created them.

## Preprocessing
- `TotalCharges` converted to numeric. Its 11 blanks all have `tenure = 0`, so they are set to 0.
- No duplicate rows or IDs. 22 rows match once `customerID` is removed; they are kept as separate customers.
- `customerID` is excluded from features.
- Median/mode imputation, standard scaling and one-hot encoding sit inside the model pipeline,
  so they are fitted on training folds only.
- Split: 5,634 train, 1,409 test, stratified, `random_state=42`.

## SQL analysis
| Measure | Result |
|---|---|
| Customers / churned | 7,043 / 1,869 (26.54%) |
| Average monthly charges | $64.76 |
| Average tenure | 32.37 months |
| Churn: month-to-month / one year / two year | 42.71% / 11.27% / 2.83% |
| Churn: fiber / DSL / no internet | 41.89% / 18.96% / 7.40% |
| Churn: electronic check / mailed / bank / card | 45.29% / 19.11% / 16.71% / 15.24% |
| Churn: female / male | 26.92% / 26.16% |
| Churn by tenure 0-12 / 13-24 / 25-48 / 49-72 months | 47.44% / 28.71% / 20.39% / 9.51% |
| High value (top 10% by total charges) | 705 customers, 12.48% churn |

## EDA findings
- Churners have much shorter tenure (median 10 vs 38 months) and higher monthly charges ($79.7 vs $64.4).
- New (12 months or less) customers paying over $70 churn at 67.9% (n=875).
- Senior citizens churn at 41.7% against 23.6% for others.
- Gender makes almost no difference.
- Tenure and total charges are strongly correlated (0.83).

These are associations, not proof of cause. The factors overlap with one another.

## Models
Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors and SVM, all with the same
split and 5-fold stratified CV. `class_weight="balanced"` is used except for KNN, which lacks it,
so KNN's lower recall partly reflects that.

Cross-validation (training data):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.762 | 0.536 | 0.763 | 0.630 | 0.845 |
| Logistic Regression | 0.749 | 0.518 | 0.803 | 0.629 | 0.846 |
| SVM | 0.752 | 0.521 | 0.783 | 0.626 | 0.826 |
| Decision Tree | 0.742 | 0.510 | 0.777 | 0.615 | 0.828 |
| KNN | 0.787 | 0.605 | 0.566 | 0.585 | 0.824 |

Test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.765 | 0.540 | 0.778 | 0.638 | 0.841 |
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.841 |
| SVM | 0.746 | 0.514 | 0.775 | 0.618 | 0.822 |
| Decision Tree | 0.754 | 0.526 | 0.757 | 0.621 | 0.832 |
| KNN | 0.779 | 0.587 | 0.567 | 0.577 | 0.818 |

**Choice:** Random Forest has the highest CV F1, but its lead over Logistic Regression (0.0005) is far
smaller than the fold-to-fold standard deviation (about 0.02). They are effectively tied. Logistic
Regression has higher CV recall and is easier to explain, so it is a sound alternative.
KNN has the best accuracy yet misses about 43% of churners, which is why accuracy was not used.
Classification reports are in `reports/classification_reports.txt`.

## Hyperparameter tuning
GridSearchCV (18 combinations, 5 folds, F1, training data only).
Best: `n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=10`; CV F1 0.636.

| Test metric | Baseline | Tuned |
|---|---|---|
| Accuracy | 0.765 | 0.757 |
| Precision | 0.540 | 0.528 |
| Recall | 0.778 | 0.786 |
| F1 | 0.638 | 0.632 |
| ROC-AUC | 0.841 | 0.844 |

Tuning gave **no meaningful improvement**. The tuned model finds 294 of 374 test churners, with 263 false alarms.

**Probabilities:** class weighting inflates them (mean predicted 40.5% vs actual 26.5%).
Treat the output as a risk score, not a calibrated probability.

Top predictors (permutation importance): contract, tenure, internet service, total charges.

## K-Means segmentation
Inputs: tenure, monthly charges, total charges, number of add-on services, contract, internet service.
`Churn` and `customerID` are excluded.

Silhouette scores are flat for k=2..8 (0.355 to 0.377), so the data has no sharply separated clusters.
k=4 (0.364) was chosen near the elbow because it gives distinct, usable groups.

| Segment | Customers | Tenure | Monthly | Total | Churn | Profile | Possible action |
|---|---|---|---|---|---|---|---|
| Established High-Spend | 2,025 | 59.7 | $90 | $5,381 | 13.3% | 81% on 1-2 year contracts, about 4.1 add-ons | Retain and reward |
| New / Early-Life High-Spend | 1,844 | 15.6 | $85 | $1,346 | 57.3% | All fiber, 96% month-to-month | First priority for retention |
| New / Early-Life Mid-Spend | 1,643 | 19.2 | $51 | $1,010 | 26.1% | All DSL, 73% month-to-month | Onboarding, contract offers |
| Established Low-Spend | 1,531 | 30.6 | $21 | $665 | 7.4% | Almost all without internet | Low-cost upsell |

Price sensitivity is not measured in this data, so no segment is labelled that way.

## Limitations
- One static snapshot with no dates, so it does not say *when* a customer will leave.
- The 0.5 decision threshold is not tuned to business costs.
- The test set was used to report five baselines, so treat small differences with caution.

## Conclusion
Churn concentrates among new, month-to-month, fiber customers. The model catches about 79% of
churners at about 53% precision, which suits low-cost retention outreach better than expensive offers.

## Future improvements
Probability calibration, cost-based threshold selection, gradient boosting, SHAP explanations,
cluster stability checks, and continuous integration.
