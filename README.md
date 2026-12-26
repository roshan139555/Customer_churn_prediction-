# Customer Churn Prediction and Segmentation

## Overview
An end-to-end machine learning project using the IBM Telco Customer Churn dataset. The workflow covers data cleaning, SQL analysis, exploratory data analysis, five classification models, hyperparameter tuning, K-Means customer segmentation, and notebook-based prediction.

## Project structure
```text
customer-churn-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_sql_analysis.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_customer_segmentation.ipynb
│   └── 06_customer_prediction.ipynb
├── models/
├── sql/
├── visualizations/
├── reports/
├── requirements.txt
└── README.md
```

All project implementation code is contained in Jupyter notebooks. There is no separate `src/` folder or command-line Python predictor.

## Installation (EndeavourOS / Arch Linux)
```bash
sudo pacman -S --needed python
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
jupyter lab
```

Open the `notebooks/` folder in JupyterLab. Run the notebooks in this order:

1. `01_data_cleaning.ipynb` — loads, inspects and cleans the raw data.
2. `02_sql_analysis.ipynb` — loads the cleaned data into SQLite and runs SQL queries.
3. `03_exploratory_data_analysis.ipynb` — creates EDA charts and findings.
4. `04_model_training.ipynb` — trains five classifiers, evaluates them and performs GridSearchCV.
5. `05_customer_segmentation.ipynb` — performs K-Means clustering and profiles the four segments.
6. `06_customer_prediction.ipynb` — loads the saved models and predicts churn and customer segment.

Run notebooks from the project root or from the `notebooks/` folder; the path setup checks both locations. Run the first five notebooks before the prediction notebook because the prediction notebook needs the saved model artifacts.

## Dataset
`data/raw/Telco-Customer-Churn.csv` contains 7,043 customers and 21 columns. The target is `Churn` (1,869 churners; 26.54%). The source file was supplied as `WA_Fn-UseC_-Telco-Customer-Churn.csv` and renamed only.

## Technologies
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SQLite/SQL, JupyterLab and Joblib.

## Results summary
- Random Forest test recall: **0.778**; F1: **0.638**; ROC-AUC: **0.841**.
- Four K-Means customer segments were selected for their practical interpretability; silhouette scores were relatively flat across tested values of k.
- Important churn predictors include contract, tenure, internet service and total charges.
- Predicted class-weighted scores should be treated as risk scores, not calibrated probabilities.

## Visualizations

### Churn distribution
![Churn distribution](visualizations/01_churn_distribution.png)

### Churn by contract
![Churn by contract](visualizations/04_churn_by_contract.png)

### Churn by payment method
![Churn by payment method](visualizations/05_churn_by_payment.png)

### Tenure distribution
![Tenure distribution](visualizations/07_tenure_distribution.png)

### Correlation heatmap
![Correlation heatmap](visualizations/10_correlation_heatmap.png)

### Confusion matrices
![Confusion matrices](visualizations/13_confusion_matrices.png)

### ROC curves
![ROC curves](visualizations/14_roc_curves.png)

### Model comparison
![Cross-validation model comparison](visualizations/15_model_comparison_cv.png)

### Feature importance
![Feature importance](visualizations/17_feature_importance.png)

### Customer segments
![Customer segments](visualizations/19_segments_tenure_charges.png)

### Segment churn rates
![Segment churn](visualizations/23_segment_churn.png)

## Notes and limitations
- The dataset is a single snapshot and does not indicate when a customer will leave.
- The 0.5 decision threshold was not tuned to business costs.
- Churn patterns are associations, not proof of causation.
- Test metrics are estimates for this split and should not be interpreted as guarantees of future performance.
