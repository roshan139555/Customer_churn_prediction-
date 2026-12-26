# EDA findings

- **01_churn_distribution**: 26.5% churned: the classes are imbalanced.
- **02_churn_by_gender**: Female: 26.9%, Male: 26.2%
- **03_churn_by_senior**: Senior: 41.7%, Not senior: 23.6%
- **04_churn_by_contract**: Churned customers by contract: Month-to-month: 1,655, One year: 166, Two year: 48
- **05_churn_by_payment**: Electronic check: 45.3%, Mailed check: 19.1%, Bank transfer (automatic): 16.7%, Credit card (automatic): 15.2%
- **06_churn_by_internet**: Fiber optic: 41.9%, DSL: 19.0%, No: 7.4%
- **07_tenure_distribution**: Median for churners 10.0 vs retained 38.0.
- **08_monthly_charges**: Median for churners 79.7 vs retained 64.4.
- **09_total_charges**: Median for churners 703.5 vs retained 1679.5.
- **10_correlation_heatmap**: Correlation with churn: tenure -0.35, MonthlyCharges 0.19, TotalCharges -0.20. Tenure and TotalCharges are strongly related (0.83).
- **11_monthly_vs_tenure**: Customers with tenure <= 12 months and charges > $70 churn at 67.9% (n=875).
- **12_churn_pct_by_contract**: Month-to-month: 42.7%, One year: 11.3%, Two year: 2.8%

These are associations in observational data, not proof of cause. Contract, tenure, internet service and payment method are also related to one another.
