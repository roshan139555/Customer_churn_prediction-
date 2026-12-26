-- name: total_customers
SELECT COUNT(*) AS total_customers FROM customers;

-- name: churned_customers
SELECT SUM(Churn = 'Yes') AS churned_customers FROM customers;

-- name: churn_percentage
SELECT ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct FROM customers;

-- name: churn_by_gender
SELECT gender, COUNT(*) AS customers, SUM(Churn = 'Yes') AS churned,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM customers GROUP BY gender ORDER BY churn_pct DESC;

-- name: churn_by_contract
SELECT Contract, COUNT(*) AS customers, SUM(Churn = 'Yes') AS churned,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM customers GROUP BY Contract ORDER BY churn_pct DESC;

-- name: churn_by_payment_method
SELECT PaymentMethod, COUNT(*) AS customers, SUM(Churn = 'Yes') AS churned,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM customers GROUP BY PaymentMethod ORDER BY churn_pct DESC;

-- name: churn_by_internet_service
SELECT InternetService, COUNT(*) AS customers, SUM(Churn = 'Yes') AS churned,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM customers GROUP BY InternetService ORDER BY churn_pct DESC;

-- name: average_monthly_charges
SELECT ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges FROM customers;

-- name: average_tenure
SELECT ROUND(AVG(tenure), 2) AS avg_tenure_months FROM customers;

-- name: high_value_summary
-- High value = top 10% of customers by TotalCharges.
WITH ranked AS (
    SELECT *, NTILE(10) OVER (ORDER BY TotalCharges DESC) AS decile FROM customers
)
SELECT COUNT(*) AS customers, ROUND(MIN(TotalCharges), 2) AS min_total,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly, ROUND(AVG(tenure), 1) AS avg_tenure,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM ranked WHERE decile = 1;

-- name: top_10_high_value_customers
SELECT customerID, tenure, MonthlyCharges, TotalCharges, Contract, Churn
FROM customers ORDER BY TotalCharges DESC LIMIT 10;

-- name: tenure_groups
SELECT CASE
         WHEN tenure <= 12 THEN '00-12 months'
         WHEN tenure <= 24 THEN '13-24 months'
         WHEN tenure <= 48 THEN '25-48 months'
         ELSE '49-72 months'
       END AS tenure_group,
       COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 2) AS share_pct,
       ROUND(100.0 * AVG(Churn = 'Yes'), 2) AS churn_pct
FROM customers GROUP BY tenure_group ORDER BY tenure_group;
