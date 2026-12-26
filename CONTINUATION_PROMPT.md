Act as a Senior ML Engineer. I have attached my completed project "customer-churn-prediction"
(IBM Telco data). Read README.md, src/ and reports/ first, then run `python run_all.py` and
`python -m unittest discover -s tests` to confirm the current state before changing anything.

Current results: tuned Random Forest, test recall 0.786, precision 0.528, F1 0.632, ROC-AUC 0.844.
It is effectively tied with Logistic Regression. K-Means uses k=4 with a weak silhouette (0.364).

Improve it in this order:
1. Calibrate probabilities (CalibratedClassifierCV); report Brier score and a reliability curve.
2. Choose the decision threshold from out-of-fold training predictions using stated business
   costs (ask me for them).
3. Compare HistGradientBoostingClassifier using the same split and CV.
4. Add SHAP explanations, including the top reasons for each prediction in predict.py.
5. Check cluster stability across seeds and bootstrap samples; compare k=3, 4 and 5.
6. Add a GitHub Actions workflow and more tests.
7. Write interview notes explaining each design choice.

Rules: use only the existing CSV, no synthetic data, no frontend or backend or API.
Never use the test set for selection. Do not invent metrics; execute everything and report
honestly, including changes that do not help. Update the notebooks and README to match.
