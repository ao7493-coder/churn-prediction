# Customer Churn Prediction

A machine learning project that predicts whether a telecom customer will churn (leave the service), built as an internship assignment.

## Problem

Predict `Churn` (True/False) from customer usage and plan data. Only about 14.6% of customers churn, so the project focuses on handling class imbalance and on metrics beyond accuracy (recall, precision, F1, ROC-AUC).

## Dataset

`churn-ml-data.csv`: 2,666 customers and 20 columns (state, area code, international and voice mail plans, day/evening/night/international minutes, calls and charges, customer service calls, and Churn). There are no missing values and no duplicate rows.

## What the project covers

1. **Data audit and EDA:** shape, missing values, duplicates, churn rate, churn by plan and by customer service calls, boxplots, correlation heatmap.
2. **Data preparation:** redundant charge columns dropped, categorical encoding, stratified 80/20 train/test split, preprocessing inside a pipeline (no data leakage).
3. **Models:** Dummy baseline, logistic regression, random forest and gradient boosting, compared with 5-fold stratified cross-validation.
4. **Class imbalance:** `class_weight='balanced'` and decision threshold tuning (threshold chosen on training data only).
5. **Final evaluation:** one run on the test set with a classification report, confusion matrix, ROC-AUC and PR-AUC.
6. **Explanation:** feature importance, recommendations and limitations.

## Key results

| Metric (test set) | Value |
|---|---|
| Recall (churned) | 0.76 |
| Precision (churned) | 0.78 |
| ROC-AUC | 0.888 |
| PR-AUC | 0.815 |

Main findings: customer service calls (churn jumps from about 10-14% for 0-3 calls to 48% at 4 calls), the international plan (43.7% churn vs 11.3% without it) and total day minutes are the strongest drivers of churn.

## Files

| File | Description |
|---|---|
| `churn_analysis.ipynb` | Full analysis and modeling notebook |
| `churn-ml-data.csv` | Dataset |
| `report.md` | Written report with methods, results and recommendations |
| `README.md` | This file |

## How to run

1. Install the libraries:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn ydata-profiling
   ```
2. Keep `churn-ml-data.csv` in the same folder as the notebook.
3. Open `churn_analysis.ipynb` in Jupyter and run all cells from top to bottom. The random seed is 42, so the results are reproducible.

## Author

Ankit
