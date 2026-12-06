# Customer Churn Prediction: Report

**Author:** Ankit
**Notebook:** `Data_analysis_of_the_file.ipynb`
**Data:** `churn-ml-data.csv`

## 1. Objective

Predict whether a telecom customer will churn (leave the service) so the company can contact at-risk customers early. This is a binary classification problem with `Churn` as the target.

Only about 85% of customers stay, so accuracy alone is misleading: a model that predicts "no churn" for everyone would already be 85% accurate while catching no churners. Missing a churner (false negative) costs the company a customer, while a false alarm (false positive) only costs a retention offer. For this reason, recall, precision, F1 and ROC-AUC are used alongside accuracy.

## 2. Data

- 2,666 customers and 20 columns (state, area code, plans, day/evening/night/international minutes, calls and charges, customer service calls, and Churn).
- No missing values and no duplicate rows. `Churn` is boolean.
- 14.6% of customers churned, so the data is imbalanced.
- A few rows have zero values (2 rows for day minutes, 2 for day calls, 1 for evening minutes). They were kept, because there are very few of them and no row was removed or altered.

## 3. Exploratory data analysis

- **International plan:** customers with the plan churn at 43.7%, compared with 11.3% without it.
- **Voice mail plan:** customers with the plan churn less (8.9%) than those without it (16.7%).
- **Customer service calls** is the strongest signal. Churn stays at about 10-14% for 0-3 calls, then jumps to 48% at 4 calls and 59-62% at 5-7 calls. The 8- and 9-call groups show 100% churn but are very small, so they should be interpreted with caution.
- **Day minutes:** churned customers talk more during the day (average of about 205 minutes vs 175 for customers who stayed).
- **Correlation:** each minutes column has a correlation of 1.00 with its charge column, so the charge columns carry no extra information. The strongest correlation with Churn is only about 0.20 (customer service calls and day minutes), so no single feature explains churn on its own.

## 4. Data preparation

- The four charge columns were dropped because each is calculated from its minutes column. `Churn` was separated as the target.
- `Area code` was treated as a category, because it is a label and not a quantity.
- The data was split 80/20 into train (2,132 rows) and test (534 rows), stratified on `Churn` so both sets keep the same churn rate (about 14.6%). The random seed is 42.
- Categorical columns (State, Area code, International plan, Voice mail plan) were one-hot encoded and numeric columns were scaled. Both steps are inside a scikit-learn pipeline, so they are fitted on training data only and nothing leaks from the test set.

## 5. Models and results

All models were compared with 5-fold stratified cross-validation on the training set only.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (most frequent) | 0.855 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.867 | 0.602 | 0.274 | 0.374 | 0.818 |
| Random Forest | 0.939 | 0.978 | 0.590 | 0.734 | 0.918 |
| Gradient Boosting | 0.949 | 0.897 | 0.735 | 0.807 | 0.926 |
| Logistic Regression (balanced) | 0.768 | 0.349 | 0.690 | 0.463 | 0.815 |
| Random Forest (balanced) | 0.924 | 0.948 | 0.500 | 0.653 | 0.920 |

**Observations**

- The Dummy model reaches 85.5% accuracy with zero recall, which confirms that accuracy is misleading here.
- Class balancing raised logistic regression recall from 0.27 to 0.69, but precision dropped from 0.60 to 0.35, meaning many false alarms.
- Balancing did not improve random forest recall (0.59 to 0.50), so choosing the decision threshold mattered more than the class weight.
- Gradient boosting had the best cross-validation scores (F1 0.81, recall 0.735, ROC-AUC 0.926).

## 6. Final model and test results

The final model is the balanced random forest. The decision threshold (0.357) was chosen on out-of-fold predictions from the training data (best F1), and the test set was used once, at the end.

| Metric (test set, 534 customers) | Value |
|---|---|
| Recall (churned) | 0.76 |
| Precision (churned) | 0.78 |
| F1 (churned) | 0.77 |
| Accuracy | 0.93 |
| ROC-AUC | 0.888 |
| PR-AUC | 0.815 |

The model catches about 76% of the churners in the test set, and about 78% of the customers it flags as churners actually churn. Gradient boosting scored higher in cross-validation and is the natural next model to evaluate with the same procedure.

## 7. What drives churn

The most important features in the random forest are total day minutes and customer service calls, followed by evening, international and night minutes and the international plan. This agrees with the exploratory analysis.

## 8. Recommendations

1. **Follow up after the 3rd customer service call.** Churn rises from about 10-14% for 0-3 calls to 48% at 4 calls, so a dedicated follow-up or escalation at that point could prevent losses.
2. **Review the international plan.** Customers with it churn at 43.7% versus 11.3% without it. The company should check pricing and call quality and offer these customers retention deals.
3. **Review plans for heavy daytime users.** Churners average more day minutes, and total day minutes is the top feature in the model.

## 9. Limitations

- Small dataset (2,666 rows) with only about 14-15% churners.
- The threshold was chosen on one dataset, so results may differ on new customers.
- The data only describes usage and does not include pricing, competitor offers or customer satisfaction. The model finds associations, not proven causes of churn.
- Only default model settings were used. Hyperparameter tuning and a comparison of gradient boosting on the test set were not done.

## 10. Reproducibility

Place `churn-ml-data.csv` in the same folder as the notebook and run all cells from top to bottom. Random seed: 42. Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, ydata-profiling.
