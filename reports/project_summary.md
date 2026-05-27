# Project Summary

## Goal

Predict whether a telecom customer is likely to churn and provide a reusable workflow for retention-risk scoring.

## Modeling Approach

The project uses a supervised binary classification setup. The target variable is `churn`, where `1` means the customer left and `0` means the customer stayed.

The pipeline includes:

- Synthetic dataset generation with realistic telecom customer behavior.
- Train/test split with stratification to preserve churn distribution.
- Numeric scaling and one-hot encoding for categorical variables.
- Comparison of Logistic Regression, Random Forest, and Gradient Boosting.
- Selection of the best model by ROC-AUC.

## Why These Metrics

- ROC-AUC shows how well the model ranks customers by churn risk.
- Recall matters because missing a likely churner can cost revenue.
- Precision matters because retention offers have a cost.
- F1 balances precision and recall.

## Next Improvements

- Add real-world data from a telecom churn dataset.
- Tune thresholds based on retention campaign budget.
- Add feature importance or SHAP explanations.
- Track experiments with MLflow.
- Deploy the model as a FastAPI endpoint.

