# Customer Churn Prediction

An end-to-end machine learning project for predicting telecom customer churn. The goal is to identify customers who are likely to cancel their subscription, so a retention team can prioritize outreach before revenue is lost.

## Business Problem

Customer churn is expensive because acquiring a new customer usually costs more than retaining an existing one. In this project, I built a binary classification model that estimates churn probability from customer profile, billing, contract, and service usage features.

## Project Structure

```text
customer-churn-ml/
├── app/
│   └── streamlit_app.py
├── data/
│   └── generated after running the pipeline
├── models/
│   └── generated after training
├── reports/
│   ├── project_summary.md
│   └── generated metrics and plots
├── src/
│   ├── data.py
│   ├── predict.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Methods

- Generated a realistic synthetic telecom churn dataset with customer tenure, contract type, internet service, add-ons, monthly charges, payment method, and support activity.
- Built a preprocessing pipeline for numeric and categorical features.
- Trained and compared Logistic Regression, Random Forest, and Gradient Boosting models.
- Evaluated models with ROC-AUC, F1-score, precision, recall, and a confusion matrix.
- Saved the best model as a reusable artifact for batch prediction and a Streamlit demo.

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python src/data.py
```

Train the model:

```bash
python src/train.py
```

Run a sample prediction:

```bash
python src/predict.py
```

Launch the demo app:

```bash
streamlit run app/streamlit_app.py
```

## Results

The training script writes evaluation results to `reports/metrics.json` and saves a confusion matrix plot to `reports/confusion_matrix.png`.

Current test-set results:

- Best model: Logistic Regression
- ROC-AUC: `0.803`
- Accuracy: `0.721`
- Precision: `0.645`
- Recall: `0.730`
- F1-score: `0.685`

The model is tuned toward recall-oriented churn detection, which is useful when the business goal is to catch more at-risk customers for retention outreach.

## Visual Reports

Generate all report images with:

```bash
python src/visualize.py
```

### Dashboard Preview

![Customer churn dashboard preview](reports/dashboard_preview.png)

### Dataset Overview

![Customer churn dataset overview](reports/churn_overview.png)

### Model Comparison

![Customer churn model comparison](reports/model_comparison.png)

### Confusion Matrix

![Customer churn confusion matrix](reports/confusion_matrix.png)

## Resume Bullets

- Built an end-to-end customer churn prediction pipeline using Python, pandas, scikit-learn, and Streamlit, covering data generation, preprocessing, model training, evaluation, and inference.
- Compared Logistic Regression, Random Forest, and Gradient Boosting classifiers using ROC-AUC, F1-score, precision, recall, and confusion matrix analysis.
- Packaged the best-performing model into reusable batch prediction and interactive demo workflows for retention-risk scoring.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit.
