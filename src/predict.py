from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"


SAMPLE_CUSTOMER = {
    "tenure_months": 8,
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 92.5,
    "total_charges": 740.0,
    "support_tickets": 3,
}


def predict_churn(customer: dict) -> float:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train.py` first.")

    model = joblib.load(MODEL_PATH)
    customer_frame = pd.DataFrame([customer])
    probability = model.predict_proba(customer_frame)[0, 1]
    return float(probability)


def main() -> None:
    probability = predict_churn(SAMPLE_CUSTOMER)
    risk_label = "high risk" if probability >= 0.5 else "low risk"
    print(f"Churn probability: {probability:.1%} ({risk_label})")


if __name__ == "__main__":
    main()

