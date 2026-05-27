from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "customer_churn.csv"


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def generate_customer_churn_data(n_rows: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    tenure_months = rng.integers(1, 73, size=n_rows)
    senior_citizen = rng.binomial(1, 0.16, size=n_rows)
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.24, 0.21],
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n_rows, p=[0.35, 0.48, 0.17])
    online_security = rng.choice(["Yes", "No"], size=n_rows, p=[0.42, 0.58])
    tech_support = rng.choice(["Yes", "No"], size=n_rows, p=[0.38, 0.62])
    streaming_tv = rng.choice(["Yes", "No"], size=n_rows, p=[0.45, 0.55])
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.60, 0.40])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_rows,
        p=[0.35, 0.18, 0.23, 0.24],
    )

    base_charge = rng.normal(55, 14, size=n_rows)
    fiber_extra = np.where(internet_service == "Fiber optic", 25, 0)
    no_internet_discount = np.where(internet_service == "No", -28, 0)
    streaming_extra = np.where(streaming_tv == "Yes", 10, 0)
    support_extra = np.where(tech_support == "Yes", 6, 0)
    monthly_charges = np.clip(
        base_charge + fiber_extra + no_internet_discount + streaming_extra + support_extra,
        18,
        125,
    ).round(2)
    total_charges = (monthly_charges * tenure_months * rng.normal(1.0, 0.08, size=n_rows)).round(2)
    support_tickets = rng.poisson(
        lam=np.where(contract == "Month-to-month", 1.5, 0.8) + np.where(internet_service == "Fiber optic", 0.6, 0)
    )

    churn_logit = (
        -2.2
        + 1.35 * (contract == "Month-to-month")
        - 0.75 * (contract == "Two year")
        + 0.75 * (internet_service == "Fiber optic")
        + 0.55 * (payment_method == "Electronic check")
        + 0.45 * (paperless_billing == "Yes")
        + 0.35 * senior_citizen
        - 0.025 * tenure_months
        + 0.018 * monthly_charges
        + 0.20 * support_tickets
        - 0.40 * (tech_support == "Yes")
        - 0.35 * (online_security == "Yes")
        - 0.20 * (dependents == "Yes")
    )
    churn_probability = sigmoid(churn_logit)
    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{idx:05d}" for idx in range(1, n_rows + 1)],
            "tenure_months": tenure_months,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "contract": contract,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "churn": churn,
        }
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = generate_customer_churn_data()
    data.to_csv(DATA_PATH, index=False)
    churn_rate = data["churn"].mean()
    print(f"Saved {len(data):,} rows to {DATA_PATH}")
    print(f"Churn rate: {churn_rate:.1%}")


if __name__ == "__main__":
    main()

