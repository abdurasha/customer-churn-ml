from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "reports" / ".matplotlib"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def plot_churn_overview(data: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    churn_counts = data["churn"].map({0: "Retained", 1: "Churned"}).value_counts()
    sns.barplot(x=churn_counts.index, y=churn_counts.values, ax=axes[0, 0], palette=["#2d6a4f", "#d62828"])
    axes[0, 0].set_title("Customer Churn Distribution")
    axes[0, 0].set_ylabel("Customers")

    sns.histplot(data=data, x="tenure_months", hue="churn", bins=24, multiple="stack", ax=axes[0, 1])
    axes[0, 1].set_title("Tenure by Churn")
    axes[0, 1].set_xlabel("Tenure months")

    sns.boxplot(data=data, x="contract", y="monthly_charges", hue="churn", ax=axes[1, 0])
    axes[1, 0].set_title("Monthly Charges by Contract")
    axes[1, 0].tick_params(axis="x", rotation=15)

    churn_by_contract = data.groupby("contract")["churn"].mean().sort_values(ascending=False)
    sns.barplot(x=churn_by_contract.index, y=churn_by_contract.values, ax=axes[1, 1], color="#457b9d")
    axes[1, 1].set_title("Churn Rate by Contract")
    axes[1, 1].set_ylabel("Churn rate")
    axes[1, 1].tick_params(axis="x", rotation=15)
    axes[1, 1].set_ylim(0, 1)

    figure.suptitle("Customer Churn Dataset Overview", fontsize=16, fontweight="bold")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "churn_overview.png", dpi=160)
    plt.close(figure)


def plot_model_comparison() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rows = []
    for model_name, model_metrics in metrics["metrics"].items():
        for metric_name, value in model_metrics.items():
            rows.append({"model": model_name, "metric": metric_name, "value": value})
    frame = pd.DataFrame(rows)
    frame = frame[frame["metric"].isin(["roc_auc", "precision", "recall", "f1"])]

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(data=frame, x="metric", y="value", hue="model", ax=axis)
    axis.set_title("Model Comparison on Test Set")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_xlabel("")
    axis.legend(title="Model", loc="lower right")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "model_comparison.png", dpi=160)
    plt.close(figure)


def plot_dashboard_preview(data: pd.DataFrame) -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    best_name = metrics["best_model"]
    best_metrics = metrics["metrics"][best_name]
    churn_rate = data["churn"].mean()

    sns.set_theme(style="whitegrid")
    figure = plt.figure(figsize=(14, 8))
    grid = figure.add_gridspec(3, 4, height_ratios=[0.7, 1, 2.4], hspace=0.45, wspace=0.35)

    title_axis = figure.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_axis.text(0, 0.65, "Customer Churn Prediction Dashboard", fontsize=24, fontweight="bold")
    title_axis.text(0, 0.15, "Retention-risk scoring demo with trained machine learning model", fontsize=13)

    cards = [
        ("Best model", best_name.replace("_", " ").title()),
        ("ROC-AUC", f"{best_metrics['roc_auc']:.3f}"),
        ("Recall", f"{best_metrics['recall']:.3f}"),
        ("Churn rate", f"{churn_rate:.1%}"),
    ]
    for index, (label, value) in enumerate(cards):
        axis = figure.add_subplot(grid[1, index])
        axis.set_facecolor("#f8fafc")
        value_size = 16 if len(value) > 12 else 22
        axis.text(0.06, 0.65, value, fontsize=value_size, fontweight="bold", transform=axis.transAxes)
        axis.text(0.06, 0.28, label, fontsize=11, color="#475569", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#cbd5e1")

    left_axis = figure.add_subplot(grid[2, :2])
    risk_by_contract = data.groupby("contract")["churn"].mean().sort_values(ascending=False)
    sns.barplot(x=risk_by_contract.values, y=risk_by_contract.index, ax=left_axis, color="#2563eb")
    left_axis.set_title("Churn Risk by Contract")
    left_axis.set_xlabel("Churn rate")
    left_axis.set_xlim(0, 1)

    right_axis = figure.add_subplot(grid[2, 2:])
    sns.scatterplot(
        data=data.sample(min(700, len(data)), random_state=42),
        x="tenure_months",
        y="monthly_charges",
        hue="churn",
        palette={0: "#2d6a4f", 1: "#d62828"},
        alpha=0.65,
        ax=right_axis,
    )
    right_axis.set_title("Tenure vs Monthly Charges")
    right_axis.set_xlabel("Tenure months")
    right_axis.set_ylabel("Monthly charges")
    right_axis.legend(title="Churn", labels=["Retained", "Churned"])

    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "dashboard_preview.png", dpi=160)
    plt.close(figure)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    plot_churn_overview(data)
    plot_model_comparison()
    plot_dashboard_preview(data)
    print("Saved churn_overview.png, model_comparison.png and dashboard_preview.png")


if __name__ == "__main__":
    main()
