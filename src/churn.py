"""Shared code for the app, notebook 06 and the tests, so all of them decide in exactly the same way.

Two models are used together:
- models/churn_model_v2.joblib: logistic regression, how likely is this customer to leave?
- models/survival_model.joblib: log-normal survival model, how long would they stay if they are kept?
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUMBER_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
HORIZON = 12        # months ahead that count when valuing a saved customer

# Every text column and the values the models know
CATEGORIES = {
    "gender": ["Female", "Male"], "SeniorCitizen": ["No", "Yes"], "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"], "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"], "InternetService": ["DSL", "Fiber optic", "No"],
    **{c: ["No", "No internet service", "Yes"] for c in SERVICE_COLS[2:]},
    "Contract": ["Month-to-month", "One year", "Two year"], "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
}


def load_models():
    return (joblib.load(ROOT / "models" / "churn_model_v2.joblib"),
            joblib.load(ROOT / "models" / "survival_model.joblib"))


def add_features(df):
    """Must match the feature engineering in notebooks 03 and 05."""
    df = df.copy()
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    return df


def survival_inputs(df):
    """Numbers for the survival model. Tenure and TotalCharges are left out: they ARE the outcome."""
    out = pd.DataFrame({"MonthlyCharges": df["MonthlyCharges"].astype(float)}, index=df.index)
    for col in ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling"] + SERVICE_COLS:
        out[col] = (df[col] == "Yes").astype(float)
    for col, values in {"Contract": ["One year", "Two year"], "InternetService": ["Fiber optic", "No"],
                        "PaymentMethod": ["Electronic check", "Mailed check"]}.items():
        for value in values:
            out[f"{col}: {value}"] = (df[col] == value).astype(float)
    return out


def still_here(survival, df, months):
    """Chance that each customer is still here after each number of further months, given they are here today.
    Returns an array with one row per customer and one column per entry of `months`."""
    mu = survival["intercept"] + survival_inputs(df)[survival["columns"]].to_numpy() @ survival["coefs"]
    tenure = df["tenure"].to_numpy(dtype=float)

    def survive(t):
        with np.errstate(divide="ignore"):
            return norm.sf((np.log(t) - mu) / survival["sigma"])

    return np.column_stack([survive(tenure + m) / survive(tenure) for m in months])


def decide(churn, survival, df, offer_cost=50, success_rate=0.30):
    """One row per customer: churn risk, months they would stay if kept, expected profit of an offer, decision."""
    risk = churn["model"].predict_proba(add_features(df))[:, 1]
    months = still_here(survival, df, range(1, HORIZON + 1)).sum(axis=1)
    value = success_rate * months * df["MonthlyCharges"].to_numpy(dtype=float)
    return pd.DataFrame({"churn_risk": risk, "months_if_kept": months, "break_even": offer_cost / value,
                         "expected_profit": risk * value - offer_cost,
                         "send_offer": risk * value >= offer_cost}, index=df.index)


def clean_customers(raw):
    """Check an uploaded customer list and put it in the training format. Raises ValueError with a readable message."""
    df = raw.rename(columns=lambda c: str(c).strip())
    missing = [c for c in [*NUMBER_COLS, *CATEGORIES] if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if df.empty:
        raise ValueError("The file has no customers.")
    df = df.reset_index(drop=True)

    # The original Telco file stores this column as 0/1
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str).str.strip().replace({"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"})
    for col in NUMBER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[df["tenure"] == 0, "TotalCharges"].fillna(0)
    for col in NUMBER_COLS:
        bad = df.index[df[col].isna() | (df[col] < 0) | ((df[col] == 0) & (col == "MonthlyCharges"))]
        if len(bad):
            raise ValueError(f"Column {col} needs a valid number in row {bad[0] + 2}.")
    for col, allowed in CATEGORIES.items():
        df[col] = df[col].astype(str).str.strip()
        bad = df.index[~df[col].isin(allowed)]
        if len(bad):
            raise ValueError(f"Column {col}, row {bad[0] + 2}: '{df.at[bad[0], col]}' is not one of {', '.join(allowed)}.")
    return df
