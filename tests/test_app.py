"""Smoke tests: the saved model reproduces the README results and the app runs."""
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def saved():
    return joblib.load(ROOT / "models" / "churn_model.joblib")


def run_app():
    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()


def test_saved_model_is_the_documented_one(saved):
    assert type(saved["model"].named_steps["model"]).__name__ == "LogisticRegression"
    assert saved["threshold"] == pytest.approx(0.40)


def test_saved_model_reproduces_readme_results(saved):
    """Same split as notebooks/03_modeling.ipynb."""
    df = pd.read_csv(ROOT / "data" / "churn_clean.csv")
    y = df["Churn"]
    if y.dtype != "int64":
        y = (y == "Yes").astype(int)
    X = df.drop(columns=["Churn"])
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    X["num_services"] = (X[services] == "Yes").sum(axis=1)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    proba = saved["model"].predict_proba(X_test)[:, 1]
    assert roc_auc_score(y_test, proba) == pytest.approx(0.842, abs=0.001)
    assert recall_score(y_test, proba >= saved["threshold"]) == pytest.approx(0.866, abs=0.001)


def test_app_runs_and_shows_a_probability():
    app = run_app()
    assert not app.exception
    assert app.metric[0].value.endswith("%")


def test_longer_contract_lowers_risk():
    app = run_app()
    before = int(app.metric[0].value.rstrip("%"))
    app.selectbox[0].select("Two year").run()
    assert not app.exception
    assert int(app.metric[0].value.rstrip("%")) < before
