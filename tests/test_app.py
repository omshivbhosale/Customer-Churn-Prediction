"""Smoke tests: the saved model reproduces the README results and the app runs."""
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def saved():
    return joblib.load(ROOT / "models" / "churn_model_v2.joblib")


def run_app():
    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()


def test_saved_model_is_the_documented_one(saved):
    assert type(saved["model"].named_steps["model"]).__name__ == "LogisticRegression"
    assert saved["model"].named_steps["model"].class_weight is None      # unbalanced, so probabilities are honest
    assert (saved["offer_cost"], saved["success_rate"], saved["months_kept"]) == (50, 0.30, 12)


def test_saved_model_reproduces_readme_results(saved):
    """Same split as notebooks 03 and 05."""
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
    assert proba.mean() == pytest.approx(y_test.mean(), abs=0.02)

    value = saved["success_rate"] * saved["months_kept"] * X_test["MonthlyCharges"].to_numpy()
    contacted = proba * value >= saved["offer_cost"]
    churned = y_test.to_numpy() == 1
    assert contacted.sum() == pytest.approx(637, abs=2)
    assert (contacted & churned).sum() == pytest.approx(300, abs=2)
    assert (contacted * (value * churned - saved["offer_cost"])).sum() == pytest.approx(53208, abs=300)


def test_app_runs_and_shows_a_probability():
    app = run_app()
    assert not app.exception
    assert app.metric[0].value.endswith("%")


def test_expensive_offer_is_not_sent():
    """The decision depends on the money at stake, not only on the risk."""
    app = run_app()
    assert "Send a retention offer" in app.error[0].value
    next(s for s in app.slider if s.label.startswith("Cost")).set_value(200).run()
    assert not app.exception
    assert "No offer" in app.success[0].value


def test_longer_contract_lowers_risk():
    app = run_app()
    before = int(app.metric[0].value.rstrip("%"))
    app.selectbox[0].select("Two year").run()
    assert not app.exception
    assert int(app.metric[0].value.rstrip("%")) < before
