"""Smoke tests: the saved model reproduces the README results and the app runs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from churn import clean_customers, decide, load_models, still_here  # noqa: E402


@pytest.fixture(scope="module")
def saved():
    return load_models()[0]


@pytest.fixture(scope="module")
def test_customers():
    """The 1,409 customers no model was trained on."""
    df = pd.read_csv(ROOT / "data" / "churn_clean.csv")
    return train_test_split(df, test_size=0.2, stratify=df["Churn"], random_state=42)[1]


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


def test_survival_rule_reproduces_readme_results(test_customers):
    churn, survival = load_models()
    result = decide(churn, survival, test_customers)
    left = test_customers["Churn"] == 1
    profit = result["send_offer"] * (0.30 * result["months_if_kept"] * test_customers["MonthlyCharges"] * left - 50)
    assert result["send_offer"].sum() == pytest.approx(588, abs=2)
    assert (result["send_offer"] & left).sum() == pytest.approx(276, abs=2)
    assert profit.sum() == pytest.approx(36190, abs=300)


def test_survival_curves_make_sense(test_customers):
    _, survival = load_models()
    chance = still_here(survival, test_customers, range(0, 25))
    assert np.allclose(chance[:, 0], 1)                       # everyone is here today
    assert (np.diff(chance, axis=1) <= 1e-12).all()           # and the chance only goes down
    assert chance.min() >= 0


def test_original_telco_file_is_accepted():
    """The raw Kaggle file has SeniorCitizen as 0/1 and blank TotalCharges for new customers."""
    raw = pd.read_csv(ROOT / "data" / "telco_churn.csv")
    cleaned = clean_customers(raw)
    expected = pd.read_csv(ROOT / "data" / "churn_clean.csv")
    assert (cleaned["SeniorCitizen"] == expected["SeniorCitizen"]).all()
    assert np.allclose(cleaned["TotalCharges"], expected["TotalCharges"])


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns="Contract"), "Missing columns: Contract"),
    (lambda d: d.assign(Contract="Weekly"), "Column Contract, row 2"),
    (lambda d: d.assign(MonthlyCharges="abc"), "Column MonthlyCharges needs a valid number in row 2"),
    (lambda d: d.head(0), "no customers"),
])
def test_bad_files_get_a_clear_message(change, message):
    sample = pd.read_csv(ROOT / "data" / "sample_customers.csv")
    with pytest.raises(ValueError, match=message):
        clean_customers(change(sample))


def test_customer_list_tab_ranks_the_example_file():
    app = run_app()
    next(c for c in app.checkbox if c.label == "Use the example file").check().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert len(table) == 100
    assert table["expected_profit"].is_monotonic_decreasing
