import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------- Part A: load the model ----------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from churn import (CATEGORIES, HORIZON, NUMBER_COLS, add_features, clean_customers,  # noqa: E402
                   decide, load_models, still_here)


@st.cache_resource
def load_everything():
    churn, survival = load_models()
    pipe = churn["model"]

    # The "average customer", used as the starting point for explanations
    data = pd.read_csv(ROOT / "data" / "churn_clean.csv")
    X_all = add_features(data.drop(columns=["Churn"]))
    average_customer = pipe.named_steps["prep"].transform(X_all).mean(axis=0)
    return churn, survival, average_customer


churn, survival, average_customer = load_everything()
pipe = churn["model"]

st.set_page_config(page_title="Churn Risk Predictor", page_icon="📉")
st.title("📉 Customer Churn Risk Predictor")
st.write("Enter a customer's details to see how likely they are to leave, why, and whether a retention offer pays off.")

with st.sidebar:
    st.header("Business assumptions")
    offer_cost = st.slider("Cost of one offer ($)", 10, 200, churn["offer_cost"], step=5)
    success_rate = st.slider("Contacted churners who stay (%)", 5, 60, round(churn["success_rate"] * 100), step=5) / 100
    st.caption(f"How long a saved customer stays is estimated for each customer, counting at most the next {HORIZON} months.")


def money(amount):
    return f"{'-' if round(amount) < 0 else ''}${abs(amount):,.0f}"


one_customer, customer_list = st.tabs(["One customer", "Customer list"])

with one_customer:
    # ---------- Part B: inputs ----------
    st.subheader("Account")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 3)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)",
                                                  "Credit card (automatic)"])
    with col2:
        monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, step=5.0)
        paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)

    st.subheader("Customer")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
    with col2:
        partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
        dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)

    st.subheader("Services")
    col1, col2 = st.columns(2)
    with col1:
        phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
        multiple = st.radio("Multiple lines", ["No", "Yes"], horizontal=True)
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    with col2:
        extras = st.multiselect(
            "Internet add-ons",
            ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
             "StreamingTV", "StreamingMovies"],
        )

    # Build one row in exactly the same format as the training data
    customer = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple if phone == "Yes" else "No phone service",
        "InternetService": internet, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
    }
    for addon in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies"]:
        if internet == "No":
            customer[addon] = "No internet service"
        else:
            customer[addon] = "Yes" if addon in extras else "No"

    customer = pd.DataFrame([customer])
    X_new = add_features(customer)

    # ---------- Part C: predict and decide ----------
    result = decide(churn, survival, customer, offer_cost, success_rate).iloc[0]

    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Churn probability", f"{result.churn_risk:.0%}")
    col2.metric("Break-even", f"{result.break_even:.0%}" if result.break_even <= 1 else "never",
                help="How likely this customer must be to leave before an offer is worth its cost.")
    col3.metric("Months if kept", f"{result.months_if_kept:.1f} of {HORIZON}",
                help="If the offer works: how many of the next 12 months similar customers stay, on average.")
    col4.metric("Expected profit", money(result.expected_profit))
    if result.send_offer:
        st.error("⚠️ **Send a retention offer:** it is expected to bring in more than it costs.")
    else:
        st.success("✅ **No offer:** it is expected to cost more than it brings in.")

    st.subheader("How long are they likely to stay?")
    months = list(range(0, 25))
    curves = {"This customer": still_here(survival, customer, months)[0]}
    if contract == "Month-to-month":
        one_year = customer.assign(Contract="One year")
        curves["On a one-year contract"] = still_here(survival, one_year, months)[0]
    st.line_chart(pd.DataFrame(curves, index=pd.Index(months, name="Months from now")) * 100,
                  y_label="Chance of still being here (%)", x_label="Months from now")
    if contract == "Month-to-month":
        new_risk = decide(churn, survival, one_year).iloc[0].churn_risk
        st.info(f"**What if they moved to a one-year contract?** Churn probability {result.churn_risk:.0%} → {new_risk:.0%}. "
                "This compares similar customers. It does not prove that switching someone's contract would keep them.")


    # ---------- Part D: explain ----------
    prep = pipe.named_steps["prep"]
    logreg = pipe.named_steps["model"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    x_ready = prep.transform(X_new)[0]
    contributions = pd.Series(logreg.coef_[0] * (x_ready - average_customer), index=names)

    # Add the one-hot pieces back together: Contract_One year + Contract_Two year + ... -> Contract
    by_feature = {}
    for col in X_new.columns:
        by_feature[col] = contributions[[n for n in names
                                         if n == col or n.startswith(col + "_")]].sum()
    by_feature = pd.Series(by_feature)
    top = by_feature.reindex(by_feature.abs().sort_values(ascending=False).index).head(6)

    st.subheader("Why?")
    st.caption("Red pushes toward churn, green toward staying (compared with an average customer).")
    st.bar_chart(pd.DataFrame({"Pushes to churn": top.clip(lower=0),
                               "Pushes to stay": top.clip(upper=0)}),
                 horizontal=True, sort=False, color=["#d62728", "#2ca02c"])

with customer_list:
    # ---------- Part E: a whole customer list ----------
    st.write("Upload a customer list to see who is worth an offer, best first.")
    sample = pd.read_csv(ROOT / "data" / "sample_customers.csv")
    st.download_button("Download an example file", sample.to_csv(index=False), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Customer list (CSV)", type="csv")
    use_sample = st.checkbox("Use the example file", value=False)

    with st.expander("Which columns does the file need?"):
        st.write("**Numbers:** " + ", ".join(NUMBER_COLS))
        st.write("**Text:** " + "; ".join(f"{col} ({', '.join(values)})" for col, values in CATEGORIES.items()))
        st.write("Extra columns, such as a customer ID, are kept. The file is only used for this calculation and is not saved by the app.")

    if upload is not None or use_sample:
        try:
            customers = clean_customers(pd.read_csv(upload) if upload is not None else sample)
        except (ValueError, UnicodeDecodeError) as problem:      # pandas' CSV errors are ValueErrors too
            st.error(f"This file can't be used. {problem}")
            st.stop()

        ranked = decide(churn, survival, customers, offer_cost, success_rate).round(
            {"churn_risk": 3, "months_if_kept": 1, "break_even": 3, "expected_profit": 2})
        extra = [c for c in customers.columns if c not in CATEGORIES and c not in NUMBER_COLS and c not in ranked]
        ranked = ranked[["churn_risk", "expected_profit", "send_offer", "months_if_kept", "break_even"]]
        ranked = customers[extra + ["tenure", "Contract", "MonthlyCharges"]].join(ranked)
        ranked = ranked.sort_values("expected_profit", ascending=False)
        offers = ranked[ranked["send_offer"]]

        col1, col2, col3 = st.columns(3)
        col1.metric("Customers", f"{len(ranked):,}")
        col2.metric("Worth an offer", f"{len(offers):,}")
        col3.metric("Expected profit", money(offers["expected_profit"].sum()))
        st.dataframe(ranked, hide_index=True, column_config={
            "churn_risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1, format="percent"),
            "break_even": st.column_config.NumberColumn("Break-even", format="percent"),
            "months_if_kept": "Months if kept", "expected_profit": st.column_config.NumberColumn("Expected profit", format="dollar"),
            "send_offer": "Send offer", "MonthlyCharges": st.column_config.NumberColumn("Monthly bill", format="dollar")})
        st.download_button("Download the ranked list", ranked.to_csv(index=False), "who_to_contact.csv", "text/csv")
