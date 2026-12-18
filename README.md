# 📉 Customer Churn Prediction

[![tests](https://github.com/omshivbhosale/Customer-Churn-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/omshivbhosale/Customer-Churn-Prediction/actions/workflows/tests.yml)

Predicts which telecom customers are about to leave, explains **why**, and decides **customer by customer** whether a retention offer pays off. Estimated value: **~$266K per year** vs doing nothing, and almost **2× more** than contacting every customer.

**🔗 Live demo:** [customer-churn-prediction-omkar.streamlit.app](https://customer-churn-prediction-omkar.streamlit.app/)

![Churn by contract](images/churn_by_Contract.png)

## The problem

A telecom company loses **26.5%** of its customers. Churned customers made up **$139K per month (~$1.67M per year)**, which is **30.5% of revenue**: the company is losing its higher-paying customers. The goal is to find at-risk customers early so the retention team can make them an offer.

## Results

| | Value |
|---|---|
| Model | Logistic Regression |
| Test ROC-AUC | **0.842** (cross-validation: 0.846, so no overfitting) |
| Who gets an offer | Customers where **churn probability × 30% × 12 × monthly charge ≥ $50** |
| Churners reached | **80.2%** (300 of 374 on the test set), leaving out those who cost more to save than they bring in |

**Business value on the test set (1,409 customers):**

| Strategy | Profit |
|---|---|
| Do nothing | $0 |
| Contact every customer | $27,524 |
| One threshold for everyone (0.40) | $52,010 |
| **Per-customer rule** | **$53,208** |
| Perfect model (upper limit) | $79,274 |

Assumptions: a retention offer costs $50, 30% of contacted churners stay, and a saved customer stays 12 more months.

**Why not one threshold?** Someone paying $100 a month is worth an offer at a 14% churn risk; someone paying $20 only at 69%. In cross-validation this raised profit by **4.7%** ($221,082 → $231,453, 95% interval of the gain $6,331 to $14,540) and it won under all 9 combinations of offer cost and success rate tested. On the smaller test set the gain is 2.3%, with an interval (−$629 to $3,229) that includes zero.

![Who is worth an offer](images/contact_rule.png)

## Key insights

- **New customers are the biggest risk:** 52.9% churn in the first 6 months vs 9.5% after 4 years.
- **Month-to-month contracts** churn at 42.7% vs 2.8% for two-year contracts.
- **Fiber optic** customers churn at 41.9%, despite it being the premium service. Worth investigating price or quality.
- **Electronic check** payers churn at 45.3% vs ~15% for automatic payments.

| Profit at each single threshold | What drives churn (SHAP) |
|---|---|
| ![Profit](images/profit_by_threshold.png) | ![SHAP](images/shap_beeswarm.png) |

## Approach

1. **[Data cleaning](notebooks/01_data_cleaning.ipynb):** found 11 blank `TotalCharges` values, all for brand-new customers (tenure 0), and filled them with 0 instead of the mean.
2. **[EDA](notebooks/02_eda.ipynb):** churn rate by segment, tenure and charges, and the revenue lost to churn.
3. **[Modeling](notebooks/03_modeling.ipynb):**
   - Stratified 80/20 split; preprocessing inside a scikit-learn `Pipeline` to prevent data leakage
   - Compared a baseline, logistic regression, Random Forest and XGBoost with 5-fold cross-validation
   - Default tree models overfit (train AUC 1.00 vs 0.82 validation). Once tuned they **matched but did not beat** logistic regression, so I kept the simpler model.
   - Chose the threshold that maximizes profit on cross-validation, then opened the test set once.
   - This first version used one threshold; step 5 replaces it.
4. **[Explainability](notebooks/04_explainability.ipynb):** coefficients and SHAP, globally and for single customers.
5. **[Profit targeting](notebooks/05_profit_targeting.ipynb):** replaced the single threshold with a per-customer decision, dropped class balancing because it inflated the probabilities (average prediction 41% vs a real 27%), and tuned CatBoost with **Optuna**. Runs are tracked in **MLflow**.
6. **[Streamlit app](app/app.py):** enter a customer, get their churn probability, whether an offer pays off under your own cost assumptions, and the top reasons.

| Model (5-fold CV) | Recall | ROC-AUC |
|---|---|---|
| Baseline (always "stay") | 0.000 | 0.500 |
| Logistic Regression | 0.543 | 0.846 |
| **Logistic Regression (balanced)** | **0.801** | **0.846** |
| Random Forest (tuned) | 0.782 | 0.847 |
| XGBoost (tuned) | 0.797 | 0.846 |
| CatBoost (tuned with Optuna) | – | 0.850 |

CatBoost ranks customers slightly better, but with the per-customer rule it earned a little less than logistic regression ($229,312 vs $231,453 in cross-validation), so the simpler model stays.

## Project structure

```
├── app/app.py           # Streamlit app
├── data/                # raw and cleaned data
├── images/              # charts used in this README
├── models/              # saved pipeline + threshold
├── notebooks/           # 01 cleaning → 02 EDA → 03 modeling → 04 explainability → 05 profit targeting
├── tests/               # checks the README results and that the app runs (GitHub Actions)
├── requirements.txt
└── requirements-experiments.txt   # extra packages for notebook 05
```

## How to run

```bash
git clone https://github.com/omshivbhosale/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

To rerun the experiments and browse them in MLflow:

```bash
pip install -r requirements-experiments.txt
# run notebooks/05_profit_targeting.ipynb, then:
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## Limitations and next steps

- Business assumptions ($50 offer, 30% success) are estimates. They can be changed in the app's sidebar. Real campaign data would replace them.
- The dataset is a single snapshot. A real system would retrain regularly and monitor for drift.
- Next: A/B test the retention offers to measure the real success rate.

**Data:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers).
