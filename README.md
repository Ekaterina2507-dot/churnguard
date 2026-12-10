# 🛡️ ChurnGuard

Early-warning system for customer churn. Upload a list of subscription customers and get a
ranking of those most likely to leave, together with the main reasons - so a retention offer
(a discount, a better plan, a call) goes only to customers who really need it.

Project for the *Machine Learning Runtime Environments (SUML)* course, PJATK 2026/2027.
Authors: s28181, s29858, s31219.

## Why it matters

Winning a new customer costs several times more than keeping an existing one. Most companies
only learn that a customer is gone after the fact. ChurnGuard shows the risk in advance and
explains it, so the marketing budget is spent where it prevents the most lost revenue.

## Project structure

```
data/      data layer   - load (file or download), clean, split
model/     model layer  - train, evaluate, predict, explain (SHAP)
app/       app layer    - Streamlit interface (ui.py) and FastAPI service (api.py)
tests/     automated tests (pytest)
datasets/raw/   put the dataset file here
artifacts/      trained model + metrics (created automatically, not committed)
config.py       all paths, column names and settings in one place
streamlit_app.py  entry point of the web interface
```

The layers only talk to each other through small functions: `app` calls
`model.predict.score_customers`, which uses `data.clean` and the saved model.

## Quick start

Requires Python 3.11 or newer. No system configuration is needed.

```bash
pip install -r requirements.txt     # 1. install packages
streamlit run streamlit_app.py      # 2. start the web app
```

On the first start the app trains the model automatically (about 10-60 seconds). You can also
train it explicitly:

```bash
python -m model.train
```

### Dataset

[Telco Customer Churn (IBM) on Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset)
- 7043 customers of a telecom company, 26.5% of them churned.

Put the downloaded file (`.xlsx` or `.csv`) into `datasets/raw/`. If the folder is empty, the
program downloads the IBM CSV version of the same data by itself, so nothing has to be set up
manually. Both versions are handled by the same code.

The Kaggle Excel version contains columns that already reveal the answer or are only known after
the customer left (`Churn Label`, `Churn Value`, `Churn Score`, `CLTV`, `Churn Reason`). They are
removed during cleaning (data leakage) - otherwise the model would look perfect and be useless.

### Input format for scoring

A CSV/Excel file or JSON objects with the columns below (named as in the dataset,
extra columns are ignored, `customerID` is optional and returned with the result):

| Column | Example |
|---|---|
| gender, SeniorCitizen, Partner, Dependents | Female, 0, Yes, No |
| tenure (months) | 12 |
| PhoneService, MultipleLines, InternetService | Yes, No, Fiber optic |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport | No |
| StreamingTV, StreamingMovies | Yes |
| Contract, PaperlessBilling, PaymentMethod | Month-to-month, Yes, Electronic check |
| MonthlyCharges, TotalCharges | 70.35, 840.2 |

Output per customer: `churn_probability` (0-1), `risk_level` (low < 30%, medium < 60%,
high), and `top_factors` - the features that push this customer towards leaving.

## Using the API

```bash
uvicorn app.api:app --reload        # interactive docs at http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customers": [{"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85}]
}'
```

Other endpoints: `GET /health`, `GET /metrics`.

## Model

Three classifiers (logistic regression, random forest, XGBoost) are compared with 5-fold
cross-validation on the training part (80%); the one with the best ROC-AUC is retrained and
evaluated on the untouched test part (20%). Class imbalance is handled with class weights.
Decisions are explained with SHAP.

Results on the IBM CSV (re-created by `python -m model.train`, saved in `artifacts/metrics.json`):

| Metric | Test set |
|---|---|
| ROC-AUC | 0.84 |
| Recall (churners caught) | 0.78 |
| Precision | 0.50 |

Recall is prioritised because missing a customer who leaves costs more than offering a discount
to one who would have stayed.

## Quality checks

```bash
pip install -r requirements-dev.txt
pytest                              # unit and API tests
pylint $(git ls-files '*.py')       # code quality, target >= 9/10
```

Both run automatically on every push and pull request (GitHub Actions, `.github/workflows`).

## Docker

```bash
docker build -t churnguard .
docker run -p 8501:8501 churnguard   # http://localhost:8501
```

## Team workflow

- `main` is always working; every task is a branch (`feature/data`, `feature/model`,
  `feature/app`) merged through a pull request reviewed by another team member.
- Tasks and deadlines are tracked as GitHub Issues.
- Run `pylint` and `pytest` before every pull request.
