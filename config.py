"""Central configuration shared by the data, model and app layers."""
from pathlib import Path

# --- Paths -------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
BACKGROUND_PATH = ARTIFACTS_DIR / "background_sample.csv"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

# --- Dataset -----------------------------------------------------------------------------------
# A file placed in datasets/raw is used first; if the folder is empty, this IBM CSV is downloaded.
SUPPORTED_EXTENSIONS = (".xlsx", ".csv")
FALLBACK_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
FALLBACK_DATASET_NAME = "Telco-Customer-Churn.csv"

# --- Columns (names after standardisation to snake_case) ---------------------------------------
ID_COLUMN = "customer_id"
TARGET_COLUMN = "churn"
# Columns the target can be derived from (Kaggle/IBM Cognos version of the dataset)
TARGET_SOURCE_COLUMNS = ("churn_value", "churn_label")

# These columns reveal the answer or are only known after the customer left (data leakage)
LEAKAGE_COLUMNS = ["churn_label", "churn_value", "churn_score", "cltv", "churn_reason"]
# Columns without predictive value for this task (constants and geography)
IGNORED_COLUMNS = [
    "count", "country", "state", "city", "zip_code", "lat_long", "latitude", "longitude",
]

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL_FEATURES = [
    "gender", "senior_citizen", "partner", "dependents", "phone_service", "multiple_lines",
    "internet_service", "online_security", "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies", "contract", "paperless_billing", "payment_method",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --- Modelling ---------------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CROSS_VALIDATION_FOLDS = 5
DECISION_THRESHOLD = 0.5
BACKGROUND_SAMPLE_SIZE = 100

# --- Presentation of results -------------------------------------------------------------------
# probability < first value -> "low", < second value -> "medium", otherwise "high"
RISK_THRESHOLDS = (0.30, 0.60)
TOP_FACTORS_COUNT = 3
