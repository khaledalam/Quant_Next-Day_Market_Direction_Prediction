"""Every fixed choice of the study, in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# --- Data ---------------------------------------------------------------------
TICKER = "^GSPC"
DOWNLOAD_START = "2014-01-01"
DOWNLOAD_END = "2024-12-31"  # inclusive
SAMPLE_START = "2015-01-01"
SAMPLE_END = "2024-12-31"
RAW_FILE = DATA_RAW / f"gspc_daily_{DOWNLOAD_START}_{DOWNLOAD_END}.csv"
RAW_METADATA = DATA_RAW / "metadata.json"

LARGE_MOVE_THRESHOLD = 0.10
VOLUME_FFILL_LIMIT = 1
VOLUME_UNRELIABLE_SHARE = 0.01

# --- Validation ---------------------------------------------------------------
VALIDATION_START = "2019-01-01"
TEST_START = "2023-01-01"
VALIDATION_WINDOWS = [  # (start, end) of each half-year validation fold
    ("2019-01-01", "2019-06-30"),
    ("2019-07-01", "2019-12-31"),
    ("2020-01-01", "2020-06-30"),
    ("2020-07-01", "2020-12-31"),
    ("2021-01-01", "2021-06-30"),
    ("2021-07-01", "2021-12-31"),
    ("2022-01-01", "2022-06-30"),
    ("2022-07-01", "2022-12-31"),
]
TEST_REFIT_BLOCK = 63  # trading days between refits in the test period
AUC_TIE_TOLERANCE = 0.002
SEED = 42

# --- Models -------------------------------------------------------------------
MODEL_NAMES = ["logistic_regression", "svm", "random_forest", "xgboost"]
REFERENCE_NAMES = ["always_up", "persistence", "random"]

PARAM_GRIDS = {
    "logistic_regression": {"C": [0.001, 0.01, 0.1, 1, 10]},
    "svm": {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]},
    "random_forest": {
        "max_depth": [3, 5, 8],
        "min_samples_leaf": [20, 50, 100],
        "max_features": ["sqrt", 0.5],
    },
    "xgboost": {
        "n_estimators": [100, 300],
        "learning_rate": [0.01, 0.05],
        "max_depth": [2, 3, 4],
        "reg_lambda": [1, 10],
    },
}

# --- Backtest -----------------------------------------------------------------
COST_BPS = 5
COST_GRID_BPS = [0, 1, 2, 5, 10, 20]
TRADING_DAYS = 252

# --- Statistics --------------------------------------------------------------
BOOTSTRAP_REPS = 5000
BOOTSTRAP_BLOCK = 10
PERMUTATION_REPEATS = 10
