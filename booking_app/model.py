"""Shared paths, feature schemas, and value mappings for the booking app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/data"
ARTIFACT = ROOT / "runtime/models.joblib"

# Per-task artifact & output locations used across the project
REGRESSION_ARTIFACT_DIR = ROOT / "ADR_Regression/artifacts/regression"
REGRESSION_OUTPUT_DIR = ROOT / "ADR_Regression/outputs/regression"
CLASSIFICATION_ARTIFACT = ROOT / "artifacts/classification/best_classifier.joblib"
CLASSIFICATION_OUTPUT_DIR = ROOT / "outputs/classification"
CLUSTERING_ARTIFACT = ROOT / "artifacts/clustering/booking_segments.joblib"
CLUSTERING_OUTPUT_DIR = ROOT / "outputs/clustering"

# Classification inputs (chronological splits + request features matching classification_models_and_tuning.ipynb)
CATEGORIES = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType", "ArrivalDateMonth",
]
NUMBERS = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalDateYear",
]
REQUEST_NUMBERS = ["RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
CLASSIFICATION_FEATURES = NUMBERS + CATEGORIES + REQUEST_NUMBERS

# Clustering inputs (matching src/Notebooks/clustering_model.ipynb & outputs/clustering/selected_model.json)
CLUSTERING_RAW_NUMERIC = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies",
]
CLUSTERING_CATEGORICAL = ["Meal", "MarketSegment", "CustomerType"]
CLUSTERING_RAW_COLUMNS = CLUSTERING_RAW_NUMERIC + CLUSTERING_CATEGORICAL
SEGMENT = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies"]

# Meal name mapping between H2_cleaned.csv (UI/classification/clustering) and raw H2.csv (ADR_Regression)
MEAL_TO_RAW_CODE = {
    "Breakfast": "BB",
    "Half Board": "HB",
    "Full Board": "FB",
    "self Catering": "SC",
    "Self Catering": "SC",
    "undefined": "Undefined",
    "Undefined": "Undefined",
    "BB": "BB",
    "HB": "HB",
    "FB": "FB",
    "SC": "SC",
}

MONTH_TO_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11,
    "December": 12,
}
