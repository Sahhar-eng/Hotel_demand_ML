
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder,
                                   QuantileTransformer, StandardScaler)

from src.regression.load_data import MONTH_TO_NUM

TARGET = "ADR"


LEAKAGE_DECISIONS = {
    "ADR": ("target", "Prediction target."),
    "IsCanceled": (
        "drop_leakage",
        "Whether the booking was cancelled is only known when the booking "
        "ends. It is the classification target, and cancellations correlate "
        "with discounted/re-sold rates - using it is direct target leakage."),
    "ReservationStatus": (
        "drop_leakage",
        "Final reservation status (Check-Out / Canceled / No-Show) is the "
        "outcome of the booking. Direct leakage of the fate of the booking."),
    "ReservationStatusDate": (
        "drop_leakage",
        "Date the final status was set; it is after the booking and encodes "
        "when/if the guest cancelled. Indirect leakage of the outcome."),
    "AssignedRoomType": (
        "drop_leakage",
        "The room actually given is assigned at check-in. ADR is largely the "
        "price of the room sold, so this is post-booking information that "
        "would not exist at the prediction point."),
    "BookingChanges": (
        "drop_leakage",
        "Number of amendments to the booking; by construction these happen "
        "after the booking was created, so the value at booking time is 0."),
    "DaysInWaitingList": (
        "drop_leakage",
        "Days the booking sat on the waiting list before being confirmed - "
        "only known once the confirmation process finished."),
    "LeadTime": (
        "keep",
        "Days between booking creation and arrival. Known exactly at the "
        "prediction point; the main driver of early-bird discounts."),
    "ArrivalDateYear": (
        "keep",
        "The arrival date is chosen by the guest at booking. Captures the "
        "year-on-year rate level (2017 rates are clearly higher)."),
    "ArrivalDateMonth": (
        "keep",
        "Arrival month is known at booking and drives strong seasonality."),
    "ArrivalDateWeekNumber": (
        "keep",
        "Arrival week, known at booking; finer seasonality than month."),
    "ArrivalDateDayOfMonth": (
        "keep",
        "Arrival day of month, known at booking."),
    "StaysInWeekendNights": (
        "keep", "Requested length of stay, known at booking; weekend nights "
        "are priced higher."),
    "StaysInWeekNights": (
        "keep", "Requested length of stay, known at booking."),
    "Adults": ("keep", "Party size requested at booking; affects room and rate."),
    "Children": ("keep", "Party size requested at booking."),
    "Babies": ("keep", "Party size requested at booking."),
    "Meal": ("keep", "Meal package booked with the rate; known at booking."),
    "Country": ("keep", "Guest country of origin, supplied at booking; proxies "
                        "market and rate policy."),
    "MarketSegment": ("keep", "Segment the booking was made in; known at "
                              "booking and strongly rate-relevant."),
    "DistributionChannel": ("keep", "Channel the booking came through; known "
                                    "at booking (OTA vs direct pricing)."),
    "IsRepeatedGuest": ("keep", "Guest history flag, available at booking."),
    "PreviousCancellations": ("keep", "Guest history from the PMS at booking "
                                      "time (0 for new guests)."),
    "PreviousBookingsNotCanceled": ("keep", "Guest history at booking time; "
                                            "basis of the loyalty discount."),
    "ReservedRoomType": ("keep", "The room type requested at booking. This is "
                                 "the legitimate room-price signal; the "
                                 "ASSIGNED room type is the leaky one."),
    "DepositType": ("keep", "Deposit arrangement agreed at booking; "
                            "non-refundable deposits carry a different rate."),
    "Agent": ("keep", "Travel agency ID recorded on the booking. Categorical "
                      "ID; high cardinality, handled by infrequent-category "
                      "grouping. NONE = direct/no agency."),
    "Company": ("keep", "Company/entity on the booking (negotiated corporate "
                        "rates). Mostly NONE; NONE is informative itself."),
    "CustomerType": ("keep",
                     "Booking/customer classification written on the "
                     "reservation when it is created. Flagged as the one "
                     "borderline column: if a team argues it is derived at "
                     "check-out it should be dropped. An ablation without it "
                     "is reported in outputs/regression/ablation.csv."),
    "RequiredCarParkingSpaces": ("keep", "Parking spaces requested at booking."),
    "TotalOfSpecialRequests": ("keep", "Special requests recorded at booking."),
}

DROP_LEAKAGE = [c for c, (s, _) in LEAKAGE_DECISIONS.items() if s == "drop_leakage"]


NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "month_num", "month_sin", "month_cos",
    "arrival_dow_num", "dow_sin", "dow_cos",
    "StaysInWeekendNights", "StaysInWeekNights", "total_nights",
    "Adults", "Children", "Babies", "total_guests", "has_children",
    "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "prev_success_rate",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "is_agent_booking", "is_company_booking",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType",
    "CustomerType", "Agent", "Company",
]

HIGH_CARDINALITY = ["Country", "Agent", "Company"]
LOW_CARDINALITY = [c for c in CATEGORICAL_FEATURES if c not in HIGH_CARDINALITY]


class FrequencyEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns)
        self.columns_ = list(frame.columns)
        self.maps_ = {c: frame[c].value_counts(normalize=True) for c in self.columns_}
        return self

    def transform(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns_)
        return np.column_stack([frame[c].map(self.maps_[c]).fillna(0.0).to_numpy()
                                for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.columns_])


DERIVED_JUSTIFICATION = {
    "total_nights": "Weekend + weekday nights; the booked stay length, known at booking.",
    "total_guests": "Adults + children + babies requested at booking.",
    "has_children": "Children + babies > 0; family stays price differently.",
    "month_num / month_sin / month_cos": "Cyclical encoding of the arrival month "
        "so a linear model does not treat December and January as far apart.",
    "arrival_dow_num / dow_sin / dow_cos": "Weekday of the arrival date, "
        "reconstructed from year+month+day, all known at booking. Weekend "
        "arrivals are priced higher.",
    "prev_success_rate": "PreviousBookingsNotCanceled / (not cancelled + "
        "cancelled); guest reliability from history available at booking. "
        "0 when the guest has no history.",
    "is_agent_booking / is_company_booking": "Whether an agency / company is "
        "attached to the booking (Agent/Company != NONE).",
}

REJECTED_DERIVED = {
    "room_type_changed": "AssignedRoomType != ReservedRoomType. Tempting, but "
        "the assignment happens at check-in, so it leaks post-booking "
        "information.",
    "revenue = ADR * nights": "Directly contains the target.",
    "adr_per_guest / adr_per_night": "Algebraic functions of the target.",
    "booking_date = arrival - LeadTime": "Deterministic function of two "
        "features already present, so it adds no information; kept out to "
        "avoid a misleading 'extra' feature.",
}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["month_num"] = out["ArrivalDateMonth"].map(MONTH_TO_NUM).astype(float)
    out["month_sin"] = np.sin(2 * np.pi * out["month_num"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month_num"] / 12.0)

    arrival = pd.to_datetime(
        dict(year=out["ArrivalDateYear"], month=out["month_num"],
             day=out["ArrivalDateDayOfMonth"]), errors="coerce")
    out["arrival_dow_num"] = arrival.dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * out["arrival_dow_num"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["arrival_dow_num"] / 7.0)

    out["total_nights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
    out["total_guests"] = out["Adults"] + out["Children"] + out["Babies"]
    out["has_children"] = ((out["Children"] + out["Babies"]) > 0).astype(int)

    denom = out["PreviousBookingsNotCanceled"] + out["PreviousCancellations"]
    out["prev_success_rate"] = np.where(denom > 0,
                                        out["PreviousBookingsNotCanceled"] / denom,
                                        0.0)
    out["is_agent_booking"] = (out["Agent"] != "NONE").astype(int)
    out["is_company_booking"] = (out["Company"] != "NONE").astype(int)
    return out


def build_preprocessor(kind: str = "linear", seed: int = 42) -> ColumnTransformer:
    """Return a ColumnTransformer.

    kind="linear": quantile-normalise the numerics (they are heavily skewed and
        linear models are scale sensitive) and one-hot the categoricals,
        grouping rare levels into one bucket so 166 countries and 224 agencies
        do not explode the matrix.
    kind="knn": the same scaled numerics, one-hot only for the low-cardinality
        categoricals, frequency encoding for the ID columns (keeps the distance
        space compact enough for neighbour search).
    kind="tree": median-impute the numerics, ordinally encode the categoricals
        (trees split on order-free integer codes; no scaling needed).

    Every data-dependent step (medians, quantiles, category vocabularies) is
    fitted inside the pipeline on the training fold only.
    """
    if kind == "linear":
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", QuantileTransformer(n_quantiles=1000,
                                          output_distribution="normal",
                                          subsample=200_000,
                                          random_state=seed)),
        ])
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=30, sparse_output=True)),
        ])
    elif kind == "knn":
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", QuantileTransformer(n_quantiles=1000,
                                          output_distribution="normal",
                                          subsample=200_000,
                                          random_state=seed)),
        ])
        low_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=30, sparse_output=False)),
        ])
        high_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("freq", FrequencyEncoder()),
        ])
        return ColumnTransformer(
            transformers=[("num", num_pipe, NUMERIC_FEATURES),
                          ("low", low_pipe, LOW_CARDINALITY),
                          ("high", high_pipe, HIGH_CARDINALITY)],
            remainder="drop", verbose_feature_names_out=False)
    elif kind == "tree":
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                       unknown_value=-1)),
        ])
    else:
        raise ValueError(f"unknown preprocessor kind: {kind}")

    return ColumnTransformer(
        transformers=[("num", num_pipe, NUMERIC_FEATURES),
                      ("cat", cat_pipe, CATEGORICAL_FEATURES)],
        remainder="drop", verbose_feature_names_out=False)


def feature_audit_table() -> pd.DataFrame:
   
    rows = []
    for col, (status, why) in LEAKAGE_DECISIONS.items():
        rows.append({"feature": col, "kind": "source", "status": status,
                     "justification": why})
    for col, why in DERIVED_JUSTIFICATION.items():
        rows.append({"feature": col, "kind": "derived", "status": "keep",
                     "justification": why})
    for col, why in REJECTED_DERIVED.items():
        rows.append({"feature": col, "kind": "derived", "status": "rejected",
                     "justification": why})
    return pd.DataFrame(rows)


def build_feature_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
  
    frame = add_derived_features(df)
    keep = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing = [c for c in keep if c not in frame.columns]
    if missing:
        raise KeyError(f"feature frame is missing columns: {missing}")
    frame = frame[keep]
    return frame
