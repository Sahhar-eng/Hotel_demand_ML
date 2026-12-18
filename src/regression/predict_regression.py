from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.regression.build_features import add_derived_features


REQUIRED_INPUTS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Babies", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "DepositType",
    "Agent", "Company", "CustomerType", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

EXAMPLE_BOOKING = {
    "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
    "ArrivalDateWeekNumber": 31, "ArrivalDateDayOfMonth": 5,
    "StaysInWeekendNights": 2, "StaysInWeekNights": 3, "Adults": 2,
    "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
    "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
    "DepositType": "No Deposit", "Agent": "240", "Company": "NONE",
    "CustomerType": "Transient", "RequiredCarParkingSpaces": 0,
    "TotalOfSpecialRequests": 1,
}


class ADRRegressor:

    def __init__(self, artifacts_dir: str | Path = "artifacts/regression",
                 model_file: str = "best_model.joblib"):
        art = Path(artifacts_dir)
        self.pipeline = joblib.load(art / model_file)
        self.metadata = json.loads((art / "metadata.json").read_text(encoding="utf-8"))
        winsor_path = art / "target_winsorizer.joblib"
        self.winsorizer = joblib.load(winsor_path) if winsor_path.exists() else None

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata["features"])

    def predict(self, bookings: pd.DataFrame | dict | list[dict]) -> np.ndarray:
        if isinstance(bookings, dict):
            bookings = pd.DataFrame([bookings])
        elif isinstance(bookings, list):
            bookings = pd.DataFrame(bookings)
        missing = [c for c in REQUIRED_INPUTS if c not in bookings.columns]
        if missing:
            raise ValueError(f"missing required booking fields: {missing}")
        frame = add_derived_features(bookings)
        X = frame[self.feature_names]
        return self.pipeline.predict(X)

    def predict_one(self, booking: dict) -> float:
        return float(self.predict(booking)[0])


def cli_predict(artifacts_dir: str, input_csv: str | None, demo_rows: int,
                data_path: str | None) -> None:
    model = ADRRegressor(artifacts_dir)
    print(f"model: {model.metadata['selected_model']} (tuned)")
    print(f"test metrics: {model.metadata['test_metrics_selected_model']}")

    if input_csv:
        rows = pd.read_csv(input_csv)
        preds = model.predict(rows)
        out = rows.copy()
        out["predicted_ADR"] = np.round(preds, 2)
        print(out[["predicted_ADR"] + [c for c in ("LeadTime", "MarketSegment",
                                                   "ReservedRoomType")
                                       if c in out.columns]].to_string(index=False))
        return

    print("\nexample booking:", json.dumps(EXAMPLE_BOOKING))
    print(f"predicted ADR = {model.predict_one(EXAMPLE_BOOKING):.2f}")

    if demo_rows and data_path:
        sample = pd.read_csv(data_path).sample(demo_rows, random_state=0)
        preds = model.predict(sample)
        demo = pd.DataFrame({
            "actual_ADR": sample["ADR"].round(2).values,
            "predicted_ADR": np.round(preds, 2),
            "abs_error": np.round(np.abs(sample["ADR"].values - preds), 2),
        })
        print(f"\n{demo_rows} random bookings from {data_path}:")
        print(demo.to_string(index=False))
