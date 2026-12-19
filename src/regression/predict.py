"""Predict ADR by loading the saved model artifact (never retrains)."""
import json

import joblib
import numpy as np
import pandas as pd

import data as cfg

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


def predict(bookings):
    model = joblib.load(cfg.ARTIFACTS_DIR / "best_model.joblib")
    meta = json.loads((cfg.ARTIFACTS_DIR / "metadata.json").read_text())
    df = pd.DataFrame([bookings]) if isinstance(bookings, dict) else bookings.copy()
    # Apply the same basic cleanup used during training (whitespace, NULL, NaN)
    for col in cfg.CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    for col in ("Agent", "Company"):
        df[col] = df[col].replace({"NULL": "NONE", "nan": "NONE"})
    df["Country"] = df["Country"].replace({"nan": "UNK", "": "UNK"})
    df["Children"] = df["Children"].fillna(0)
    X = cfg.add_features(df)[meta["features"]]
    return model.predict(X), meta


def run_cli(input_csv=None, demo_rows=5, data_path=cfg.DATA_PATH):
    if input_csv:
        rows = pd.read_csv(input_csv)
        preds, meta = predict(rows)
        rows["predicted_ADR"] = np.round(preds, 2)
        print(f"Model: {meta['selected_model']} | Test metrics: {meta['test_metrics_selected_model']}")
        print(rows[["predicted_ADR"]].head(20).to_string(index=False))
        return

    preds, meta = predict(EXAMPLE_BOOKING)
    print(f"Model: {meta['selected_model']} | Test metrics: {meta['test_metrics_selected_model']}")
    print(f"Example booking predicted ADR = {preds[0]:.2f}")

    if demo_rows > 0:
        sample = pd.read_csv(data_path).sample(demo_rows, random_state=0)
        preds, _ = predict(sample)
        out = pd.DataFrame({
            "actual_ADR": sample["ADR"].round(2).values,
            "predicted_ADR": np.round(preds, 2),
            "abs_error": np.round(np.abs(sample["ADR"].values - preds), 2),
        })
        print(f"\n{demo_rows} random bookings:")
        print(out.to_string(index=False))


if __name__ == "__main__":
    run_cli()
