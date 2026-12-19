import calendar
import json
import os
import sqlite3
import warnings
from contextlib import asynccontextmanager, closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.exceptions import InconsistentVersionWarning

from .model import ARTIFACT, ROOT
from .pipelines import (
    predict_classification_proba,
    predict_cluster_segment,
    prepare_adr_booking_frame,
)

DB = Path(os.getenv("BOOKING_DB", ROOT / "runtime/bookings.sqlite3"))
STATIC = Path(__file__).with_name("web")


class Booking(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request_id: UUID
    booked_on: date
    arrival: date
    departure: date
    adults: int = Field(ge=1, le=20)
    children: int = Field(ge=0, le=20)
    babies: int = Field(default=0, ge=0, le=20)
    country: str = Field(pattern=r"^[A-Z]{3}$")
    meal: str
    room: str
    channel: str
    market: str
    deposit: str
    customer: str
    agent: str = Field(pattern=r"^[0-9]{1,6}$")
    company: str = Field(default="NONE", pattern=r"^(NONE|[0-9]{1,6})$")
    repeated: bool
    previous_canceled: int = Field(ge=0, le=1000)
    previous_completed: int = Field(ge=0, le=1000)
    parking_spaces: int = Field(default=0, ge=0, le=10)
    special_requests: int = Field(default=0, ge=0, le=10)

    @model_validator(mode="after")
    def validate_dates(self):
        if self.booked_on > self.arrival:
            raise ValueError("Arrival must be on or after the booking date.")
        if not 1 <= (self.departure - self.arrival).days <= 365:
            raise ValueError("The stay must be between 1 and 365 nights.")
        return self


@asynccontextmanager
async def lifespan(app):
    if not ARTIFACT.exists():
        raise RuntimeError("Prepare the models first with python -m booking_app.train")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        app.state.models = joblib.load(ARTIFACT)
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT UNIQUE, payload TEXT NOT NULL)""")
    yield


app = FastAPI(title="abdo_pasha_hotel booking desk", lifespan=lifespan)


@app.get("/api/analysis")
def analysis():
    return app.state.models["report"]


@app.get("/api/options")
def options():
    return app.state.models["choices"]


@app.get("/api/bookings")
def history(limit: int = Query(default=60, ge=1, le=60)):
    with closing(sqlite3.connect(DB)) as conn:
        rows = conn.execute("SELECT id,payload FROM bookings ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(id=i, **json.loads(payload)) for i, payload in rows]


@app.post("/api/bookings", status_code=201)
def book(b: Booking):
    models = app.state.models
    categories = dict(
        Meal=b.meal, MarketSegment=b.market, DistributionChannel=b.channel,
        ReservedRoomType=b.room, DepositType=b.deposit, CustomerType=b.customer,
    )
    for key, value in categories.items():
        if value not in models["choices"][key]:
            raise HTTPException(422, f"Choose a supported value for {key}.")

    nights = (b.departure - b.arrival).days
    weekend = sum((b.arrival + timedelta(days=i)).weekday() in (6, 0) for i in range(nights))
    raw_row = dict(
        **categories,
        Agent=b.agent,
        Company=b.company,
        Country=b.country,
        LeadTime=(b.arrival - b.booked_on).days,
        StaysInWeekendNights=weekend,
        StaysInWeekNights=nights - weekend,
        Adults=b.adults,
        Children=b.children,
        Babies=b.babies,
        ArrivalDateYear=b.arrival.year,
        ArrivalDateMonth=calendar.month_name[b.arrival.month],
        ArrivalDateWeekNumber=int(b.arrival.isocalendar().week),
        ArrivalDateDayOfMonth=int(b.arrival.day),
        IsRepeatedGuest=int(b.repeated),
        PreviousCancellations=b.previous_canceled,
        PreviousBookingsNotCanceled=b.previous_completed,
        RequiredCarParkingSpaces=b.parking_spaces,
        TotalOfSpecialRequests=b.special_requests,
    )

    # 1. Classification inference (supports both sklearn Pipeline and notebook-exported bundles)
    cls_bundle = models["classification"]
    cls_threshold = float(cls_bundle["metadata"].get("threshold", 0.5))
    cls_df = pd.DataFrame([raw_row])
    cancel_prob = float(predict_classification_proba(cls_bundle, cls_df)[0])
    canceled = bool(cancel_prob >= cls_threshold)

    # 2. Regression inference (ADR_Regression saved pipeline & weights)
    reg_bundle = models["regression"]
    reg_df = prepare_adr_booking_frame(raw_row, reg_bundle["metadata"]["features"])
    adr_estimate = round(float(reg_bundle["pipeline"].predict(reg_df)[0]), 2)

    # 3. Clustering inference (K-Means k=2 pipeline from clustering_model.ipynb)
    cluster_id, cluster_label = predict_cluster_segment(models["clustering"], raw_row)

    result = dict(
        canceled=canceled,
        cancellation_probability=cancel_prob,
        adr=adr_estimate,
        cluster=cluster_id,
        cluster_label=cluster_label,
    )
    record = dict(
        booking=b.model_dump(mode="json", exclude={"request_id"}),
        predictions=result,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with closing(sqlite3.connect(DB, timeout=15)) as conn, conn:
        conn.execute(
            "INSERT INTO bookings(request_id,payload) VALUES (?,?) ON CONFLICT(request_id) DO NOTHING",
            (str(b.request_id), json.dumps(record)),
        )
        i, saved = conn.execute(
            "SELECT id,payload FROM bookings WHERE request_id=?", (str(b.request_id),)
        ).fetchone()
        saved = json.loads(saved)
        if saved["booking"] != record["booking"]:
            raise HTTPException(409, "This request ID belongs to a different booking.")
        conn.execute(
            "DELETE FROM bookings WHERE id < (SELECT id FROM bookings ORDER BY id DESC LIMIT 1 OFFSET 59)"
        )
    return dict(id=i, **saved)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="web")
