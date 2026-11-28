"""MP188 prediction service: predicts plates_sold for one canteen lunch.

Run locally:   uvicorn app.main:app --host 0.0.0.0 --port 8000
Endpoints:     GET /health    POST /predict
"""
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))

# The columns the model was trained on, in the same order.
FEATURES = [
    "students_on_campus",
    "menu_price_rs",
    "temp_c",
    "exam_days_left",
    "special_dishes",
    "queue_minutes_yesterday",
    "day_type",
    "block",
]


# ---------- JSON logging (one JSON line per event, to stdout) ----------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Extra fields passed with logger.info(..., extra={"data": {...}})
        if hasattr(record, "data"):
            entry.update(record.data)
        return json.dumps(entry)


logger = logging.getLogger("mp188-api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.propagate = False


# ---------- Request schema: the client's rules live here ----------
class LunchRequest(BaseModel):
    students_on_campus: int = Field(..., ge=0, description="students who entered campus")
    # Client rule 2: a price below 15 rupees is always a typing mistake.
    menu_price_rs: float = Field(..., ge=15, description="price of the main thali, rupees")
    temp_c: float = Field(..., description="temperature at noon, deg C")
    exam_days_left: int = Field(..., ge=0, description="days left to the next exam")
    special_dishes: int = Field(..., ge=0, description="special dishes on the menu")
    # Client rule 1: a queue above 70 minutes is impossible.
    queue_minutes_yesterday: float = Field(..., ge=0, le=70, description="avg queue yesterday, minutes")
    day_type: Literal["weekday", "saturday", "holiday"]
    block: Literal["A-Block", "B-Block", "Hostel"]


class PredictionResponse(BaseModel):
    prediction: float


# ---------- Model loading ----------
_model = None


def get_model():
    """Load the model file once, on the first request, and reuse it."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail=f"model file not found: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


app = FastAPI(title="MP188 Canteen Lunch Rush API", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model_file_present": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: LunchRequest, model=Depends(get_model)):
    start = time.perf_counter()
    row = pd.DataFrame([request.model_dump()], columns=FEATURES)
    value = float(model.predict(row)[0])
    value = round(max(value, 0.0), 1)  # plates sold can never be negative

    logger.info(
        "prediction",
        extra={
            "data": {
                "event": "prediction",
                "block": request.block,
                "day_type": request.day_type,
                "prediction": value,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        },
    )
    return PredictionResponse(prediction=value)
