"""Tests for the prediction service. They do not need the CSV files:
a tiny model is trained on made-up rows inside the test."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.main import FEATURES, app, get_model

VALID = {
    "students_on_campus": 3500,
    "menu_price_rs": 60,
    "temp_c": 31.5,
    "exam_days_left": 12,
    "special_dishes": 2,
    "queue_minutes_yesterday": 25.0,
    "day_type": "weekday",
    "block": "A-Block",
}


def make_tiny_model():
    rows = []
    for i, (day, block) in enumerate(
        [(d, b) for d in ["weekday", "saturday", "holiday"] for b in ["A-Block", "B-Block", "Hostel"]]
    ):
        rows.append({**VALID, "students_on_campus": 1000 + 400 * i, "day_type": day, "block": block})
    X = pd.DataFrame(rows, columns=FEATURES)
    y = X["students_on_campus"] / 10
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["day_type", "block"])],
        remainder="passthrough",
    )
    return Pipeline([("pre", pre), ("reg", LinearRegression())]).fit(X, y)


@pytest.fixture
def client():
    model = make_tiny_model()
    app.dependency_overrides[get_model] = lambda: model
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid_request(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["prediction"], float)
    assert body["prediction"] >= 0


def test_queue_above_70_is_rejected(client):
    r = client.post("/predict", json={**VALID, "queue_minutes_yesterday": 70.1})
    assert r.status_code == 422


def test_price_below_15_is_rejected(client):
    r = client.post("/predict", json={**VALID, "menu_price_rs": 14.9})
    assert r.status_code == 422


def test_boundary_values_are_accepted(client):
    r = client.post("/predict", json={**VALID, "queue_minutes_yesterday": 70, "menu_price_rs": 15})
    assert r.status_code == 200


def test_missing_field_is_rejected(client):
    body = dict(VALID)
    del body["block"]
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_block_is_rejected(client):
    r = client.post("/predict", json={**VALID, "block": "C-Block"})
    assert r.status_code == 422
