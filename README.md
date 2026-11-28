# College-Canteen-Rush-Kochi-

## Prediction Service (Service Lead: Yashika Garg, S24CSEU0235)

A FastAPI service that predicts `plates_sold` (plates sold between 12 and 3 pm) for one canteen lunch, using the champion model saved at `models/model.joblib`.

### Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok", "model_file_present": true}` |
| `POST` | `/predict` | Takes one lunch's features and returns `{"prediction": <plates>}` |

### Request body for `/predict`

| Field | Type | Rule |
|---|---|---|
| `students_on_campus` | int | 0 or more |
| `menu_price_rs` | float | **15 or more** (client rule: below 15 is a typing mistake) |
| `temp_c` | float | none |
| `exam_days_left` | int | 0 or more |
| `special_dishes` | int | 0 or more |
| `queue_minutes_yesterday` | float | 0 to **70** (client rule: above 70 is impossible) |
| `day_type` | text | `weekday`, `saturday` or `holiday` |
| `block` | text | `A-Block`, `B-Block` or `Hostel` |

The rules are set in the pydantic schema with `Field(ge=..., le=...)`, so a bad request gets **422** and never reaches the model.

Example:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"students_on_campus": 3219, "menu_price_rs": 77, "temp_c": 39.1, "exam_days_left": 53,
       "special_dishes": 1, "queue_minutes_yesterday": 53.7, "day_type": "saturday", "block": "Hostel"}'
```

### Logging

Each prediction writes one JSON line to stdout, for example:

```json
{"time": "...", "level": "INFO", "logger": "mp188-api", "message": "prediction", "event": "prediction", "block": "Hostel", "day_type": "saturday", "prediction": 321.9, "latency_ms": 3.85}
```

### Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive API docs: http://localhost:8000/docs

### Run with Docker

```bash
docker build -t mp188-api:1.0 .
docker run -p 8000:8000 mp188-api:1.0
```

The image is based on `python:3.12-slim`. It installs `requirements.txt` before copying the code (so the dependency layer is cached), exposes port 8000 and starts uvicorn. `.dockerignore` keeps data, MLflow files, tests and git history out of the image.

### Tests

```bash
pytest
```

`tests/test_api.py` has 7 tests using FastAPI's `TestClient`: health check, a valid prediction, queue above 70 rejected, price below 15 rejected, the boundary values (15 and 70) accepted, a missing field rejected, and an unknown block rejected. The tests train a tiny model inside the test, so they do not need the CSV files.

### Files

| File | Purpose |
|---|---|
| `app/main.py` | FastAPI app, request schema, model loading, JSON logging |
| `tests/test_api.py` | API tests |
| `pytest.ini` | pytest settings |
| `requirements.txt` | pinned libraries |
| `Dockerfile`, `.dockerignore` | container image `mp188-api:1.0` |
