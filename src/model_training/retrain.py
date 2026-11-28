import argparse
import shutil

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .common import DATA_PATH, FEATURES, MODEL_PATH, TARGET, build_pipeline, split


def main(new_data):
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = split(X, y)  # same holdout for a fair comparison

    if new_data:
        extra = pd.read_csv(new_data)
        X_tr = pd.concat([X_tr, extra[FEATURES]], ignore_index=True)
        y_tr = pd.concat([y_tr, extra[TARGET]], ignore_index=True)
        print(f"Added {len(extra)} new rows to the training data")

    v1 = joblib.load(MODEL_PATH)
    v1_mae = mean_absolute_error(y_te, v1.predict(X_te))

    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    mlflow.set_experiment("canteen_demand")
    best_name, best_mae, best_pipe = None, float("inf"), None
    for name, est in candidates.items():
        pipe = build_pipeline(est).fit(X_tr, y_tr)
        mae = mean_absolute_error(y_te, pipe.predict(X_te))
        with mlflow.start_run(run_name=f"v2_{name}"):
            mlflow.log_param("model", name)
            mlflow.log_metric("mae", mae)
        if mae < best_mae:
            best_name, best_mae, best_pipe = name, mae, pipe

    print(f"v1 MAE: {v1_mae:.2f} | v2 MAE: {best_mae:.2f} ({best_name})")

    if best_mae < v1_mae:
        shutil.copy(MODEL_PATH, "models/model_v1_backup.joblib")
        joblib.dump(best_pipe, MODEL_PATH)
        print("v2 is better -> promoted to models/model.joblib (v1 backed up)")
    else:
        print("v1 is still better -> keeping v1")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--new-data", default=None, help="optional CSV with the same columns")
    main(p.parse_args().new_data)