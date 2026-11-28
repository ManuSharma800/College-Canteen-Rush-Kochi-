from pathlib import Path

import joblib
import mlflow
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .common import MODEL_PATH, build_pipeline, load_xy, split


def main():
    X, y = load_xy()
    X_tr, X_te, y_tr, y_te = split(X, y)

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    mlflow.set_experiment("canteen_demand")
    best_name, best_mae, best_pipe = None, float("inf"), None

    for name, est in models.items():
        pipe = build_pipeline(est)
        with mlflow.start_run(run_name=f"v1_{name}"):
            pipe.fit(X_tr, y_tr)
            mae = mean_absolute_error(y_te, pipe.predict(X_te))
            mlflow.log_param("model", name)
            mlflow.log_metric("mae", mae)
        print(f"{name:20s} MAE = {mae:.2f} plates")
        if mae < best_mae:
            best_name, best_mae, best_pipe = name, mae, pipe

    Path(MODEL_PATH).parent.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\nBest: {best_name} (MAE {best_mae:.2f}) saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()