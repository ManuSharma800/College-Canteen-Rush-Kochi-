import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .common import MODEL_PATH, build_pipeline, load_xy, split

mlflow.set_tracking_uri("sqlite:///mlflow.db")

EXPERIMENT = "canteen_demand"
REGISTERED_NAME = "canteen_demand_model"
SHA = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest()


def main():
    X, y = load_xy()
    X_tr, X_te, y_tr, y_te = split(X, y)

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    mlflow.set_experiment(EXPERIMENT)
    best = {"mae": float("inf")}

    for name, est in models.items():
        pipe = build_pipeline(est)
        with mlflow.start_run(run_name=f"v1_{name}") as run:
            pipe.fit(X_tr, y_tr)
            mae = mean_absolute_error(y_te, pipe.predict(X_te))
            mlflow.log_param("model", name)
            mlflow.log_param("data_sha256", SHA)
            mlflow.log_metric("mae", mae)
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
            run_id = run.info.run_id
        print(f"{name:20s} MAE = {mae:.2f} plates")
        if mae < best["mae"]:
            best = {"mae": mae, "name": name, "pipe": pipe, "run_id": run_id}

    Path(MODEL_PATH).parent.mkdir(exist_ok=True)
    joblib.dump(best["pipe"], MODEL_PATH)

    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", REGISTERED_NAME)
    MlflowClient().set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)

    print(f"\nBest: {best['name']} (MAE {best['mae']:.2f}) saved to {MODEL_PATH}")
    print(f"experiment_name       : {EXPERIMENT}")
    print(f"best_run_id           : {best['run_id']}")
    print(f"registered_model_name : {REGISTERED_NAME}")
    print(f"champion_version      : {mv.version}")


if __name__ == "__main__":
    main()