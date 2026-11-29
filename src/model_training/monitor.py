import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .common import FEATURES, MODEL_PATH, TARGET, build_pipeline, load_xy

mlflow.set_tracking_uri("sqlite:///mlflow.db")

EXPERIMENT = "canteen_demand"
REGISTERED_NAME = "canteen_demand_model"
LATER = "data/raw/later.csv"
HOLDOUT = "data/raw/holdout_features.csv"
OUT = "predictions/holdout_predictions.csv"
SHA = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest()


def mae(model, df):
    return mean_absolute_error(df[TARGET], model.predict(df[FEATURES]))


def main():
    X, y = load_xy()  # cleaned train
    v1 = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}/1")

    later = pd.read_csv(LATER).sort_values("date").reset_index(drop=True)

    # 1) v1 MAE per block on all of later.csv
    by_block = {b: mean_absolute_error(g[TARGET], v1.predict(g[FEATURES]))
                for b, g in later.groupby("block")}
    print("MAE by block (v1 on later.csv):")
    for b, v in by_block.items():
        print(f"  {b}: {v:.4f}")
    print("worst_served_group:", max(by_block, key=by_block.get))

    # 2) v2 = cleaned train + first 70% of later, check on last 30%
    cut = int(len(later) * 0.7)
    new_part, check = later.iloc[:cut], later.iloc[cut:]
    v2 = build_pipeline(LinearRegression()).fit(
        pd.concat([X, new_part[FEATURES]], ignore_index=True),
        pd.concat([y, new_part[TARGET]], ignore_index=True),
    )
    mae_v1, mae_v2 = mae(v1, check), mae(v2, check)
    promote = mae_v2 <= 0.85 * mae_v1  # at least 15% lower
    print(f"\nmae_v1_on_check: {mae_v1:.4f}")
    print(f"mae_v2_on_check: {mae_v2:.4f}")
    print(f"improvement    : {(1 - mae_v2 / mae_v1) * 100:.1f}%")
    print("decision:", "promote" if promote else "keep")

    # 3) log v2 and register as version 2
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="v2_linear_regression") as run:
        mlflow.log_param("model", "linear_regression")
        mlflow.log_param("data_sha256", SHA)
        mlflow.log_metric("mae_later", mae_v2)
        mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
        run_id = run.info.run_id
    mv = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_NAME)

    champion = v1
    if promote:
        MlflowClient().set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)
        joblib.dump(v2, MODEL_PATH)  # the API loads this file
        champion = v2
    print(f"v2 registered as version {mv.version}; champion = {'v2' if promote else 'v1'}")

    # 4) holdout predictions with the champion
    hold = pd.read_csv(HOLDOUT)
    pred = champion.predict(hold[FEATURES]).clip(min=0)
    Path(OUT).parent.mkdir(exist_ok=True)
    pd.DataFrame({"record_id": hold["record_id"], "prediction": pred.round(1)}).to_csv(OUT, index=False)
    print(f"saved {len(hold)} rows to {OUT}")


if __name__ == "__main__":
    main()