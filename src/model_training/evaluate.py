import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error

from .common import MODEL_PATH, load_xy, split


def main():
    X, y = load_xy()
    _, X_te, y_tr, y_te = split(X, y)

    model = joblib.load(MODEL_PATH)
    mae = mean_absolute_error(y_te, model.predict(X_te))
    baseline = mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))

    print(f"Saved model MAE : {mae:.2f} plates")
    print(f"Baseline MAE    : {baseline:.2f} plates (always predict the average)")
    print(f"Improvement     : {(1 - mae / baseline) * 100:.1f}%")


if __name__ == "__main__":
    main()