from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_train.csv"
LATER_PATH = PROJECT_ROOT / "data" / "raw" / "later.csv"

FEATURES = [
    "students_on_campus",
    "menu_price_rs",
    "temp_c",
    "exam_days_left",
    "special_dishes",
    "queue_minutes_yesterday",
]


def calculate_psi(reference, current, bins=10):
    """Calculate PSI using equal-width bins based on reference data."""
    reference = reference.dropna()
    current = current.dropna()

    low = reference.min()
    high = reference.max()

    # Handle a constant reference feature.
    if low == high:
        low -= 0.5
        high += 0.5

    edges = np.linspace(low, high, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = pd.cut(reference, bins=edges).value_counts(sort=False)
    cur_counts = pd.cut(current, bins=edges).value_counts(sort=False)

    # Small smoothing prevents division/log errors for empty bins.
    ref_pct = (ref_counts + 0.0001) / (len(reference) + 0.0001 * bins)
    cur_pct = (cur_counts + 0.0001) / (len(current) + 0.0001 * bins)

    return ((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)).sum()


def main():
    train = pd.read_csv(TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)

    print("PSI: cleaned_train.csv vs later.csv")
    for feature in FEATURES:
        psi = calculate_psi(train[feature], later[feature])
        print(f"{feature}: {psi:.6f}")


if __name__ == "__main__":
    main()