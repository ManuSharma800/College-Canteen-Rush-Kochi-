from pathlib import Path

import pandas as pd


# Project root: College-Canteen-Rush-Kochi/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_train.csv"

TYPO_IDS = [
    "R00106",
    "R00208",
    "R00277",
    "R00299",
    "R00643",
    "R00738",
    "R00833",
    "R00849",
    "R00869",
]


def clean_data():
    """Clean the training data and save a separate processed CSV."""
    df = pd.read_csv(INPUT_PATH)
    original_rows = len(df)

    # 1. Remove exact duplicate rows, keeping the first occurrence.
    df = df.drop_duplicates().copy()

    # 2. Correct B-Block menu prices recorded 100 times too high.
    b_block = df["block"] == "B-Block"
    df.loc[b_block, "menu_price_rs"] = (
        df.loc[b_block, "menu_price_rs"] / 100
    )

    # 3. Correct the confirmed 10x target typing errors.
    typo_mask = df["record_id"].isin(TYPO_IDS)
    df.loc[typo_mask, "plates_sold"] = (
        df.loc[typo_mask, "plates_sold"] / 10
    )

    # Create the output directory if it doesn't exist.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned data; do not overwrite the raw CSV.
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Rows after duplicate removal: {len(df)}")
    print(f"Duplicate rows removed: {original_rows - len(df)}")
    print(f"B-Block prices corrected: {b_block.sum()}")
    print(f"Target values corrected: {typo_mask.sum()}")
    print(f"Cleaned data saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    clean_data()