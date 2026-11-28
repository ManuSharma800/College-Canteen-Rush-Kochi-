from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/train.csv")


def inspect_basic_data(df):
    """Show dataset size, types, and missing values."""
    print("=== Basic Dataset Information ===")
    print("Dataset shape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nNumeric summary:")
    print(df.describe())


def inspect_duplicates(df):
    """Check exact duplicate rows and duplicate record IDs."""
    print("\n=== Duplicate Checks ===")
    print("Exact duplicate rows:", df.duplicated().sum())

    duplicate_ids = df[df["record_id"].duplicated(keep=False)]

    print("\nDuplicate record IDs:")
    if duplicate_ids.empty:
        print("None")
    else:
        print(duplicate_ids.sort_values("record_id").to_string(index=False))


def inspect_categorical_columns(df):
    """Show values and counts for categorical columns."""
    print("\n=== Categorical Columns ===")

    for col in df.select_dtypes(include="object").columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())

    for col in ["day_type", "block"]:
        print(f"\n{col} value counts:")
        print(df[col].value_counts(dropna=False))


def inspect_leaking_column(df):
    """Inspect the cashier count and its relationship with the target."""
    print("\n=== Cashier Count / Target Check ===")

    print("Correlation with target:")
    print(df[["plates_sold", "plates_counted_by_cashier"]].corr())

    print("\nSample rows:")
    print(
        df[
            ["record_id", "plates_sold", "plates_counted_by_cashier"]
        ].head(10)
    )


def inspect_target_suspects(df):
    """Find possible 10x errors and unusual target/cashier ratios."""
    print("\n=== Target Value Checks ===")

    possible_10x = df[
        (df["plates_sold"] >= df["plates_counted_by_cashier"] * 8)
        & (df["plates_sold"] <= df["plates_counted_by_cashier"] * 12)
    ]

    print("\nPossible 10x target typos:")
    print(
        possible_10x[
            ["record_id", "plates_counted_by_cashier", "plates_sold"]
        ].to_string(index=False)
    )
    print("Count:", len(possible_10x))

    ratio = (
        df["plates_sold"]
        / df["plates_counted_by_cashier"].replace(0, float("nan"))
    )

    suspicious = df[(ratio > 1.2) | (ratio < 0.8)].copy()
    suspicious["ratio"] = ratio.loc[suspicious.index]

    print("\nSuspicious target values:")
    print(
        suspicious[
            [
                "record_id",
                "plates_counted_by_cashier",
                "plates_sold",
                "ratio",
            ]
        ].to_string(index=False)
    )


def inspect_menu_prices(df):
    """Check menu-price distributions and possible unit inconsistencies."""
    print("\n=== Menu Price Checks ===")

    print("\nMenu price summary by block:")
    print(
        df.groupby("block")["menu_price_rs"].agg(
            ["count", "min", "median", "max"]
        )
    )

    print("\nMenu-price ranges by block:")
    for block, group in df.groupby("block"):
        print(f"\n{block}:")
        print(group["menu_price_rs"].value_counts().sort_index().to_string())

    print("\nOverall menu price summary:")
    print(df["menu_price_rs"].describe())

    print("\nPrices <= 120:", (df["menu_price_rs"] <= 120).sum())
    print("Prices >= 3000:", (df["menu_price_rs"] >= 3000).sum())


def inspect_sentinels(df):
    """Look for common sentinel values in numeric columns."""
    print("\n=== Sentinel Value Checks ===")

    numeric_cols = df.select_dtypes(include="number").columns
    common_sentinels = [-999, -99, 999, 9999, -1]

    for col in numeric_cols:
        counts = df[col].value_counts()
        sentinels = counts[counts.index.isin(common_sentinels)]

        if not sentinels.empty:
            print(f"\nPossible sentinel values in {col}:")
            print(sentinels)

    print("\nRow containing students_on_campus = 999:")
    print(
        df.loc[df["students_on_campus"] == 999].to_string(index=False)
    )

    print("\nStudents-on-campus summary:")
    print(df["students_on_campus"].describe())

    print("\nMost common students-on-campus values:")
    print(df["students_on_campus"].value_counts().head(15))


def inspect_temperature_sensor(df):
    """Check consecutive repeated temperature readings."""
    print("\n=== Temperature Sensor Check ===")

    df = df.sort_values("date").reset_index(drop=True)

    same_as_previous = df["temp_c"].eq(df["temp_c"].shift())
    run_id = (~same_as_previous).cumsum()

    runs = (
        df.groupby(run_id)
        .agg(
            value=("temp_c", "first"),
            count=("temp_c", "size"),
            start_date=("date", "first"),
            end_date=("date", "last"),
        )
        .sort_values("count", ascending=False)
    )

    print("\nLongest consecutive temperature runs:")
    print(runs.head(5).to_string(index=False))

    print("\nLongest consecutive temperature run:", runs["count"].max())

    print("\nMost frequent temperatures:")
    print(df["temp_c"].value_counts().head(15))


def inspect_data():
    """Load the training dataset and run all inspection checks."""
    df = pd.read_csv(DATA_PATH)
    typo_ids = [
        "R00106", "R00208", "R00277", "R00299", "R00643",
        "R00738", "R00833", "R00849", "R00869",
    ]

    check = df[df["record_id"].isin(typo_ids)][
        ["record_id", "plates_counted_by_cashier", "plates_sold"]
    ].copy()

    check["corrected_plates_sold"] = check["plates_sold"] / 10

    print(check.to_string(index=False))
    """inspect_basic_data(df)
    inspect_duplicates(df)
    inspect_categorical_columns(df)
    inspect_leaking_column(df)
    inspect_target_suspects(df)
    inspect_menu_prices(df)
    inspect_sentinels(df)
    inspect_temperature_sensor(df)
"""
if __name__ == "__main__":
    inspect_data()