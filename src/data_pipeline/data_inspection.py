
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/train.csv")


def inspect_data():
    
    df = pd.read_csv(DATA_PATH)
    print("Correlation with target:")
    print(df[["plates_sold", "plates_counted_by_cashier"]].corr())

    print("\nSample rows:")
    print(df[["record_id", "plates_sold", "plates_counted_by_cashier"]].head(10))
    """for col in df.select_dtypes(include="object").columns:
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())

    df = df.sort_values("date").reset_index(drop=True)
    same = df["temp_c"].eq(df["temp_c"].shift())
    run_id = (~same).cumsum()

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

    print(runs.head(5).to_string(index=False))
    # Check for common sentinel values in numeric columns
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        counts = df[col].value_counts()
        sentinels = counts[counts.index.isin([-999, -99, 999, 9999, -1])]
        if not sentinels.empty:
            print(f"\nPossible sentinel values in {col}:")
            print(sentinels)
    # Confirming that the sentinel values are present or not.
    print("\nRow containing students_on_campus = 999:")
    print(df.loc[df["students_on_campus"] == 999].to_string(index=False))

    print("\nStudents-on-campus summary:")
    print(df["students_on_campus"].describe())
    print("\nMost common values:")
    print(df["students_on_campus"].value_counts().head(15))
    # Check for possible 10x target typos
    suspects = df[
        (df["plates_sold"] >= df["plates_counted_by_cashier"] * 8) &
        (df["plates_sold"] <= df["plates_counted_by_cashier"] * 12)
    ]

    print("\nPossible 10x target typos:")
    print(suspects[[
        "record_id",
        "plates_counted_by_cashier",
        "plates_sold"
    ]].to_string(index=False))
    print("Count:", len(suspects))
    # Unit-mix check: compare menu prices by block
    print("\nMenu price summary by block:")
    print(df.groupby("block")["menu_price_rs"].agg(
        ["count", "min", "median", "max"]
    ))

    print("\nMenu-price ranges by block:")
    for block, group in df.groupby("block"):
        print(f"\n{block}:")
        print(group["menu_price_rs"].value_counts().sort_index().to_string())
    # 1. Basic dataset information
    print("Dataset shape:", df.shape)
    print("\nData types:")
    print(df.dtypes)

    # 2. Missing values
    print("\nMissing values:")
    print(df.isna().sum())

    # 3. Duplicate records
    print("\nExact duplicate rows:", df.duplicated().sum())

    # 4. Duplicate record IDs
    duplicate_ids = df[df["record_id"].duplicated(keep=False)]
    print("\nDuplicate record IDs:")
    print(duplicate_ids.sort_values("record_id").to_string(index=False))

    # 5. Menu price inconsistency
    print("\nMenu price summary:")
    print(df["menu_price_rs"].describe())

    print("\nPrices <= 120:",
          (df["menu_price_rs"] <= 120).sum())
    print("Prices >= 3000:",
          (df["menu_price_rs"] >= 3000).sum())

    # 6. Suspicious target values
    print("\nSuspicious target values:")
    ratio = (
        df["plates_sold"] /
        df["plates_counted_by_cashier"].replace(0, float("nan"))
    )

    suspicious = df[(ratio > 1.2) | (ratio < 0.8)].copy()
    suspicious["ratio"] = ratio[suspicious.index]

    print(suspicious[
        ["record_id", "plates_counted_by_cashier",
         "plates_sold", "ratio"]
    ].to_string(index=False))

    # 7. Cashier count correlation with target
    print("\nCashier count correlation with plates_sold:")
    print(df[
        ["plates_counted_by_cashier", "plates_sold"]
    ].corr())

    # 8. Numeric column summaries
    print("\nNumeric summary:")
    print(df.describe())

    # 9. Categorical value counts
    for col in ["day_type", "block"]:
        print(f"\n{col} value counts:")
        print(df[col].value_counts(dropna=False))

    # 10. Temperature sensor check
    same_as_previous = df["temp_c"].eq(df["temp_c"].shift())
    groups = (~same_as_previous).cumsum()
    longest_run = df.groupby(groups)["temp_c"].size().max()

    print("\nLongest consecutive temperature run:", longest_run)
    print("\nMost frequent temperatures:")
    print(df["temp_c"].value_counts().head(15))
"""
if __name__ == "__main__":
    inspect_data()
