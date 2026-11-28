from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/train.csv")

def inspect_data():
    df = pd.read_csv(DATA_PATH)

    """print("Shape:", df.shape)
    print("\nColumns and data types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nNumeric summary:")
    print(df.describe())

    print("\nHighest plates_sold values:")
    print(df.nlargest(15, "plates_sold")[
        ["date", "menu_price_rs", "plates_counted_by_cashier", "plates_sold"]
    ].to_string(index=False))

    print("\nHighest menu prices:")
    print(df.nlargest(15, "menu_price_rs")[
        ["date", "menu_price_rs", "plates_sold"]
    ].to_string(index=False))

    print("\nCategorical value counts:")
    for col in df.select_dtypes(include="object").columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())

    print("\nDate range:")
    print(df["date"].min(), "to", df["date"].max())
    print("\nRows where plates_sold is much higher than cashier count:")
    suspicious = df[
        df["plates_sold"] > df["plates_counted_by_cashier"] * 2
    ]
    print(suspicious[
        ["record_id", "date", "plates_counted_by_cashier", "plates_sold"]
    ].to_string(index=False))

    print("\nRows with unusually high menu prices:")
    print(df[df["menu_price_rs"] >= 1000][
        ["record_id", "date", "menu_price_rs", "plates_sold"]
    ].to_string(index=False))

    print("\nMenu price distribution:")
    print(df["menu_price_rs"].value_counts().sort_index().to_string())

    print("\nPrices above 1000: count =", (df["menu_price_rs"] > 1000).sum())
    print("Prices at or below 200: count =", (df["menu_price_rs"] <= 200).sum())

    print("\nTarget-to-cashier ratios for suspicious rows:")
    suspicious = df[
        df["plates_sold"] > df["plates_counted_by_cashier"] * 2
    ].copy()
    suspicious["ratio"] = (
        suspicious["plates_sold"] / suspicious["plates_counted_by_cashier"]
    )
    print(suspicious[
        ["record_id", "plates_counted_by_cashier", "plates_sold", "ratio"]
    ].to_string(index=False))
    print("\nMissing values by column:")
    print(df.isna().sum())

    print("\nUnique values per column:")
    print(df.nunique(dropna=False).to_string())

    print("\nColumns with only one unique value:")
    print(df.columns[df.nunique(dropna=False) == 1].tolist())
    
    numeric_cols = df.select_dtypes(include="number").columns
    """
    """for col in numeric_cols:
        print(f"\n{col} — smallest values:")
        print(df[col].value_counts().sort_index().head(10).to_string())

        print(f"\n{col} — largest values:")
        print(df[col].value_counts().sort_index().tail(10).to_string())

    for col in ["day_type", "block"]:
        print(f"\n{col} values:")
        print(df[col].value_counts(dropna=False).to_string())

    for col in df.select_dtypes(include="number").columns:
        print(f"\n{col}: values occurring 10+ times")
        counts = df[col].value_counts()
        print(counts[counts >= 10].sort_index().to_string())"""
    
    #Temperature Check
    
    """daily_temp = df.groupby("date")["temp_c"].nunique()
    print("Dates with more than one temperature reading:")
    print(daily_temp[daily_temp > 1])
    print("\nMost frequent temperature values:")
    print(df["temp_c"].value_counts().head(10))
    """
    """for col in ["temp_c", "students_on_campus", "queue_minutes_yesterday"]:
        print(f"\n{col}: longest consecutive repeated-value run")
        values = df.sort_values("date")[col]
        run_id = values.ne(values.shift()).cumsum()
        runs = values.groupby(run_id).agg(["first", "size"])
        print(runs.sort_values("size", ascending=False).head(5))
    for col in df.select_dtypes(include="object").columns:
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())"""
    """duplicate_ids = df[df["record_id"].duplicated(keep=False)].sort_values("record_id")
    print(duplicate_ids.to_string(index=False))
    print("Exact duplicate rows:", df.duplicated().sum())
    """
    # Inconsisent menu prices
    """
    print(df["menu_price_rs"].describe())
    print(df["menu_price_rs"].value_counts().sort_index().to_string())
    """
    print("Prices <= 120:", (df["menu_price_rs"] <= 120).sum())
    print("Prices >= 3000:", (df["menu_price_rs"] >= 3000).sum())

    print("Correlation with plates_sold:")
    print(df[["plates_counted_by_cashier", "plates_sold"]].corr())

    print("\nRows where target differs from cashier count by more than 20%:")
    ratio = df["plates_sold"] / df["plates_counted_by_cashier"].replace(0, float("nan"))
    print(df.loc[(ratio > 1.2) | (ratio < 0.8),["record_id", "plates_counted_by_cashier", "plates_sold"]].to_string(index=False))
if __name__ == "__main__":
    inspect_data()