import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/processed/cleaned_train.csv"  # asli filename se match karo
MODEL_PATH = "models/model.joblib"
TARGET = "plates_sold"

# plates_counted_by_cashier jaan-bujh ke nahi liya: wo almost answer hi hai
# aur API ko prediction ke time pe milta nahi.
NUMERIC = [
    "students_on_campus", "menu_price_rs", "temp_c",
    "exam_days_left", "special_dishes", "queue_minutes_yesterday",
]
CATEGORICAL = ["day_type", "block"]
FEATURES = NUMERIC + CATEGORICAL


def load_xy(path=DATA_PATH):
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_pipeline(estimator):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])