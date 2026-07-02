from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_DIR / "customer_churn_raw" / "customer_churn_raw.csv"
OUTPUT_DIR = PROJECT_DIR / "preprocessing" / "customer_churn_preprocessing"
OUTPUT_PATH = OUTPUT_DIR / "customer_churn_preprocessed.csv"

NUMERIC_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "is_senior",
    "canceled_service",
]
CATEGORICAL_COLUMNS = ["contract_type", "payment_method"]
TARGET_COLUMN = "churn"


def preprocess_data(raw_path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Return a model-ready dataframe using the same steps as the experiment notebook."""
    df = pd.read_csv(raw_path)
    df = df.drop_duplicates(subset=["customer_id"]).copy()
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(df[NUMERIC_COLUMNS].median(numeric_only=True))
    df[CATEGORICAL_COLUMNS] = df[CATEGORICAL_COLUMNS].fillna("Unknown")

    scaler = MinMaxScaler()
    scaled_numeric = pd.DataFrame(
        scaler.fit_transform(df[NUMERIC_COLUMNS]),
        columns=NUMERIC_COLUMNS,
        index=df.index,
    )
    encoded = pd.get_dummies(df[CATEGORICAL_COLUMNS], prefix=CATEGORICAL_COLUMNS, dtype=int)
    processed = pd.concat([scaled_numeric, encoded, df[[TARGET_COLUMN]]], axis=1)
    return processed


def save_preprocessed_dataset(output_path: str | Path = OUTPUT_PATH) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed = preprocess_data()
    processed.to_csv(output_path, index=False)

    train_df, test_df = train_test_split(
        processed,
        test_size=0.2,
        random_state=42,
        stratify=processed[TARGET_COLUMN],
    )
    train_df.to_csv(output_path.parent / "train.csv", index=False)
    test_df.to_csv(output_path.parent / "test.csv", index=False)
    return output_path


if __name__ == "__main__":
    path = save_preprocessed_dataset()
    print(f"Preprocessed dataset saved to {path}")
