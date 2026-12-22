
import os
import tempfile
from pathlib import Path

import boto3
import pandas as pd

from src.database import load_prices


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "historical_features.csv"

BUCKET_NAME = os.environ["VFRP_S3_BUCKET"]

s3 = boto3.client("s3", region_name="us-east-2")


def upload_features():
    # Load the processed financial features.
    df = pd.read_csv(CSV_PATH)

    # Convert the dataset to Parquet and upload it.
    with tempfile.TemporaryDirectory() as temp_dir:
        parquet_path = Path(temp_dir) / "historical_features.parquet"
        df.to_parquet(parquet_path, index=False)

        s3.upload_file(
            str(parquet_path),
            BUCKET_NAME,
            "processed/historical_features.parquet"
        )

    print("Successfully uploaded historical features to S3!")


def upload_raw_prices():
    # Retrieve historical price records from PostgreSQL.
    df = load_prices()

    if df.empty:
        raise ValueError("No historical prices found in PostgreSQL.")

    # Convert the raw price records into a Parquet file.
    with tempfile.TemporaryDirectory() as temp_dir:
        parquet_path = Path(temp_dir) / "historical_prices.parquet"
        df.to_parquet(parquet_path, index=False)

        # Upload the file to our S3 bucket.
        s3.upload_file(
            str(parquet_path),
            BUCKET_NAME,
            "raw/historical_prices.parquet"
        )

    print(f"Successfully uploaded {len(df):,} historical price records!")


if __name__ == "__main__":
    upload_raw_prices()
