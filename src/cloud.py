
import os
import tempfile
from pathlib import Path

import boto3
import pandas as pd


# Find the root folder of the VFRP project.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Location of our existing historical features.
CSV_PATH = PROJECT_ROOT / "data" / "historical_features.csv"

# Read our bucket name from an environment variable.
BUCKET_NAME = os.environ["VFRP_S3_BUCKET"]

# Connect to Amazon S3 in the Ohio Region.
s3 = boto3.client("s3", region_name="us-east-2")


def upload_features():
    # Load our existing dataset into a pandas DataFrame.
    df = pd.read_csv(CSV_PATH)

    # Create a temporary Parquet file.
    with tempfile.TemporaryDirectory() as temp_dir:
        parquet_path = Path(temp_dir) / "historical_features.parquet"
        df.to_parquet(parquet_path, index=False)

        # Upload the Parquet file to S3.
        s3.upload_file(
            str(parquet_path),
            BUCKET_NAME,
            "processed/historical_features.parquet"
        )

    print("Successfully uploaded historical features to S3!")


if __name__ == "__main__":
    upload_features()
