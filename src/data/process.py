"""
Data processing module.

Responsibility: Load raw data, clean it, and persist the result.
This script is intentionally unaware of model training or feature engineering.
It communicates with the rest of the pipeline only through files on disk.

Usage:
    python src/data/process.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ------- Logging setup -------
# We configure logging at the module level so every function in this file
# automatically uses the same logger. The format includes timestamps so logs
# are useful in CI/CD environments where you need to correlate events.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data.process")

# ------- Congif loader --------
def load_params(params_path: str = "params.yaml") -> dict:
    """
    Load pipeline parameters from the YAML config file.

    Why read from a file instead of hardcoding?
    Because DVC tracks params.yaml and can detect when a parameter changes,
    automatically marking the downstream pipeline stage as 'changed' and
    requiring a re-run. If you hardcode values in the script, DVC has no
    way of knowing a parameter changed.
    """
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    logger.info(f"Loaded parameters from {params_path}")
    return params

# ------- Core processing functions --------
def load_data(raw_path: str) -> pd.DataFrame:
    """Load raw CSV data and perform basic validation."""
    path = Path(raw_path)
    if not path.exists():
        logger.error(f"Raw data file not found: {raw_path}")
        sys.exit(1)  # Exit with non-zero code — signals failure to DVC/CI

    df = pd.read_csv(path)
    logger.info(f"Loaded raw data: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"Columns: {df.columns.tolist()}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values column by column.

    Strategy:
    - Numerical columns → fill with median (robust to outliers, unlike mean)
    - Categorical columns → fill with mode (most frequent category)

    Why not drop rows with missing values?
    With a small dataset (85 rows), dropping even 5 rows is a 6% loss.
    Imputation preserves all training examples.
    """
    df_clean = df.copy()
    missing_summary = df_clean.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]

    if missing_cols.empty:
        logger.info("No missing values detected.")
        return df_clean

    for col in missing_cols.index:
        n_missing = missing_cols[col]
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            fill_value = df_clean[col].median()
            strategy = "median"
        else:
            fill_value = df_clean[col].mode()[0]
            strategy = "mode"

        df_clean[col] = df_clean[col].fillna(fill_value)
        logger.info(
            f"  Imputed {n_missing} missing values in '{col}' "
            f"using {strategy} = {fill_value}"
        )

    return df_clean


def remove_outliers(df: pd.DataFrame, target_col: str = "price") -> pd.DataFrame:
    """
    Remove extreme outliers from the target variable using the IQR method.

    The IQR (Interquartile Range) method:
        Q1 = 25th percentile
        Q3 = 75th percentile
        IQR = Q3 - Q1
        Lower fence = Q1 - 1.5 * IQR
        Upper fence = Q3 + 1.5 * IQR

    Any value outside [lower_fence, upper_fence] is considered an outlier.
    We only apply this to the target variable (price), not to features,
    because outlier removal on features can destroy legitimate rare cases
    (e.g., a genuinely large house is not a data error).
    """
    df_clean = df.copy()
    n_before = len(df_clean)

    Q1 = df_clean[target_col].quantile(0.25)
    Q3 = df_clean[target_col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    logger.info(
        f"Outlier fences for '{target_col}': "
        f"lower={lower:,.0f}, upper={upper:,.0f} "
        f"(Q1={Q1:,.0f}, Q3={Q3:,.0f}, IQR={IQR:,.0f})"
    )

    mask = df_clean[target_col].between(lower, upper)
    df_clean = df_clean[mask]
    n_removed = n_before - len(df_clean)

    if n_removed > 0:
        logger.info(f"Removed {n_removed} outlier rows. Remaining: {len(df_clean)}")
    else:
        logger.info("No outliers removed.")

    return df_clean


def validate_output(df: pd.DataFrame) -> None:
    """
    Basic validation of the cleaned dataframe before saving.

    In a production system this would use a proper data validation
    library (Great Expectations, Pandera). For now, we assert the
    minimum conditions that must be true for downstream stages to work.
    """
    assert len(df) > 0, "Cleaned dataframe is empty — check outlier removal."
    assert "price" in df.columns, "Target column 'price' missing after cleaning."
    assert df.isnull().sum().sum() == 0, "Cleaned dataframe still has missing values."
    logger.info(f"Validation passed. Final shape: {df.shape}")


# --------- Pipeline entry point ---------
def main():
    """
    Orchestrate the data processing pipeline.

    This function is the entry point called by DVC (via dvc.yaml) and
    can also be run directly for development. It reads all paths from
    params.yaml so nothing is hardcoded here.
    """
    params = load_params()
    raw_path = params["data"]["raw_path"]
    cleaned_path = params["data"]["cleaned_path"]

    # Ensure the output directory exists
    Path(cleaned_path).parent.mkdir(parents=True, exist_ok=True)

    # Execute pipeline steps
    df = load_data(raw_path)
    df = handle_missing_values(df)
    df = remove_outliers(df, target_col=params["features"]["target"])
    validate_output(df)

    # Persist the cleaned data
    df.to_csv(cleaned_path, index=False)
    logger.info(f"Saved cleaned data → {cleaned_path}")
    logger.info("Data processing complete.")


if __name__ == "__main__":
    main()