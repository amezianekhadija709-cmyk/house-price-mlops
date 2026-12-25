"""
Feature engineering module.

Responsibility: Transform cleaned data into model-ready features.
Reads from data/processed/cleaned, writes transformed features and the
fitted preprocessor artifact.

The preprocessor is saved to disk because it must be applied identically
at inference time (serving). Re-fitting at serving time is a data leakage
bug — this design prevents it by construction.

Usage:
    python src/features/build_features.py
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ------- Logging -------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("features.build")


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


# ------- Feature creation --------
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive new features from raw columns.

    house_age: derived from year_built. This is safe because year_built
    is a feature (known at prediction time), not derived from the target.
    We deliberately do NOT create price_per_sqft (data leakage — uses target)
    or bed_bath_ratio (adds noise for such a small dataset).

    The current year is computed at runtime. In a production pipeline you
    might want to freeze this to the training year for reproducibility,
    but for this learning project runtime computation is fine.
    """
    df_out = df.copy()
    current_year = pd.Timestamp.now().year
    df_out["house_age"] = current_year - df_out["year_built"]
    logger.info(
        f"Created 'house_age' feature "
        f"(current_year={current_year}, "
        f"range: {df_out['house_age'].min()}–{df_out['house_age'].max()} years)"
    )
    return df_out

# -------- Preprocessor --------
def build_preprocessor(numerical_features: list, categorical_features: list):
    """
    Build a scikit-learn ColumnTransformer preprocessing pipeline.

    Why a Pipeline + ColumnTransformer?
    - ColumnTransformer applies different transformations to different
      columns in one shot, without manual indexing.
    - Wrapping steps in a Pipeline ensures they are always applied in
      the correct order and are saved/loaded as a single atomic object.

    Numerical pipeline:
      1. SimpleImputer (median) — handles any remaining NaNs defensively
      2. StandardScaler — zero mean, unit variance
         Required for LinearRegression (gradient-based optimization is
         sensitive to feature scale). Harmless for RandomForest.
         Applying it universally keeps the pipeline model-agnostic.

    Categorical pipeline:
      1. SimpleImputer (most_frequent) — defensive NaN handling
      2. OneHotEncoder — converts categories to binary indicator columns
         handle_unknown='ignore' means unseen categories at inference
         time (e.g., a new location) produce all-zero rows instead of
         raising an error — a critical production safety property.
    """
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",   # Drop any columns not listed above (e.g., year_built)
    )

    logger.info(f"Built preprocessor | numerical: {numerical_features}")
    logger.info(f"                   | categorical: {categorical_features}")
    return preprocessor


# ------- Pipeline entry point -------
def main():
    params = load_params()

    # Paths
    cleaned_path = params["data"]["cleaned_path"]
    target_col = params["features"]["target"]
    numerical_features = params["features"]["numerical"]
    categorical_features = params["features"]["categorical"]

    # Artifact output paths
    # We store the preprocessor alongside the model, versioned by DVC
    preprocessor_path = "models/preprocessor.pkl"
    features_path = params["data"]["features_path"]

    # Ensure output directories exist
    Path(preprocessor_path).parent.mkdir(parents=True, exist_ok=True)
    Path(features_path).parent.mkdir(parents=True, exist_ok=True)

    # -------- Load cleaned data --------
    logger.info(f"Loading cleaned data from {cleaned_path}")
    df = pd.read_csv(cleaned_path)
    logger.info(f"Shape: {df.shape}")

    # -------- Feature creation ---------
    df = create_features(df)

    # -------- Separate features and target ---------
    # We separate X and y here. The target column (price) must NOT be
    # passed into the preprocessor — it has no transformation applied to it.
    X = df.drop(columns=[target_col])
    y = df[target_col]
    logger.info(f"Features shape: {X.shape} | Target shape: {y.shape}")

    # --------- Fit and transform ---------
    # fit_transform on training data: learns the statistics (mean, std,
    # category lists) AND applies the transformation.
    # At inference time we call only .transform() — never .fit_transform().
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    X_transformed = preprocessor.fit_transform(X)

    # Get feature names after encoding for interpretability
    try:
        feature_names = preprocessor.get_feature_names_out()
        logger.info(f"Output features ({len(feature_names)}): {list(feature_names)}")
    except Exception:
        logger.info(f"Output array shape: {X_transformed.shape}")

    # ------- Save preprocessor artifact ---------
    # This .pkl file is what the inference API loads to transform new inputs.
    # DVC will version this file alongside the model.
    joblib.dump(preprocessor, preprocessor_path)
    logger.info(f"Saved preprocessor → {preprocessor_path}")

    # ------- Save features dataset -------
    # Reconstruct a DataFrame with named columns, then append the target.
    # This file is the input to the training stage.
    try:
        feature_names = preprocessor.get_feature_names_out()
        df_features = pd.DataFrame(X_transformed, columns=feature_names)
    except Exception:
        df_features = pd.DataFrame(X_transformed)

    df_features[target_col] = y.values
    df_features.to_csv(features_path, index=False)
    logger.info(f"Saved features dataset → {features_path}")
    logger.info(
        f"Feature engineering complete. "
        f"Output: {df_features.shape[0]} rows × {df_features.shape[1]} columns"
    )


if __name__ == "__main__":
    main()