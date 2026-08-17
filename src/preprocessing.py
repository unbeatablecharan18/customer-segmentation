from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
CATEGORICAL_FEATURES = ["Gender"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean.columns = [col.strip() for col in df_clean.columns]

    if "Gender" in df_clean.columns:
        df_clean["Gender"] = df_clean["Gender"].astype(str).str.strip().str.title()
        df_clean["Gender"] = df_clean["Gender"].replace({"M": "Male", "F": "Female"})

    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    df_clean = df_clean.dropna(subset=[col for col in NUMERIC_FEATURES if col in df_clean.columns])
    return df_clean


def select_features(
    df: pd.DataFrame,
    option: str = "B",
) -> Tuple[pd.DataFrame, List[str], str]:
    if option == "A":
        selected = ["Annual Income (k$)", "Spending Score (1-100)"]
        description = "Annual Income and Spending Score capture customer purchasing potential and engagement."
    elif option == "C" and "Gender" in df.columns:
        selected = ["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender"]
        description = "Age, income, spending, and gender provide behavioral and demographic context for improved segmentation."
    else:
        selected = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
        description = "Age, Annual Income, and Spending Score form the standard customer segmentation feature set."

    missing = [feature for feature in selected if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing features for selection option {option}: {missing}")

    return df[selected].copy(), selected, description


def build_preprocessing_pipeline(features: List[str]) -> Tuple[Pipeline, List[str]]:
    numeric_features = [feature for feature in features if feature in NUMERIC_FEATURES]
    categorical_features = [feature for feature in features if feature == "Gender"]

    transformers = []
    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)
    feature_names = numeric_features.copy()
    if categorical_features:
        feature_names += ["Gender_Female", "Gender_Male"]
    return Pipeline([("preprocessor", preprocessor)]), feature_names


def prepare_features(df: pd.DataFrame, option: str = "B") -> Tuple[pd.DataFrame, Pipeline, List[str], str]:
    df_clean = clean_data(df)
    X, features, description = select_features(df_clean, option)
    pipeline, transformed_feature_names = build_preprocessing_pipeline(features)
    pipeline.fit(X)
    return X, pipeline, transformed_feature_names, description


def transform_new_customer(
    pipeline: Pipeline,
    feature_df: pd.DataFrame,
    features: List[str],
) -> np.ndarray:
    return pipeline.transform(feature_df[features])
