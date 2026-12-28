"""
Data Preprocessing and Pipeline Construction Module
Ensures strict prevention of data leakage by fitting transformers solely on training data.
Handles binary, nominal, ordinal, and continuous numerical variables correctly.
"""

from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline

from .config import (
    TARGET_COL,
    EXPERIMENT_A_EXCLUDE,
    EXPERIMENT_B_EXCLUDE,
    BINARY_FEATURES,
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    NUMERICAL_FEATURES_EXP_A,
    NUMERICAL_FEATURES_EXP_B,
)

def get_experiment_feature_names(experiment: str = "A") -> List[str]:
    """
    Returns the feature list for Experiment A (early prediction) or B (grade-based).
    """
    import pandas as pd
    from .config import DATASET_PATH
    df = pd.read_csv(DATASET_PATH, sep=";")
    exclude = EXPERIMENT_A_EXCLUDE if experiment.upper() == "A" else EXPERIMENT_B_EXCLUDE
    return [c for c in df.columns if c not in exclude]

def build_preprocessor(experiment: str = "A", scale_numeric: bool = True) -> ColumnTransformer:
    """
    Constructs a scikit-learn ColumnTransformer tailored to the experiment.
    - Nominal features (Mjob, Fjob, reason, guardian): OneHotEncoder
    - Binary features (yes/no, GP/MS, etc.): OneHotEncoder(drop='first')
    - Ordinal & Numerical features: StandardScaler (when scale_numeric=True) or passthrough
    """
    numerical_cols = (
        NUMERICAL_FEATURES_EXP_A + ORDINAL_FEATURES
        if experiment.upper() == "A"
        else NUMERICAL_FEATURES_EXP_B + ORDINAL_FEATURES
    )

    numeric_transformer = (
        StandardScaler() if scale_numeric else "passthrough"
    )

    binary_transformer = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False
    )

    nominal_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    transformers = [
        ("num", numeric_transformer, numerical_cols),
        ("bin", binary_transformer, BINARY_FEATURES),
        ("nom", nominal_transformer, NOMINAL_FEATURES),
    ]

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor

def prepare_train_test_data(
    df: pd.DataFrame,
    experiment: str = "A",
    test_size: float = 0.20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits the dataset into train and test sets in a reproducible manner.
    Strictly splits before any preprocessing to prevent data leakage.
    """
    exclude = EXPERIMENT_A_EXCLUDE if experiment.upper() == "A" else EXPERIMENT_B_EXCLUDE
    feature_cols = [c for c in df.columns if c not in exclude]

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test

def get_encoded_feature_names(preprocessor: ColumnTransformer, sample_df: pd.DataFrame) -> List[str]:
    """
    Extracts human-readable names of transformed features from a fitted preprocessor.
    """
    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if trans == "passthrough":
            feature_names.extend(cols)
        elif hasattr(trans, "get_feature_names_out"):
            try:
                names = trans.get_feature_names_out(cols)
                feature_names.extend(names)
            except Exception:
                feature_names.extend(cols)
        else:
            feature_names.extend(cols)
    return feature_names

def detect_outliers_iqr(df: pd.DataFrame, cols: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Investigates potential outliers in numerical columns using the Interquartile Range (IQR) method.
    IQR = Q3 - Q1
    Outlier bounds: [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    """
    if cols is None:
        cols = ["age", "absences", "G1", "G2", "G3"]

    outlier_summary = {}
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = round(q1 - 1.5 * iqr, 2)
        upper_bound = round(q3 + 1.5 * iqr, 2)
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        outlier_summary[col] = {
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers),
            "outlier_percentage": round(len(outliers) / len(series) * 100, 2),
            "outlier_values": sorted(list(set(outliers.tolist())))[:10]
        }

    return outlier_summary
