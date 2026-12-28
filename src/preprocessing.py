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
from sklearn.impute import SimpleImputer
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


def classify_generic_features(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, List[str]]:
    """
    Classifies arbitrary CSV feature columns into numeric, binary categorical,
    and nominal multi-class categorical lists.
    """
    numeric_cols: List[str] = []
    binary_cols: List[str] = []
    nominal_cols: List[str] = []

    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            binary_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            n_unique = series.dropna().nunique()
            if n_unique <= 2:
                binary_cols.append(col)
            else:
                nominal_cols.append(col)

    return {
        "numeric": numeric_cols,
        "binary": binary_cols,
        "nominal": nominal_cols,
    }


def build_generic_preprocessor(
    numeric_cols: List[str],
    binary_cols: List[str],
    nominal_cols: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """
    Constructs a leak-free ColumnTransformer for any arbitrary CSV dataset.
    Includes imputation inside the pipeline so missing values never crash training.
    """
    transformers = []

    if numeric_cols:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if binary_cols:
        bin_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("bin", bin_pipe, binary_cols))

    if nominal_cols:
        nom_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("nom", nom_pipe, nominal_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_generic_train_test_data(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, List[str]], int]:
    """
    Prepares reproducible train/test splits for any uploaded CSV dataset.
    Drops rows where the target is missing/non-numeric and returns
    (X_train, X_test, y_train, y_test, feature_groups, dropped_target_rows).
    """
    y_all = pd.to_numeric(df[target_col], errors="coerce")
    valid_mask = y_all.notna() & np.isfinite(y_all)
    dropped_rows = int((~valid_mask).sum())

    clean_df = df.loc[valid_mask].copy()
    y = y_all.loc[valid_mask].astype(float)

    usable_features = [c for c in feature_cols if c in clean_df.columns and c != target_col]
    # Drop completely empty columns to avoid imputer errors
    usable_features = [c for c in usable_features if clean_df[c].notna().any()]

    if len(clean_df) < 10:
        raise ValueError(
            f"Need at least 10 valid numeric rows in target '{target_col}' to train models (found {len(clean_df)})."
        )
    if not usable_features:
        raise ValueError("Please select at least one valid feature column for training.")

    groups = classify_generic_features(clean_df, usable_features)

    # Normalize categorical/bool columns to strings so mixed object types never break OneHotEncoder
    X = clean_df[usable_features].copy()
    for col in groups["binary"] + groups["nominal"]:
        X[col] = X[col].where(X[col].notna(), np.nan).apply(
            lambda v: str(v) if pd.notna(v) else np.nan
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, groups, dropped_rows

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
