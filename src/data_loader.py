"""
Data Loading and Validation Module
Handles reading student-mat.csv, validating schema, checking missing values,
and producing descriptive summaries.
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from .config import DATASET_PATH, TARGET_COL, FEATURE_METADATA

def load_data(filepath: Optional[str] = None):
    """
    Loads student-mat.csv dataset using pandas.
    The UCI dataset uses ';' delimiter.
    """
    import pandas as pd
    target_path = Path(filepath) if filepath else DATASET_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {target_path}")

    # The authentic UCI dataset uses semicolon separator
    df = pd.read_csv(target_path, sep=";")
    return df

def get_dataset_overview(df) -> Dict[str, Any]:
    """
    Computes key summary KPIs for the overview dashboard.
    """
    total_students = len(df)
    total_features = len(df.columns)
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    g3_series = df[TARGET_COL]
    avg_g3 = float(g3_series.mean())
    median_g3 = float(g3_series.median())
    std_g3 = float(g3_series.std())
    min_g3 = float(g3_series.min())
    max_g3 = float(g3_series.max())
    pass_count = int((g3_series >= 10.0).sum())
    pass_rate = float((pass_count / total_students) * 100.0)
    zero_count = int((g3_series == 0).sum())
    zero_rate = float((zero_count / total_students) * 100.0)

    return {
        "total_students": total_students,
        "total_features": total_features,
        "missing_values": missing_count,
        "duplicate_records": duplicate_count,
        "avg_final_grade": round(avg_g3, 2),
        "median_final_grade": round(median_g3, 2),
        "std_final_grade": round(std_g3, 2),
        "min_final_grade": round(min_g3, 1),
        "max_final_grade": round(max_g3, 1),
        "pass_count": pass_count,
        "pass_rate": round(pass_rate, 1),
        "zero_grade_count": zero_count,
        "zero_grade_rate": round(zero_rate, 1),
    }

def get_column_details(df):
    """
    Returns a dataframe summarizing column name, category, dtype, unique count,
    distinct values sample, and English description.
    """
    import pandas as pd
    records = []
    for col in df.columns:
        meta = FEATURE_METADATA.get(col, {})
        unique_vals = df[col].unique()
        unique_cnt = len(unique_vals)
        sample_vals = str(list(unique_vals[:4])) + ("..." if unique_cnt > 4 else "")
        records.append({
            "Column Name": col,
            "Group": meta.get("group", "General"),
            "Data Type": str(df[col].dtype),
            "Unique Count": unique_cnt,
            "Sample Values": sample_vals,
            "Description": meta.get("description", "No description available")
        })
    return pd.DataFrame(records)

def get_descriptive_stats(df):
    """
    Returns standard descriptive statistics for numerical columns.
    """
    return df.describe().T
