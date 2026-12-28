"""
Data Loading and Validation Module
Handles reading student-mat.csv and user-uploaded CSV files (with delimiter
auto-detection), validating schema compatibility, checking missing values,
and producing descriptive summaries.
"""

import csv
import io
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from .config import DATASET_PATH, TARGET_COL, FEATURE_METADATA

REQUIRED_STUDENT_COLUMNS: List[str] = list(FEATURE_METADATA.keys())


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


def load_uploaded_csv(file_bytes: bytes) -> Tuple[Any, str]:
    """
    Reads any user-uploaded CSV file from raw bytes.
    Automatically detects delimiter (',', ';', '\\t', '|') and encoding (UTF-8 / Latin-1).
    Returns (DataFrame, detected_delimiter).
    """
    import pandas as pd

    if not file_bytes or not file_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    # Decode safely
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Could not decode the uploaded CSV file encoding.")

    # Detect delimiter from a sample of the file
    sample = text[:4096]
    detected_sep = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        detected_sep = dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: first_line.count(d) for d in (";", ",", "\t", "|")}
        best_sep = max(counts, key=counts.get)
        if counts[best_sep] > 0:
            detected_sep = best_sep

    df = pd.read_csv(io.StringIO(text), sep=detected_sep)
    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded CSV file contains no rows or columns.")

    # Strip accidental leading/trailing whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]
    return df, detected_sep


def get_missing_student_columns(df) -> List[str]:
    """Returns any of the 33 UCI student-mat.csv columns missing from df."""
    return [c for c in REQUIRED_STUDENT_COLUMNS if c not in df.columns]


def is_student_schema_compatible(df) -> bool:
    """Returns True if df contains all 33 expected UCI student-mat.csv columns."""
    return len(get_missing_student_columns(df)) == 0


def get_generic_overview(df) -> Dict[str, Any]:
    """Computes general KPI statistics for any arbitrary uploaded CSV."""
    import pandas as pd
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in numeric_cols]
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "numeric_columns": len(numeric_cols),
        "categorical_columns": len(cat_cols),
        "numeric_col_names": numeric_cols,
        "categorical_col_names": cat_cols,
    }


def get_dataset_overview(df) -> Dict[str, Any]:
    """
    Computes key summary KPIs for the overview dashboard (student-mat.csv schema).
    Handles NaN values gracefully if an uploaded compatible CSV contains missing entries.
    """
    total_students = len(df)
    total_features = len(df.columns)
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    g3_series = df[TARGET_COL].dropna()
    valid_count = len(g3_series)
    avg_g3 = float(g3_series.mean()) if valid_count else 0.0
    median_g3 = float(g3_series.median()) if valid_count else 0.0
    std_g3 = float(g3_series.std()) if valid_count > 1 else 0.0
    min_g3 = float(g3_series.min()) if valid_count else 0.0
    max_g3 = float(g3_series.max()) if valid_count else 0.0
    pass_count = int((g3_series >= 10.0).sum()) if valid_count else 0
    pass_rate = float((pass_count / valid_count) * 100.0) if valid_count else 0.0
    zero_count = int((g3_series == 0).sum()) if valid_count else 0
    zero_rate = float((zero_count / valid_count) * 100.0) if valid_count else 0.0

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
    missing count, distinct values sample, and English description.
    """
    import pandas as pd
    records = []
    for col in df.columns:
        meta = FEATURE_METADATA.get(col, {})
        unique_vals = df[col].dropna().unique()
        unique_cnt = len(unique_vals)
        sample_vals = str(list(unique_vals[:4])) + ("..." if unique_cnt > 4 else "")
        records.append({
            "Column Name": col,
            "Group": meta.get("group", "Custom / Uploaded"),
            "Data Type": str(df[col].dtype),
            "Missing": int(df[col].isna().sum()),
            "Unique Count": unique_cnt,
            "Sample Values": sample_vals,
            "Description": meta.get("description", "User-uploaded column")
        })
    return pd.DataFrame(records)


def get_descriptive_stats(df):
    """
    Returns standard descriptive statistics for numerical columns (safe on mixed/empty numeric sets).
    """
    num_df = df.select_dtypes(include="number")
    if num_df.empty:
        return df.describe().T
    return num_df.describe().T
