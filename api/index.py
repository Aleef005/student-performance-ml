"""
FastAPI Backend for Vercel Deployment
Student Academic Performance Prediction Using Machine Learning

Serves REST API endpoints for:
- Dataset overview KPIs, raw records, column metadata, descriptive stats, data quality
- Preprocessing details & IQR outlier detection
- Model comparison metrics & cross-validation results (Experiment A & B)
- Precomputed feature importance rankings (MDI / Coefficient Magnitude / Permutation)
- Live student final grade (G3) prediction using trained scikit-learn pipelines
- Actual vs Predicted & residual diagnostic arrays
- Original CSV download

Important: Static frontend assets live in /public and are served automatically by Vercel CDN.
Do NOT mount /public with app.mount() on Vercel.
"""

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# Ensure project root is importable on Vercel
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    BINARY_FEATURES,
    DATASET_PATH,
    EXPERIMENT_A_EXCLUDE,
    EXPERIMENT_B_EXCLUDE,
    FEATURE_GROUPS,
    FEATURE_METADATA,
    GRADE_MAX,
    GRADE_MIN,
    MODELS_DIR,
    NOMINAL_FEATURES,
    NUMERICAL_FEATURES_EXP_A,
    NUMERICAL_FEATURES_EXP_B,
    ORDINAL_FEATURES,
    TARGET_COL,
)
from src.data_loader import (
    get_column_details,
    get_dataset_overview,
    get_descriptive_stats,
    load_data,
)
from src.feature_importance import compute_feature_importance, group_encoded_features
from src.models import get_comparison_dataframe, train_and_evaluate_experiment
from src.preprocessing import detect_outliers_iqr, prepare_train_test_data
from src.utils import get_grade_classification

# -----------------------------------------------------------------------------
# FastAPI App Setup
# -----------------------------------------------------------------------------
app = FastAPI(
    title="Student Academic Performance Prediction API",
    description="Machine Learning API trained on the authentic UCI student-mat.csv dataset.",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# In-memory Caches (warm across serverless invocations)
# -----------------------------------------------------------------------------
_DF_CACHE: Optional[pd.DataFrame] = None
_METRICS_CACHE: Dict[str, Dict[str, Any]] = {}
_PIPELINES_CACHE: Dict[str, Dict[str, Any]] = {}
_FEATURE_IMP_CACHE: Optional[Dict[str, Any]] = None


def get_df() -> pd.DataFrame:
    global _DF_CACHE
    if _DF_CACHE is None:
        _DF_CACHE = load_data(str(DATASET_PATH))
    return _DF_CACHE


def get_metrics(experiment: str) -> Dict[str, Any]:
    exp = experiment.upper()
    if exp not in ("A", "B"):
        raise HTTPException(status_code=400, detail="experiment must be 'A' or 'B'")

    if exp not in _METRICS_CACHE:
        metrics_path = MODELS_DIR / f"experiment_{exp}_metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                _METRICS_CACHE[exp] = json.load(f)
        else:
            # Safe fallback: train on authentic dataset
            res = train_and_evaluate_experiment(get_df(), experiment=exp, test_size=0.20, random_state=42)
            df_cmp = get_comparison_dataframe(res)
            _METRICS_CACHE[exp] = {
                "experiment": exp,
                "description": (
                    "Early Academic Performance Prediction (without G1 and G2)"
                    if exp == "A"
                    else "Grade-Based Prediction (with G1 and G2)"
                ),
                "X_train_shape": list(res["X_train_shape"]),
                "X_test_shape": list(res["X_test_shape"]),
                "results": res["results"],
                "comparison_table": df_cmp.to_dict(orient="records"),
            }
            _PIPELINES_CACHE[exp] = res["fitted_pipelines"]
    return _METRICS_CACHE[exp]


def get_pipelines(experiment: str) -> Dict[str, Any]:
    exp = experiment.upper()
    if exp not in ("A", "B"):
        raise HTTPException(status_code=400, detail="experiment must be 'A' or 'B'")

    if exp not in _PIPELINES_CACHE:
        pkl_path = MODELS_DIR / f"experiment_{exp}_pipelines.pkl"
        loaded = False
        if pkl_path.exists():
            try:
                with open(pkl_path, "rb") as f:
                    _PIPELINES_CACHE[exp] = pickle.load(f)
                loaded = True
            except Exception:
                # If pickled with a different Python/scikit-learn version on Vercel,
                # gracefully retrain in-memory (395 rows takes ~2 seconds).
                loaded = False
        if not loaded:
            res = train_and_evaluate_experiment(get_df(), experiment=exp, test_size=0.20, random_state=42)
            _PIPELINES_CACHE[exp] = res["fitted_pipelines"]
            if exp not in _METRICS_CACHE:
                df_cmp = get_comparison_dataframe(res)
                _METRICS_CACHE[exp] = {
                    "experiment": exp,
                    "description": (
                        "Early Academic Performance Prediction (without G1 and G2)"
                        if exp == "A"
                        else "Grade-Based Prediction (with G1 and G2)"
                    ),
                    "X_train_shape": list(res["X_train_shape"]),
                    "X_test_shape": list(res["X_test_shape"]),
                    "results": res["results"],
                    "comparison_table": df_cmp.to_dict(orient="records"),
                }
    return _PIPELINES_CACHE[exp]


def get_all_feature_importances() -> Dict[str, Any]:
    global _FEATURE_IMP_CACHE
    if _FEATURE_IMP_CACHE is None:
        fi_path = MODELS_DIR / "feature_importance.json"
        if fi_path.exists():
            with open(fi_path, "r", encoding="utf-8") as f:
                _FEATURE_IMP_CACHE = json.load(f)
        else:
            _FEATURE_IMP_CACHE = {}
    return _FEATURE_IMP_CACHE


# -----------------------------------------------------------------------------
# Request Schema for Student Grade Prediction
# -----------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    experiment: Literal["A", "B"] = "A"
    model_name: str = "Random Forest Regressor"
    features: Dict[str, Any] = Field(..., description="Student feature dictionary matching UCI schema")


# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    df = get_df()
    return {
        "status": "ok",
        "dataset_rows": len(df),
        "dataset_columns": len(df.columns),
    }


@app.get("/api/overview")
def api_overview():
    df = get_df()
    stats = get_dataset_overview(df)
    g3_values = df[TARGET_COL].astype(int).tolist()
    return {
        "stats": stats,
        "g3_values": g3_values,
        "target_col": TARGET_COL,
        "grade_min": GRADE_MIN,
        "grade_max": GRADE_MAX,
        "passing_grade": 10.0,
    }


@app.get("/api/dataset")
def api_dataset():
    df = get_df()
    col_details = get_column_details(df).to_dict(orient="records")
    desc_df = get_descriptive_stats(df).round(3).reset_index()
    desc_df.rename(columns={"index": "Feature"}, inplace=True)
    desc_stats = desc_df.to_dict(orient="records")

    # Clean JSON-serializable records
    records = df.to_dict(orient="records")

    return {
        "columns": list(df.columns),
        "total_rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "zero_grade_count": int((df[TARGET_COL] == 0).sum()),
        "zero_grade_rate": round(float((df[TARGET_COL] == 0).mean() * 100.0), 1),
        "column_details": col_details,
        "descriptive_stats": desc_stats,
        "feature_groups": FEATURE_GROUPS,
        "feature_metadata": FEATURE_METADATA,
        "records": records,
    }


@app.get("/api/dataset/download")
def api_dataset_download():
    if not DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found")
    return FileResponse(
        path=str(DATASET_PATH),
        media_type="text/csv",
        filename="student-mat.csv",
    )


@app.get("/api/eda")
def api_eda():
    df = get_df()
    numeric_cols = [
        "age", "Medu", "Fedu", "traveltime", "studytime",
        "failures", "famrel", "freetime", "goout", "Dalc",
        "Walc", "health", "absences", "G1", "G2", "G3",
    ]
    corr_df = df[[c for c in numeric_cols if c in df.columns]].corr().round(2)

    # Convert columns needed for all 12 EDA plots cleanly
    cols = [
        "school", "sex", "age", "address", "Medu", "Fedu",
        "studytime", "failures", "absences", "G1", "G2", "G3",
    ]
    records = df[cols].to_dict(orient="records")

    # Precomputed parental education averages for bar chart
    medu_means = df.groupby("Medu")["G3"].mean().round(2).to_dict()
    fedu_means = df.groupby("Fedu")["G3"].mean().round(2).to_dict()

    # Correlations for dynamic plain-English insights
    g1_r = round(float(df["G1"].corr(df["G3"])), 2)
    g2_r = round(float(df["G2"].corr(df["G3"])), 2)
    fail_r = round(float(df["failures"].corr(df["G3"])), 2)
    abs_r = round(float(df["absences"].corr(df["G3"])), 2)

    return {
        "records": records,
        "correlation_matrix": {
            "labels": list(corr_df.columns),
            "z": corr_df.values.tolist(),
        },
        "parental_edu_means": {
            "Medu": {str(k): v for k, v in medu_means.items()},
            "Fedu": {str(k): v for k, v in fedu_means.items()},
        },
        "highlights": {
            "g1_g3_corr": g1_r,
            "g2_g3_corr": g2_r,
            "failures_g3_corr": fail_r,
            "absences_g3_corr": abs_r,
            "mean_g3": round(float(df["G3"].mean()), 2),
            "median_g3": round(float(df["G3"].median()), 2),
            "zero_g3_count": int((df["G3"] == 0).sum()),
            "zero_g3_pct": round(float((df["G3"] == 0).mean() * 100.0), 1),
        },
    }


@app.get("/api/preprocessing")
def api_preprocessing():
    df = get_df()
    iqr = detect_outliers_iqr(df)
    outliers_table = [
        {
            "feature": col,
            "Q1": v["Q1"],
            "Q3": v["Q3"],
            "IQR": v["IQR"],
            "lower_bound": v["lower_bound"],
            "upper_bound": v["upper_bound"],
            "outlier_count": v["outlier_count"],
            "outlier_percentage": v["outlier_percentage"],
            "outlier_values": v["outlier_values"][:6],
        }
        for col, v in iqr.items()
    ]
    return {
        "binary_features": BINARY_FEATURES,
        "nominal_features": NOMINAL_FEATURES,
        "ordinal_features": ORDINAL_FEATURES,
        "numerical_exp_a": NUMERICAL_FEATURES_EXP_A,
        "numerical_exp_b": NUMERICAL_FEATURES_EXP_B,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "train_ratio": 0.80,
        "test_ratio": 0.20,
        "random_state": 42,
        "outliers": outliers_table,
    }


@app.get("/api/metrics")
def api_metrics(experiment: str = Query("A", pattern="^[AaBb]$")):
    return get_metrics(experiment.upper())


@app.get("/api/feature-importance")
def api_feature_importance(
    experiment: str = Query("A", pattern="^[AaBb]$"),
    model_name: str = Query("Random Forest Regressor"),
):
    exp = experiment.upper()
    fi_all = get_all_feature_importances()

    if exp in fi_all and model_name in fi_all[exp]:
        return {
            "experiment": exp,
            "model_name": model_name,
            **fi_all[exp][model_name],
        }

    # Live fallback calculation if model not found in cache
    pipelines = get_pipelines(exp)
    if model_name not in pipelines:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {list(pipelines.keys())}",
        )
    if model_name.startswith("Baseline"):
        raise HTTPException(
            status_code=400,
            detail="Baseline mean predictor does not use input features.",
        )

    df = get_df()
    _, X_test, _, y_test = prepare_train_test_data(df, experiment=exp, test_size=0.20, random_state=42)
    df_imp = compute_feature_importance(
        pipelines[model_name], model_name, X_test, y_test, top_k=10, random_state=42
    )
    df_grouped = group_encoded_features(df_imp)
    return {
        "experiment": exp,
        "model_name": model_name,
        "method": str(df_imp["Method"].iloc[0]) if len(df_imp) > 0 else "N/A",
        "top_features": [
            {
                "rank": int(row["Rank"]),
                "feature": str(row["Feature"]),
                "importance": round(float(row["Importance"]), 6),
                "relative_pct": round(float(row["Relative Importance (%)"]), 2),
            }
            for _, row in df_imp.iterrows()
        ],
        "grouped_features": [
            {
                "base_feature": str(row["Base Feature"]),
                "cumulative_importance": round(float(row["Cumulative Importance"]), 6),
                "importance_pct": round(float(row.get("Importance (%)", 0.0)), 2),
            }
            for _, row in df_grouped.head(10).iterrows()
        ],
    }


@app.post("/api/predict")
def api_predict(payload: PredictionRequest):
    exp = payload.experiment.upper()
    model_name = payload.model_name
    pipelines = get_pipelines(exp)
    metrics = get_metrics(exp)

    if model_name not in pipelines:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'. Available models: {list(pipelines.keys())}",
        )

    exclude = EXPERIMENT_A_EXCLUDE if exp == "A" else EXPERIMENT_B_EXCLUDE
    df = get_df()
    required_cols = [c for c in df.columns if c not in exclude]

    # Build sanitized single-row record using defaults for any omitted optional key
    row: Dict[str, Any] = {}
    int_cols = {
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2",
    }

    for col in required_cols:
        if col in payload.features:
            val = payload.features[col]
        else:
            val = FEATURE_METADATA[col]["default"]

        if col in int_cols:
            try:
                num_val = int(round(float(val)))
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Feature '{col}' must be numeric.")
            meta = FEATURE_METADATA[col]
            if "min" in meta and "max" in meta:
                num_val = max(meta["min"], min(meta["max"], num_val))
            row[col] = num_val
        else:
            row[col] = str(val)

    input_df = pd.DataFrame([row], columns=required_cols)

    try:
        raw_pred = float(pipelines[model_name].predict(input_df)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    was_clamped = raw_pred < GRADE_MIN or raw_pred > GRADE_MAX
    clamped_pred = float(max(GRADE_MIN, min(GRADE_MAX, raw_pred)))
    label, color, description = get_grade_classification(clamped_pred)
    model_metrics = metrics["results"].get(model_name, {})

    # Profile drivers (same rule-based academic context as Streamlit app)
    positives: List[str] = []
    risks: List[str] = []

    if row["studytime"] >= 3:
        positives.append("High weekly study investment (≥ 5 hours/week).")
    if row["failures"] == 0:
        positives.append("Clean academic record (0 past class failures).")
    if row["higher"] == "yes":
        positives.append("Strong motivation to pursue higher education.")
    if row["Medu"] >= 3:
        positives.append("Higher maternal education level supporting academic guidance.")
    if exp == "B" and row.get("G2", 0) >= 12:
        positives.append(f"Strong second-period exam grade (G2 = {row['G2']}/20).")
    if not positives:
        positives.append("Baseline engagement indicators present.")

    if row["failures"] > 0:
        risks.append(f"History of {row['failures']} past class failure(s) (strong risk indicator).")
    if row["absences"] > 12:
        risks.append(f"Elevated school absences ({row['absences']} days missed).")
    if row["studytime"] == 1:
        risks.append("Low weekly study time (< 2 hours/week).")
    if row["Dalc"] >= 3 or row["Walc"] >= 4:
        risks.append("Elevated alcohol consumption pattern associated with lower focus.")
    if exp == "B" and row.get("G2", 20) < 10:
        risks.append(f"Low second-period exam grade (G2 = {row['G2']}/20) indicates immediate support needed.")
    if not risks:
        risks.append("No major risk factors flagged in the submitted inputs.")

    return {
        "experiment": exp,
        "model_name": model_name,
        "raw_prediction": round(raw_pred, 2),
        "predicted_grade": round(clamped_pred, 2),
        "was_clamped": was_clamped,
        "classification": label,
        "classification_color": color,
        "classification_description": description,
        "model_mae": model_metrics.get("MAE"),
        "model_rmse": model_metrics.get("RMSE"),
        "model_r2": model_metrics.get("R2"),
        "favorable_indicators": positives,
        "risk_factors": risks,
        "used_features": required_cols,
    }


@app.get("/api/diagnostics")
def api_diagnostics(
    experiment: str = Query("A", pattern="^[AaBb]$"),
    model_name: str = Query("Linear Regression"),
):
    metrics = get_metrics(experiment.upper())
    results = metrics["results"]
    if model_name not in results:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {list(results.keys())}",
        )
    m = results[model_name]
    return {
        "experiment": experiment.upper(),
        "model_name": model_name,
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "R2": m["R2"],
        "CV_MAE": m["CV_MAE"],
        "CV_MAE_STD": m["CV_MAE_STD"],
        "Train_R2": m["Train_R2"],
        "y_test": m["y_test"],
        "y_test_pred": m["y_test_pred"],
        "residuals": m["residuals"],
    }


# -----------------------------------------------------------------------------
# Local Development Convenience (ignored by Vercel)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    from fastapi.staticfiles import StaticFiles

    public_dir = ROOT_DIR / "public"
    if public_dir.exists():
        app.mount("/", StaticFiles(directory=str(public_dir), html=True), name="static")
    uvicorn.run(app, host="127.0.0.1", port=8000)
