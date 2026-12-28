"""
CLI Model Training and Evaluation Script
Executes Experiment A (Early Prediction) and Experiment B (Grade-Based Prediction),
computes MAE, RMSE, R2, 5-fold cross-validation, and feature importances for all models,
and serializes trained pipelines & JSON artifacts for both Streamlit and Vercel API.
"""

import os
import sys
import json
import pickle
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import DATASET_PATH, MODELS_DIR, TARGET_COL
from src.data_loader import load_data, get_dataset_overview
from src.preprocessing import prepare_train_test_data
from src.models import train_and_evaluate_experiment, get_comparison_dataframe
from src.feature_importance import compute_feature_importance, group_encoded_features


def export_feature_importances(df, exp_key: str, fitted_pipelines: dict) -> dict:
    """
    Computes top-10 and grouped feature importances for every non-baseline model
    using the held-out test split (strictly avoiding training-set leakage for
    permutation importance).
    """
    _, X_test, _, y_test = prepare_train_test_data(
        df, experiment=exp_key, test_size=0.20, random_state=42
    )
    out = {}
    for model_name, pipeline in fitted_pipelines.items():
        if model_name.startswith("Baseline"):
            continue
        # Compute full top 10
        df_imp = compute_feature_importance(
            pipeline, model_name, X_test, y_test, top_k=10, random_state=42
        )
        # Also compute full list for cleaner parent-feature grouping
        df_grouped = group_encoded_features(df_imp)
        out[model_name] = {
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
    return out


def run_training_pipeline():
    print("=" * 80)
    print("STUDENT ACADEMIC PERFORMANCE PREDICTION - MACHINE LEARNING PIPELINE")
    print("=" * 80)

    # 1. Load Data
    print(f"\n[1/5] Loading authentic UCI dataset from: {DATASET_PATH}")
    df = load_data()
    overview = get_dataset_overview(df)
    print(f"      Total Students: {overview['total_students']}")
    print(f"      Total Features: {overview['total_features']}")
    print(f"      Missing Values: {overview['missing_values']}")
    print(f"      Average Final Grade (G3): {overview['avg_final_grade']:.2f} / 20.0")
    print(f"      Passing Rate (>= 10): {overview['pass_rate']}%")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # 2. Experiment A: Early Prediction (Without G1 & G2)
    print("\n[2/5] Training Experiment A: Early Academic Performance Prediction (Without G1 & G2)...")
    res_a = train_and_evaluate_experiment(df, experiment="A", test_size=0.20, random_state=42)
    df_cmp_a = get_comparison_dataframe(res_a)
    print("\n--- Experiment A Results (Test Set Performance) ---")
    print(df_cmp_a.to_string(index=False))

    # 3. Experiment B: Grade-Based Prediction (With G1 & G2)
    print("\n[3/5] Training Experiment B: Grade-Based Prediction (With G1 & G2)...")
    res_b = train_and_evaluate_experiment(df, experiment="B", test_size=0.20, random_state=42)
    df_cmp_b = get_comparison_dataframe(res_b)
    print("\n--- Experiment B Results (Test Set Performance) ---")
    print(df_cmp_b.to_string(index=False))

    # 4. Feature Importance Extraction (All Models, Both Experiments, on Held-Out Test Split)
    print("\n[4/5] Computing Feature Importance for all 6 models across both experiments...")
    fi_all = {
        "A": export_feature_importances(df, "A", res_a["fitted_pipelines"]),
        "B": export_feature_importances(df, "B", res_b["fitted_pipelines"]),
    }

    print("\n--- Top 5 Features for Experiment A (Random Forest) ---")
    for item in fi_all["A"]["Random Forest Regressor"]["top_features"][:5]:
        print(f"  #{item['rank']} {item['feature']}: {item['relative_pct']:.2f}%")

    print("\n--- Top 5 Features for Experiment B (Random Forest) ---")
    for item in fi_all["B"]["Random Forest Regressor"]["top_features"][:5]:
        print(f"  #{item['rank']} {item['feature']}: {item['relative_pct']:.2f}%")

    # 5. Save Artifacts
    print("\n[5/5] Saving model pipelines and evaluation metrics to disk...")
    save_data_a = {
        "experiment": "A",
        "description": "Early Academic Performance Prediction (without G1 and G2)",
        "X_train_shape": list(res_a["X_train_shape"]),
        "X_test_shape": list(res_a["X_test_shape"]),
        "results": res_a["results"],
        "comparison_table": df_cmp_a.to_dict(orient="records"),
    }
    with open(MODELS_DIR / "experiment_A_metrics.json", "w", encoding="utf-8") as f:
        json.dump(save_data_a, f, indent=2)

    save_data_b = {
        "experiment": "B",
        "description": "Grade-Based Prediction (with G1 and G2)",
        "X_train_shape": list(res_b["X_train_shape"]),
        "X_test_shape": list(res_b["X_test_shape"]),
        "results": res_b["results"],
        "comparison_table": df_cmp_b.to_dict(orient="records"),
    }
    with open(MODELS_DIR / "experiment_B_metrics.json", "w", encoding="utf-8") as f:
        json.dump(save_data_b, f, indent=2)

    with open(MODELS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(fi_all, f, indent=2)

    with open(MODELS_DIR / "experiment_A_pipelines.pkl", "wb") as f:
        pickle.dump(res_a["fitted_pipelines"], f)

    with open(MODELS_DIR / "experiment_B_pipelines.pkl", "wb") as f:
        pickle.dump(res_b["fitted_pipelines"], f)

    print(f"      Artifacts saved successfully in: {MODELS_DIR}")
    print("\n[SUCCESS] Machine learning training pipeline completed successfully!\n")


if __name__ == "__main__":
    run_training_pipeline()
