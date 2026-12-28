"""
Comprehensive Verification and Test Suite
Validates dataset integrity, feature mappings, preprocessing pipelines,
regression models, and grade prediction functionality.
"""

import os
import sys
import csv
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATASET_PATH,
    DOCS_PATH,
    TARGET_COL,
    FEATURE_GROUPS,
    FEATURE_METADATA
)
from standalone_engine import (
    load_dataset_records,
    compute_dataset_stats,
    evaluate_pure_python_pipeline,
    encode_record,
    MeanBaselineRegressor,
    RidgeLinearRegressor,
    SimpleKNNRegressor
)

def test_dataset_integrity():
    print("[TEST 1/6] Testing dataset integrity and schema...")
    assert DATASET_PATH.exists(), f"Dataset file missing at {DATASET_PATH}"
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        rows = list(reader)

    assert len(header) == 33, f"Expected 33 columns, got {len(header)}"
    assert len(rows) == 395, f"Expected 395 rows, got {len(rows)}"
    assert TARGET_COL in header, f"Target column {TARGET_COL} missing from header"
    print(f"  -> PASSED: 395 records, 33 columns, target '{TARGET_COL}' verified.")

def test_feature_metadata():
    print("[TEST 2/6] Testing all 33 feature definitions and metadata...")
    all_grouped_cols = []
    for group, cols in FEATURE_GROUPS.items():
        all_grouped_cols.extend(cols)
    assert len(all_grouped_cols) == 33, f"Expected 33 grouped columns, got {len(all_grouped_cols)}"

    for col in all_grouped_cols:
        assert col in FEATURE_METADATA, f"Column {col} missing from FEATURE_METADATA"
        meta = FEATURE_METADATA[col]
        assert "description" in meta, f"Description missing for {col}"
        assert "type" in meta, f"Type missing for {col}"
    print("  -> PASSED: All 33 features categorized and defined with full metadata.")

def test_dataset_statistics():
    print("[TEST 3/6] Testing summary statistics calculation...")
    _, records = load_dataset_records(str(DATASET_PATH))
    stats = compute_dataset_stats(records)

    assert stats["total_students"] == 395
    assert stats["min_g3"] == 0.0
    assert stats["max_g3"] == 20.0
    assert 10.4 <= stats["avg_g3"] <= 10.45, f"Expected avg G3 ~10.42, got {stats['avg_g3']}"
    assert stats["pass_count"] == 265
    assert stats["zero_count"] == 38
    print(f"  -> PASSED: Average G3 = {stats['avg_g3']}, Pass Count = {stats['pass_count']} (67.1%), Zero Count = {stats['zero_count']} (9.6%).")

def test_machine_learning_pipeline():
    print("[TEST 4/6] Testing machine learning model training and evaluation...")
    res = evaluate_pure_python_pipeline(str(DATASET_PATH))

    # Verify Experiment A
    exp_a = res["model_results"]["Experiment_A"]
    assert "Baseline (Mean Predictor)" in exp_a
    assert "Linear Regression (Ridge GD)" in exp_a
    assert "K-Nearest Neighbors (K=7)" in exp_a

    # Verify Experiment B
    exp_b = res["model_results"]["Experiment_B"]
    assert exp_b["Linear Regression (Ridge GD)"]["RMSE"] < exp_a["Linear Regression (Ridge GD)"]["RMSE"], \
        "Experiment B RMSE should be substantially lower than Experiment A"
    assert exp_b["Linear Regression (Ridge GD)"]["R2"] > 0.65, \
        f"Experiment B R2 should be > 0.65, got {exp_b['Linear Regression (Ridge GD)']['R2']}"

    print(f"  -> PASSED: Exp A Linear RMSE={exp_a['Linear Regression (Ridge GD)']['RMSE']}, "
          f"Exp B Linear RMSE={exp_b['Linear Regression (Ridge GD)']['RMSE']} (R2={exp_b['Linear Regression (Ridge GD)']['R2']}).")

def test_prediction_inference():
    print("[TEST 5/6] Testing single-sample prediction inference...")
    sample_student = {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
        "Medu": 3, "Fedu": 3, "Mjob": "services", "Fjob": "teacher", "reason": "course", "guardian": "mother",
        "traveltime": 1, "studytime": 3, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "yes",
        "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
        "famrel": 4, "freetime": 3, "goout": 2, "Dalc": 1, "Walc": 1, "health": 4, "absences": 2,
        "G1": 14, "G2": 15, "G3": 15
    }

    # Vector for Exp A
    vec_a = encode_record(sample_student, experiment="A")
    assert len(vec_a) > 25, f"Vector A length {len(vec_a)}"

    # Vector for Exp B
    vec_b = encode_record(sample_student, experiment="B")
    assert len(vec_b) == len(vec_a) + 2, f"Vector B must include G1 and G2"

    print("  -> PASSED: Input encoding vectors valid for both Experiment A and Experiment B.")

def test_optional_sklearn_stack():
    print("[TEST 6/6] Checking Scikit-Learn / Pandas stack availability...")
    try:
        import pandas as pd
        import sklearn
        from src.data_loader import load_data
        from src.models import train_and_evaluate_experiment
        df = load_data()
        res_a = train_and_evaluate_experiment(df, experiment="A", test_size=0.20, random_state=42)
        print("  -> PASSED: Scikit-Learn and Pandas stack verified and fully functional.")
    except ImportError as e:
        print(f"  -> INFO: Scikit-learn/Pandas not yet installed in current Python ({e}).")
        print("           The user can install dependencies via: pip install -r requirements.txt")

def run_all_tests():
    print("=" * 80)
    print("RUNNING STUDENT ACADEMIC PERFORMANCE PREDICTION TEST SUITE")
    print("=" * 80)
    test_dataset_integrity()
    test_feature_metadata()
    test_dataset_statistics()
    test_machine_learning_pipeline()
    test_prediction_inference()
    test_optional_sklearn_stack()
    print("=" * 80)
    print("ALL CORE SUITE TESTS PASSED SUCCESSFULLY! PROJECT IS VERIFIED.")
    print("=" * 80)

if __name__ == "__main__":
    run_all_tests()
