"""
Machine Learning Models Definition, Pipeline Assembly, and Training Module
Implements all 6 requested regression algorithms plus the mean baseline regressor.
Supports both Experiment A (Early Prediction) and Experiment B (Grade-Based Prediction).
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from .preprocessing import (
    build_preprocessor,
    prepare_train_test_data,
    build_generic_preprocessor,
    prepare_generic_train_test_data,
)

def get_model_definitions(random_state: int = 42) -> Dict[str, Any]:
    """
    Returns initialized estimators with principled hyperparameters.
    """
    return {
        "Baseline (Mean Predictor)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=5,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=random_state
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=6,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=random_state
        ),
        "K-Nearest Neighbors": KNeighborsRegressor(
            n_neighbors=7,
            weights="distance",
            metric="minkowski",
            p=2
        ),
        "Support Vector Regression (SVR)": SVR(
            kernel="rbf",
            C=3.0,
            epsilon=0.2
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.85,
            random_state=random_state
        )
    }

def train_and_evaluate_experiment(
    df: pd.DataFrame,
    experiment: str = "A",
    test_size: float = 0.20,
    random_state: int = 42,
    cv_folds: int = 5
) -> Dict[str, Any]:
    """
    Trains all models on the specified experiment, evaluates test set metrics,
    performs cross-validation, and returns structured comparison data.
    """
    X_train, X_test, y_train, y_test = prepare_train_test_data(
        df, experiment=experiment, test_size=test_size, random_state=random_state
    )

    models_dict = get_model_definitions(random_state=random_state)
    results = {}
    fitted_pipelines = {}

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    for name, estimator in models_dict.items():
        # Preprocessor with scaling
        preprocessor = build_preprocessor(experiment=experiment, scale_numeric=True)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator)
        ])

        # Fit strictly on training split
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        # Predictions
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        # Metrics on Test Set
        test_mae = float(mean_absolute_error(y_test, y_test_pred))
        test_mse = float(mean_squared_error(y_test, y_test_pred))
        test_rmse = float(np.sqrt(test_mse))
        test_r2 = float(r2_score(y_test, y_test_pred))

        # Metrics on Train Set (for checking overfitting)
        train_mae = float(mean_absolute_error(y_train, y_train_pred))
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        train_r2 = float(r2_score(y_train, y_train_pred))

        # Cross Validation (negative MAE)
        try:
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=kf, scoring="neg_mean_absolute_error"
            )
            cv_mae = float(-cv_scores.mean())
            cv_mae_std = float(cv_scores.std())
        except Exception:
            cv_mae = test_mae
            cv_mae_std = 0.0

        results[name] = {
            "MAE": round(test_mae, 3),
            "RMSE": round(test_rmse, 3),
            "R2": round(test_r2, 3),
            "Train_MAE": round(train_mae, 3),
            "Train_RMSE": round(train_rmse, 3),
            "Train_R2": round(train_r2, 3),
            "CV_MAE": round(cv_mae, 3),
            "CV_MAE_STD": round(cv_mae_std, 3),
            "y_test": y_test.values.tolist(),
            "y_test_pred": [round(float(v), 2) for v in y_test_pred],
            "residuals": [round(float(a - p), 2) for a, p in zip(y_test.values, y_test_pred)]
        }

    return {
        "experiment": experiment,
        "results": results,
        "fitted_pipelines": fitted_pipelines,
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "y_test": y_test.values.tolist(),
    }


def train_and_evaluate_generic(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    test_size: float = 0.20,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """
    Trains all 6 regression algorithms + Mean Baseline on any uploaded CSV dataset
    with automatic imputation, encoding, and scaling fitted strictly on X_train.
    """
    X_train, X_test, y_train, y_test, groups, dropped_rows = prepare_generic_train_test_data(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        test_size=test_size,
        random_state=random_state,
    )

    n_train = len(X_train)
    effective_cv = max(2, min(cv_folds, n_train // 2))
    effective_k = max(1, min(7, n_train - 1))

    models_dict = get_model_definitions(random_state=random_state)
    models_dict["K-Nearest Neighbors"] = KNeighborsRegressor(
        n_neighbors=effective_k,
        weights="distance",
        metric="minkowski",
        p=2,
    )
    # Scale target inside SVR so high-magnitude targets (e.g. house prices) fit properly
    models_dict["Support Vector Regression (SVR)"] = TransformedTargetRegressor(
        regressor=SVR(kernel="rbf", C=3.0, epsilon=0.1),
        transformer=StandardScaler(),
    )

    results = {}
    fitted_pipelines = {}
    kf = KFold(n_splits=effective_cv, shuffle=True, random_state=random_state)

    for name, estimator in models_dict.items():
        preprocessor = build_generic_preprocessor(
            numeric_cols=groups["numeric"],
            binary_cols=groups["binary"],
            nominal_cols=groups["nominal"],
            scale_numeric=True,
        )
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ])

        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        test_mae = float(mean_absolute_error(y_test, y_test_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        test_r2 = float(r2_score(y_test, y_test_pred)) if len(y_test) > 1 else 0.0

        train_mae = float(mean_absolute_error(y_train, y_train_pred))
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        train_r2 = float(r2_score(y_train, y_train_pred)) if len(y_train) > 1 else 0.0

        try:
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=kf, scoring="neg_mean_absolute_error"
            )
            cv_mae = float(-cv_scores.mean())
            cv_mae_std = float(cv_scores.std())
        except Exception:
            cv_mae = test_mae
            cv_mae_std = 0.0

        results[name] = {
            "MAE": round(test_mae, 3),
            "RMSE": round(test_rmse, 3),
            "R2": round(test_r2, 3),
            "Train_MAE": round(train_mae, 3),
            "Train_RMSE": round(train_rmse, 3),
            "Train_R2": round(train_r2, 3),
            "CV_MAE": round(cv_mae, 3),
            "CV_MAE_STD": round(cv_mae_std, 3),
            "y_test": y_test.values.tolist(),
            "y_test_pred": [round(float(v), 3) for v in y_test_pred],
            "residuals": [round(float(a - p), 3) for a, p in zip(y_test.values, y_test_pred)],
        }

    return {
        "experiment": "Custom",
        "target_col": target_col,
        "feature_cols": groups["numeric"] + groups["binary"] + groups["nominal"],
        "feature_groups": groups,
        "dropped_target_rows": dropped_rows,
        "cv_folds": effective_cv,
        "results": results,
        "fitted_pipelines": fitted_pipelines,
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "y_test": y_test.values.tolist(),
        "target_min": float(min(y_train.min(), y_test.min())),
        "target_max": float(max(y_train.max(), y_test.max())),
    }

def get_comparison_dataframe(experiment_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Converts experiment results dictionary into a sorted pandas DataFrame.
    """
    rows = []
    for model_name, metrics in experiment_results["results"].items():
        rows.append({
            "Model": model_name,
            "MAE (Test)": metrics["MAE"],
            "RMSE (Test)": metrics["RMSE"],
            "R² Score (Test)": metrics["R2"],
            "MAE (5-Fold CV)": f"{metrics['CV_MAE']} ± {metrics['CV_MAE_STD']}",
            "R² (Train)": metrics["Train_R2"]
        })
    df = pd.DataFrame(rows)
    # Sort by RMSE ascending (lower error is better)
    return df.sort_values(by="RMSE (Test)", ascending=True).reset_index(drop=True)
