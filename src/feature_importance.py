"""
Feature Importance Analysis Module
Extracts MDI (Mean Decrease in Impurity) for tree models and Permutation Importance
for non-tree models (Linear Regression, SVR, KNN).
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from .preprocessing import get_encoded_feature_names

def compute_feature_importance(
    pipeline: Pipeline,
    model_name: str,
    X_sample: pd.DataFrame,
    y_sample: pd.Series,
    top_k: int = 10,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Computes feature importance rankings for any model.
    - Uses model.feature_importances_ for Random Forest, Gradient Boosting, Decision Tree.
    - Uses permutation importance for Linear Regression, KNN, SVR.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = get_encoded_feature_names(preprocessor, X_sample)

    importances = None
    method = ""

    if hasattr(regressor, "feature_importances_"):
        raw_imp = regressor.feature_importances_
        if len(raw_imp) == len(feature_names):
            importances = raw_imp
            method = "Tree Impurity Reduction (Gini/MSE)"
    elif hasattr(regressor, "coef_"):
        raw_imp = np.abs(regressor.coef_)
        if len(raw_imp) == len(feature_names):
            importances = raw_imp
            method = "Standardized Coefficient Magnitude (|β|)"

    # Fallback to permutation importance on raw input columns
    if importances is None:
        perm_res = permutation_importance(
            pipeline, X_sample, y_sample,
            n_repeats=5, random_state=random_state, scoring="neg_mean_absolute_error"
        )
        importances = perm_res.importances_mean
        feature_names = list(X_sample.columns)
        method = "Permutation Importance (MAE Increase)"

    df_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    # Normalize to 0-100% relative scale (use positive sum for permutation importances)
    positive_sum = df_imp["Importance"].clip(lower=0).sum()
    total = df_imp["Importance"].sum()
    denom = positive_sum if positive_sum > 0 else total
    if denom > 0:
        df_imp["Relative Importance (%)"] = (df_imp["Importance"] / denom) * 100.0
    else:
        df_imp["Relative Importance (%)"] = 0.0

    df_imp = df_imp.sort_values(by="Importance", ascending=False).reset_index(drop=True)
    df_imp["Rank"] = range(1, len(df_imp) + 1)
    df_imp["Method"] = method

    return df_imp.head(top_k)

def group_encoded_features(df_imp: pd.DataFrame) -> pd.DataFrame:
    """
    Groups one-hot encoded sub-features back to their original parent column name
    to give a clean high-level view (e.g. 'Mjob' instead of 'Mjob_health', 'Mjob_services').
    """
    grouped: Dict[str, float] = {}
    for _, row in df_imp.iterrows():
        feat = row["Feature"]
        # Remove transformer prefixes like 'num__', 'bin__', 'nom__'
        clean_name = feat.split("__")[-1] if "__" in feat else feat
        # Get base column name before underscore if nominal one-hot
        base_name = clean_name.split("_")[0] if "_" in clean_name else clean_name
        grouped[base_name] = grouped.get(base_name, 0.0) + float(row["Importance"])

    res = pd.DataFrame([
        {"Base Feature": k, "Cumulative Importance": v}
        for k, v in grouped.items()
    ]).sort_values(by="Cumulative Importance", ascending=False).reset_index(drop=True)

    total = res["Cumulative Importance"].sum()
    if total > 0:
        res["Importance (%)"] = (res["Cumulative Importance"] / total) * 100.0
    return res
