"""
Student Academic Performance Prediction Using Machine Learning
Complete Interactive Streamlit Application
"""

import hashlib
import os
import sys
from pathlib import Path
import json

# Setup paths
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Internal module imports
from src.config import (
    DATASET_PATH,
    DOCS_PATH,
    TARGET_COL,
    GRADE_MIN,
    GRADE_MAX,
    PASSING_GRADE,
    FEATURE_GROUPS,
    FEATURE_METADATA,
    EXPERIMENT_A_EXCLUDE,
    EXPERIMENT_B_EXCLUDE,
    BINARY_FEATURES,
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    NUMERICAL_FEATURES_EXP_A,
    NUMERICAL_FEATURES_EXP_B,
)
from src.data_loader import (
    load_data,
    load_uploaded_csv,
    is_student_schema_compatible,
    get_missing_student_columns,
    get_generic_overview,
    get_dataset_overview,
    get_column_details,
    get_descriptive_stats,
)
from src.preprocessing import (
    detect_outliers_iqr,
    prepare_train_test_data,
    prepare_generic_train_test_data,
    classify_generic_features,
)
from src.models import (
    train_and_evaluate_experiment,
    train_and_evaluate_generic,
    get_comparison_dataframe,
)
from src.feature_importance import (
    compute_feature_importance,
    group_encoded_features,
)
from src.visualizations import (
    plot_final_grade_distribution,
    plot_studytime_vs_grade,
    plot_absences_vs_grade,
    plot_failures_vs_grade,
    plot_age_vs_grade,
    plot_family_education_vs_grade,
    plot_g1_vs_g3,
    plot_g2_vs_g3,
    plot_correlation_heatmap,
    plot_gender_performance,
    plot_address_performance,
    plot_school_performance,
    plot_model_comparison_metrics,
    plot_feature_importance_bars,
    plot_actual_vs_predicted,
    plot_residuals_distribution,
    plot_residuals_vs_predicted,
)
from src.utils import (
    get_grade_classification,
    CUSTOM_CSS,
)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Academic Performance Prediction | ML",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom styling
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Cached Data and Model Training
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading student dataset...")
def get_cached_dataset():
    return load_data()

@st.cache_data(show_spinner="Reading uploaded CSV file...")
def get_cached_uploaded_csv(file_bytes: bytes):
    return load_uploaded_csv(file_bytes)

@st.cache_resource(show_spinner="Training Machine Learning Models for Experiment A (Early Prediction)...")
def get_cached_experiment_a(_df: pd.DataFrame, dataset_id: str):
    return train_and_evaluate_experiment(_df, experiment="A", test_size=0.20, random_state=42)

@st.cache_resource(show_spinner="Training Machine Learning Models for Experiment B (Grade-Based Prediction)...")
def get_cached_experiment_b(_df: pd.DataFrame, dataset_id: str):
    return train_and_evaluate_experiment(_df, experiment="B", test_size=0.20, random_state=42)

@st.cache_resource(show_spinner="Training 6 ML models on your uploaded dataset...")
def get_cached_custom_experiment(
    _df: pd.DataFrame,
    dataset_id: str,
    target_col: str,
    feature_cols: tuple,
    test_size: float,
):
    return train_and_evaluate_generic(
        _df,
        target_col=target_col,
        feature_cols=list(feature_cols),
        test_size=test_size,
        random_state=42,
    )

# -----------------------------------------------------------------------------
# Sidebar Navigation & CSV Upload
# -----------------------------------------------------------------------------
st.sidebar.image(
    "https://img.icons8.com/fluency/96/graduation-cap.png",
    width=70
)
st.sidebar.title("Student ML System")
st.sidebar.caption("Undergraduate CSE Academic Project")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV dataset",
    type=["csv"],
    key="custom_csv_uploader",
    help="Upload ANY CSV file (auto-detects ',' or ';' delimiter). All 8 features—EDA, preprocessing, 6 ML models, feature importance, prediction simulator, and diagnostics—work automatically."
)

# Resolve active dataset (uploaded CSV or built-in UCI student-mat.csv)
active_filename = "student-mat.csv"
detected_sep = ";"
is_custom_upload = False
try:
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        df, detected_sep = get_cached_uploaded_csv(raw_bytes)
        active_filename = uploaded_file.name
        dataset_id = hashlib.md5(raw_bytes).hexdigest()[:12]
        is_custom_upload = True
    else:
        df = get_cached_dataset()
        dataset_id = "default_student_mat"
except Exception as e:
    st.sidebar.error(f"Could not read CSV: {e}")
    df = get_cached_dataset()
    dataset_id = "default_student_mat"

is_student_compatible = is_student_schema_compatible(df)
overview_stats = get_dataset_overview(df) if is_student_compatible else None
generic_stats = get_generic_overview(df)

custom_target_col = None
custom_feature_cols = []
custom_test_size = 0.20

if is_custom_upload:
    if is_student_compatible:
        st.sidebar.success(f"Loaded `{active_filename}` (student schema)")
    else:
        st.sidebar.success(f"Loaded `{active_filename}` (all 8 features enabled)")
        num_choices = generic_stats["numeric_col_names"]
        if num_choices:
            custom_target_col = st.sidebar.selectbox(
                "Target column to predict (numeric)",
                options=num_choices,
                index=len(num_choices) - 1,
                key=f"target_{dataset_id}",
            )
            candidate_features = [c for c in df.columns if c != custom_target_col]
            excluded_cols = st.sidebar.multiselect(
                "Exclude columns (e.g. IDs/names)",
                options=candidate_features,
                default=[],
                key=f"exclude_{dataset_id}_{custom_target_col}",
            )
            custom_feature_cols = [c for c in candidate_features if c not in excluded_cols]
            custom_test_size = st.sidebar.slider(
                "Test split (%)",
                min_value=10, max_value=40, value=20, step=5,
                key=f"split_{dataset_id}",
            ) / 100.0
        else:
            st.sidebar.warning("No numeric target column found for regression training.")

navigation_selection = st.sidebar.radio(
    "Navigation Menu",
    [
        "1. 🏠 Dashboard Overview",
        "2. 🔍 Dataset Explorer",
        "3. 📊 Exploratory Data Analysis (EDA)",
        "4. ⚙️ Data Preprocessing Pipeline",
        "5. 🤖 Model Training & Comparison",
        "6. 🌟 Feature Importance Analysis",
        "7. 🎯 Student Grade Prediction Simulator",
        "8. 📉 Actual vs Predicted Diagnostics",
    ],
    index=0
)

st.sidebar.divider()
sep_label = {";": "semicolon (`;`)", ",": "comma (`,`)", "\t": "tab", "|": "pipe (`|`)"}.get(detected_sep, f"`{detected_sep}`")
if is_student_compatible:
    st.sidebar.markdown(
        f"""
        **Active Dataset:** `{active_filename}`
        - Rows: **{len(df)}** | Columns: **{len(df.columns)}**
        - Delimiter: {sep_label}
        - Target: **G3** (0–20 Math Grade)
        """
    )
else:
    st.sidebar.markdown(
        f"""
        **Active Dataset:** `{active_filename}`
        - Rows: **{len(df)}** | Columns: **{len(df.columns)}**
        - Delimiter: {sep_label}
        - Target: **{custom_target_col or 'None'}**
        """
    )

def load_custom_experiment_or_stop():
    if not custom_target_col:
        st.warning("This CSV has no numeric column to use as a regression target.", title="No numeric target found")
        st.stop()
    if not custom_feature_cols:
        st.warning("Please select at least one feature column (uncheck excluded columns in the sidebar).", title="No feature columns selected")
        st.stop()
    try:
        return get_cached_custom_experiment(
            df, dataset_id, custom_target_col, tuple(custom_feature_cols), custom_test_size
        )
    except Exception as e:
        st.error(f"Could not train models on `{active_filename}`: {e}")
        st.stop()

# -----------------------------------------------------------------------------
# Section 1: Dashboard Overview
# -----------------------------------------------------------------------------
if navigation_selection.startswith("1."):
    st.title("🎓 Student Academic Performance Prediction Using Machine Learning")
    if not is_student_compatible:
        st.info(
            f"All **8 dashboard sections** are active for your uploaded CSV **`{active_filename}`** "
            f"({generic_stats['total_rows']} rows × {generic_stats['total_columns']} columns). "
            f"Current ML target column: **`{custom_target_col or 'None'}`** (change it in the sidebar).",
            title="Custom dataset loaded"
        )
        g1, g2, g3, g4, g5, g6 = st.columns(6)
        g1.metric("Total Rows", f"{generic_stats['total_rows']:,}")
        g2.metric("Total Columns", generic_stats["total_columns"])
        g3.metric("Missing Values", generic_stats["missing_values"])
        if custom_target_col:
            t_s = pd.to_numeric(df[custom_target_col], errors="coerce").dropna()
            g4.metric(f"Avg {custom_target_col}", f"{t_s.mean():.2f}" if len(t_s) else "N/A")
            g5.metric(f"Max {custom_target_col}", f"{t_s.max():.2f}" if len(t_s) else "N/A")
            g6.metric(f"Min {custom_target_col}", f"{t_s.min():.2f}" if len(t_s) else "N/A")
        else:
            g4.metric("Duplicates", generic_stats["duplicate_records"])
            g5.metric("Numeric Cols", generic_stats["numeric_columns"])
            g6.metric("Categorical Cols", generic_stats["categorical_columns"])
        st.divider()
        st.subheader("📋 Quick Preview (First 10 Rows)")
        st.dataframe(df.head(10), width="stretch")
        if generic_stats["numeric_col_names"]:
            default_idx = generic_stats["numeric_col_names"].index(custom_target_col) if custom_target_col in generic_stats["numeric_col_names"] else 0
            sel_col = st.selectbox("Preview distribution of a numeric column", generic_stats["numeric_col_names"], index=default_idx)
            s_vals = pd.to_numeric(df[sel_col], errors="coerce").dropna()
            fig_q = px.histogram(df, x=sel_col, title=f"Distribution of {sel_col}", color_discrete_sequence=["#2563EB"])
            if len(s_vals):
                fig_q.add_vline(x=float(s_vals.mean()), line_dash="dot", line_color="#10B981", annotation_text=f"Mean: {s_vals.mean():.2f}")
                fig_q.add_vline(x=float(s_vals.median()), line_dash="dashdot", line_color="#F59E0B", annotation_text=f"Median: {s_vals.median():.2f}")
            fig_q.update_layout(template="plotly_white")
            st.plotly_chart(fig_q, width="stretch")
    else:
        st.markdown(
            """
            Welcome to the **Student Academic Performance Prediction System**, an end-to-end interactive 
            machine learning platform developed for analyzing student academic behaviors, discovering statistical 
            patterns, training multiple regression algorithms, and predicting final mathematics examination grades (**G3**).
            """
        )

        st.markdown("### 📌 Key Dataset Metrics")
        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5, kpi_col6 = st.columns(6)

        with kpi_col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Total Students</div>
                    <div class="metric-value">{overview_stats['total_students']}</div>
                    <div class="metric-subtitle">Active dataset records</div>
                </div>
                """, unsafe_allow_html=True
            )

        with kpi_col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Features</div>
                    <div class="metric-value">{overview_stats['total_features']}</div>
                    <div class="metric-subtitle">Demographic, social, academic</div>
                </div>
                """, unsafe_allow_html=True
            )

        with kpi_col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Missing Values</div>
                    <div class="metric-value">{overview_stats['missing_values']}</div>
                    <div class="metric-subtitle">{'100% complete dataset' if overview_stats['missing_values'] == 0 else 'Contains missing values'}</div>
                </div>
                """, unsafe_allow_html=True
            )

        with kpi_col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Average Grade</div>
                    <div class="metric-value">{overview_stats['avg_final_grade']}</div>
                    <div class="metric-subtitle">Out of 20 points (Std: {overview_stats['std_final_grade']})</div>
                </div>
                """, unsafe_allow_html=True
            )

        with kpi_col5:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Pass Rate</div>
                    <div class="metric-value">{overview_stats['pass_rate']}%</div>
                    <div class="metric-subtitle">{overview_stats['pass_count']} students >= 10/20</div>
                </div>
                """, unsafe_allow_html=True
            )

        with kpi_col6:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Grade Range</div>
                    <div class="metric-value">{int(overview_stats['min_final_grade'])} – {int(overview_stats['max_final_grade'])}</div>
                    <div class="metric-subtitle">Min: 0 | Max: 20</div>
                </div>
                """, unsafe_allow_html=True
            )

        st.divider()

        st.markdown("### 🎯 Project Objectives & Academic Context")
        obj_col1, obj_col2 = st.columns([3, 2])

        with obj_col1:
            st.markdown(
                """
                In modern educational institutions, early identification of students at risk of underperformance 
                allows teachers, academic counselors, and administrators to deliver timely, personalized pedagogical 
                interventions. 

                This research project tackles this challenge through two distinct experimental paradigms:
                
                1. **Experiment A (Early Academic Performance Prediction):** 
                   Predicts final mathematics achievement using only student demographic backgrounds, study habits, 
                   parental involvement, attendance, and lifestyle factors **before any midterm examinations are taken** 
                   (excluding G1 and G2).
                2. **Experiment B (Grade-Based Performance Prediction):** 
                   Integrates first-period (G1) and second-period (G2) evaluation results to examine how continuous 
                   formative evaluations enhance end-of-term predictive accuracy.
                """
            )

        with obj_col2:
            st.info(
                f"""
                **Academic Project Information**
                - **Active File:** `{active_filename}`
                - **Target Variable:** Final Mathematics Grade (`G3`), 0–20 point scale.
                - **Passing Threshold:** 10.0 points (standard Portuguese grading system).
                - **Zero-Grade Anomaly:** {overview_stats['zero_grade_count']} students ({overview_stats['zero_grade_rate']}%) scored 0.
                - **Evaluation Metrics:** MAE, RMSE, and R² Score.
                """
            )

        st.subheader("📈 Quick Distribution of Final Grades (G3)")
        fig_overview = plot_final_grade_distribution(df)
        st.plotly_chart(fig_overview, width="stretch")

# -----------------------------------------------------------------------------
# Section 2: Dataset Explorer
# -----------------------------------------------------------------------------
elif navigation_selection.startswith("2."):
    st.title("🔍 Dataset Explorer")
    st.markdown(
        """
        Explore the authentic **UCI Student Performance Dataset (`student-mat.csv`)**. 
        You can inspect all 33 columns, filter records dynamically, view descriptive statistics, 
        and consult the comprehensive data dictionary.
        """
    )

    tab_data, tab_dictionary, tab_stats, tab_quality = st.tabs([
        "📋 Interactive Data Table",
        "📖 Feature Dictionary (All 33 Columns)",
        "📊 Descriptive Statistics",
        "🛡️ Data Quality & Integrity"
    ])

    with tab_data:
        st.subheader("Filter and Search Records")
        if is_student_compatible:
            f_col1, f_col2, f_col3, f_col4 = st.columns(4)
            school_opts = sorted(df["school"].dropna().unique().tolist())
            sex_opts = sorted(df["sex"].dropna().unique().tolist())
            age_min, age_max = int(df["age"].min()), int(df["age"].max())
            g3_min, g3_max = int(df["G3"].min()), int(df["G3"].max())
            with f_col1:
                sel_school = st.multiselect("Filter School", options=school_opts, default=school_opts)
            with f_col2:
                sel_sex = st.multiselect("Filter Sex", options=sex_opts, default=sex_opts)
            with f_col3:
                sel_age = st.slider("Filter Age Range", min_value=age_min, max_value=max(age_min + 1, age_max), value=(age_min, age_max))
            with f_col4:
                sel_grade = st.slider("Filter Final Grade (G3)", min_value=g3_min, max_value=max(g3_min + 1, g3_max), value=(g3_min, g3_max))

            filtered_df = df[
                (df["school"].isin(sel_school)) &
                (df["sex"].isin(sel_sex)) &
                (df["age"].between(sel_age[0], sel_age[1])) &
                (df["G3"].between(sel_grade[0], sel_grade[1]))
            ]
        else:
            search_text = st.text_input("Search across all columns", placeholder="Type any value to filter rows...")
            if search_text.strip():
                mask = df.astype(str).apply(lambda col: col.str.contains(search_text.strip(), case=False, na=False)).any(axis=1)
                filtered_df = df[mask]
            else:
                filtered_df = df

        st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** records.")

        view_mode = st.radio("View Mode", ["Full Filtered Table", "First 5 Records (Head)", "Last 5 Records (Tail)"], horizontal=True)
        if view_mode == "First 5 Records (Head)":
            st.dataframe(filtered_df.head(5), width="stretch")
        elif view_mode == "Last 5 Records (Tail)":
            st.dataframe(filtered_df.tail(5), width="stretch")
        else:
            st.dataframe(filtered_df, width="stretch")

        # Download dataset option
        csv_data = df.to_csv(sep=detected_sep, index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download {active_filename}",
            data=csv_data,
            file_name=active_filename,
            mime="text/csv"
        )

    with tab_dictionary:
        if is_student_compatible:
            st.subheader("All 33 Features Recognized and Categorized")
            st.markdown(
                "Every single feature is listed below with its formal categorization, data type, "
                "distinct values, and simple English meaning:"
            )
        else:
            st.subheader(f"Column Summary for `{active_filename}` ({len(df.columns)} columns)")
        col_summary_df = get_column_details(df)
        st.dataframe(col_summary_df, width="stretch", height=500)

        if is_student_compatible:
            for group_name, cols in FEATURE_GROUPS.items():
                with st.expander(f"📁 Group: {group_name} ({len(cols)} features)"):
                    for c in cols:
                        meta = FEATURE_METADATA.get(c, {})
                        st.markdown(f"- **`{c}`** ({meta.get('type', 'N/A')}): {meta.get('description', '')}")

    with tab_stats:
        st.subheader("Numerical Feature Descriptive Statistics")
        desc_df = get_descriptive_stats(df)
        num_format = "{:.2f}" if not df.select_dtypes(include="number").empty else None
        st.dataframe(desc_df.style.format(num_format) if num_format else desc_df, width="stretch")

    with tab_quality:
        st.subheader("Data Cleaning & Quality Diagnostics")
        q_col1, q_col2 = st.columns(2)
        with q_col1:
            st.markdown("#### 1. Missing Value Check")
            null_counts = df.isna().sum()
            total_nulls = null_counts.sum()
            if total_nulls == 0:
                st.success("✅ Clean Dataset: Zero missing (NaN) values detected across all 33 columns.")
            else:
                st.warning(f"Detected {total_nulls} missing values.")

        with q_col2:
            st.markdown("#### 2. Duplicate Records Check")
            dup_count = df.duplicated().sum()
            if dup_count == 0:
                st.success("✅ No Duplicates: Every row represents a unique student entry.")
            else:
                st.warning(f"Detected {dup_count} duplicate rows.")

        if is_student_compatible:
            st.markdown("#### 3. Zero-Grade Anomaly")
            st.markdown(
                f"""
                In Portuguese secondary schools, students who drop out, fail to attend the examination, 
                or receive disciplinary disqualification are assigned a grade of **0**. 
                In this dataset, **{overview_stats['zero_grade_count']} students ({overview_stats['zero_grade_rate']}%)** have `G3 = 0`.
                """
            )
        else:
            st.markdown("#### 3. Missing Values by Column")
            miss_df = pd.DataFrame({
                "Column": df.columns,
                "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
                "Missing %": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
            })
            st.dataframe(miss_df, width="stretch")

# -------------------------------------------------------------
# Section 3: Exploratory Data Analysis (EDA)
# -------------------------------------------------------------
elif navigation_selection.startswith("3."):
    st.title("📊 Exploratory Data Analysis (EDA)")
    if not is_student_compatible:
        st.info(
            f"Custom CSV **`{active_filename}`** loaded — use the interactive chart builder below to explore any columns.",
            title="Custom CSV EDA mode"
        )
        num_cols = generic_stats["numeric_col_names"]
        all_cols = list(df.columns)
        chart_type = st.selectbox(
            "Chart type",
            ["Histogram", "Scatter Plot", "Box Plot", "Correlation Heatmap"]
        )
        if chart_type == "Histogram":
            x_col = st.selectbox("Select column", all_cols)
            fig = px.histogram(df, x=x_col, title=f"Distribution of {x_col}", color_discrete_sequence=["#2563EB"])
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, width="stretch")
        elif chart_type == "Scatter Plot":
            if len(num_cols) < 2:
                st.warning("At least two numeric columns are needed for a scatter plot.")
            else:
                c1, c2 = st.columns(2)
                x_col = c1.selectbox("X-axis", num_cols, index=0)
                y_col = c2.selectbox("Y-axis", num_cols, index=1)
                fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}", color_discrete_sequence=["#2563EB"])
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, width="stretch")
        elif chart_type == "Box Plot":
            if not num_cols:
                st.warning("At least one numeric column is needed for a box plot.")
            else:
                c1, c2 = st.columns(2)
                y_col = c1.selectbox("Numeric column (Y)", num_cols)
                x_col = c2.selectbox("Group by (optional)", ["(None)"] + all_cols)
                fig = px.box(df, x=None if x_col == "(None)" else x_col, y=y_col, title=f"Box Plot of {y_col}")
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, width="stretch")
        else:
            if len(num_cols) < 2:
                st.warning("At least two numeric columns are needed for a correlation heatmap.")
            else:
                corr = df[num_cols].corr().round(2)
                fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, width="stretch")
        st.stop()
    st.markdown(
        """
        Interactive visualizations exploring behavioral, demographic, and academic patterns 
        associated with students' final mathematics grades.
        """
    )
    st.markdown(
        """
        <div class="academic-note">
            <strong>⚠️ Scientific Principle: Correlation Does Not Prove Causation.</strong><br>
            The charts below illustrate empirical associations and statistical correlations within this sample. 
            A strong correlation does not demonstrate that changing a factor will directly cause higher or lower student marks.
        </div>
        """, unsafe_allow_html=True
    )

    eda_choice = st.selectbox(
        "Select EDA Visualization to Inspect:",
        [
            "1. Final Grade Distribution (G3)",
            "2. Study Time vs Final Grade",
            "3. Absences vs Final Grade",
            "4. Previous Failures vs Final Grade",
            "5. Age vs Final Grade",
            "6. Family Education (Medu & Fedu) vs Final Grade",
            "7. First-Period Grade (G1) vs Final Grade (G3)",
            "8. Second-Period Grade (G2) vs Final Grade (G3)",
            "9. Correlation Heatmap",
            "10. Gender-Wise Academic Performance",
            "11. Urban vs Rural Student Performance",
            "12. School-Wise Academic Performance",
        ]
    )

    st.divider()

    if eda_choice.startswith("1."):
        st.subheader("1. Final Mathematics Grade Distribution (G3)")
        fig = plot_final_grade_distribution(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - The final grade ranges from **0 to 20**, with the official passing threshold set at **10**.
            - The majority of passing students form a bell-shaped distribution centered between **10 and 12**.
            - A distinct cluster of **38 students (9.6%)** score exactly **0**, which represents students who 
              either missed the final examination or discontinued the course.
            """
        )

    elif eda_choice.startswith("2."):
        st.subheader("2. Weekly Study Time vs Final Grade")
        fig = plot_studytime_vs_grade(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Weekly study time is categorized into 4 tiers: `< 2 hours`, `2–5 hours`, `5–10 hours`, and `> 10 hours`.
            - Students in higher study-time tiers exhibit higher median grades and fewer failing marks.
            - However, there are individual exceptions, demonstrating that study efficiency and prior background also matter.
            """
        )

    elif eda_choice.startswith("3."):
        st.subheader("3. School Absences vs Final Grade")
        fig = plot_absences_vs_grade(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Absences range from 0 to 93 days, with most students having fewer than 10 absences.
            - While low-to-moderate absences do not necessarily harm grades, chronic absenteeism shows a slight negative 
              trend line. Interestingly, some students with zero absences still scored 0 on the final exam due to exam non-attendance.
            """
        )

    elif eda_choice.startswith("4."):
        st.subheader("4. Previous Class Failures vs Final Grade")
        fig = plot_failures_vs_grade(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Past academic failures show one of the strongest negative relationships with final performance.
            - Students with **0 past failures** achieve an average grade around **11.2**, whereas students with 
              **2 or more failures** achieve an average grade below **7.0**.
            """
        )

    elif eda_choice.startswith("5."):
        st.subheader("5. Student Age vs Final Grade")
        fig = plot_age_vs_grade(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Most students in the dataset are between 15 and 18 years old.
            - Older students (19–22 years old) tend to have repeated previous academic grades, resulting in a slight 
              downward trend in average mathematics performance.
            """
        )

    elif eda_choice.startswith("6."):
        st.subheader("6. Parental Education Level vs Final Grade")
        fig = plot_family_education_vs_grade(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Mother's education (`Medu`) and Father's education (`Fedu`) are measured on a 0 to 4 scale.
            - Students whose parents have higher education (level 4) achieve an average grade of over **11.5**, 
              compared to below **9.0** for students whose parents had no formal schooling (level 0).
            """
        )

    elif eda_choice.startswith("7."):
        st.subheader("7. First-Period Grade (G1) vs Final Grade (G3)")
        fig = plot_g1_vs_g3(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - A strong positive linear correlation (**r ≈ 0.80**) exists between first-period marks (G1) and final marks (G3).
            - Students who succeed in the first term almost invariably carry that momentum into the final grade.
            """
        )

    elif eda_choice.startswith("8."):
        st.subheader("8. Second-Period Grade (G2) vs Final Grade (G3)")
        fig = plot_g2_vs_g3(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - The second-period grade (G2) exhibits an even higher linear correlation (**r ≈ 0.90**) with the final grade (G3).
            - This explains why models in **Experiment B** achieve significantly higher accuracy than those in **Experiment A**.
            """
        )

    elif eda_choice.startswith("9."):
        st.subheader("9. Correlation Heatmap")
        fig = plot_correlation_heatmap(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - This heatmap shows the Pearson correlation coefficient between all numerical attributes.
            - Red cells represent positive correlations; blue cells represent negative correlations.
            - Notice that `G1` and `G2` have the strongest positive correlation with `G3`, while `failures` has 
              the strongest negative correlation.
            """
        )

    elif eda_choice.startswith("10."):
        st.subheader("10. Gender-Wise Academic Performance")
        fig = plot_gender_performance(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Both male and female students exhibit similar overall distributions and median scores.
            - Male students have a slightly higher mean score in mathematics in this specific school cohort, 
              though the difference is modest and individual variation is high.
            """
        )

    elif eda_choice.startswith("11."):
        st.subheader("11. Urban vs Rural Student Performance")
        fig = plot_address_performance(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Students residing in urban areas (`U`) have slightly higher average final grades than rural students (`R`).
            - Rural students frequently report longer travel times and lower home internet access, which are 
              contributing contextual factors.
            """
        )

    elif eda_choice.startswith("12."):
        st.subheader("12. School-Wise Academic Performance")
        fig = plot_school_performance(df)
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            """
            **Explanation in Simple English:**
            - Students from Gabriel Pereira (`GP`) represent the majority of records and have a higher median 
              grade than Mousinho da Silveira (`MS`).
            """
        )

# -------------------------------------------------------------
# Section 4: Data Preprocessing Pipeline
# -------------------------------------------------------------
elif navigation_selection.startswith("4."):
    st.title("⚙️ Data Preprocessing Pipeline")
    if not is_student_compatible:
        st.info(
            f"Showing automated leak-free preprocessing pipeline for **`{active_filename}`** "
            f"(target: **`{custom_target_col or 'None'}`**).",
            title="Custom dataset preprocessing"
        )
        st.markdown("### 📋 Preprocessing Architecture")
        st.markdown(
            f"""
            ```mermaid
            flowchart LR
                Raw[Raw CSV: {active_filename}] --> Split[Train/Test Split: {int((1-custom_test_size)*100)}/{int(custom_test_size*100)}]
                Split --> Train[X_train & y_train]
                Split --> Test[X_test & y_test]
                Train --> Fit[Fit Imputers + Encoders + Scaler ONLY on X_train]
                Fit --> TransTrain[Transform X_train]
                Fit --> TransTest[Transform X_test without refitting]
                TransTrain --> Models[Train 6 ML Regressors]
                TransTest --> Eval[Evaluate MAE, RMSE & R²]
            ```
            """
        )
        if custom_feature_cols:
            fg = classify_generic_features(df, custom_feature_cols)
            pc1, pc2, pc3 = st.columns(3)
            with pc1:
                st.markdown(f"#### 🔢 Numerical ({len(fg['numeric'])})")
                st.write(", ".join(f"`{c}`" for c in fg["numeric"]) or "*None*")
                st.caption("Median imputation + StandardScaler (fitted on train only).")
            with pc2:
                st.markdown(f"#### 🔲 Binary ({len(fg['binary'])})")
                st.write(", ".join(f"`{c}`" for c in fg["binary"]) or "*None*")
                st.caption("Most-frequent imputation + OneHotEncoder(drop='if_binary').")
            with pc3:
                st.markdown(f"#### 🏷️ Categorical ({len(fg['nominal'])})")
                st.write(", ".join(f"`{c}`" for c in fg["nominal"]) or "*None*")
                st.caption("Most-frequent imputation + OneHotEncoder(handle_unknown='ignore').")

        m_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
            "Missing %": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        })
        st.subheader("1. Missing Values & Column Types")
        st.dataframe(m_df, width="stretch")
        st.caption(f"Duplicate rows detected: **{generic_stats['duplicate_records']}**")

        num_cols = generic_stats["numeric_col_names"]
        st.subheader("2. Outlier Investigation (IQR Method)")
        if num_cols:
            iqr_summary = detect_outliers_iqr(df, cols=num_cols)
            iqr_rows = [{
                "Feature": col,
                "Q1 (25th)": v["Q1"],
                "Q3 (75th)": v["Q3"],
                "IQR": v["IQR"],
                "Lower Bound": v["lower_bound"],
                "Upper Bound": v["upper_bound"],
                "Outlier Count": v["outlier_count"],
                "Outlier %": f"{v['outlier_percentage']}%",
                "Sample Outlier Values": str(v["outlier_values"][:5]),
            } for col, v in iqr_summary.items()]
            st.dataframe(pd.DataFrame(iqr_rows), width="stretch")
        else:
            st.info("No numeric columns detected for IQR outlier calculation.")
        st.stop()
    st.markdown(
        """
        A robust machine learning pipeline requires rigorous data preprocessing to ensure valid statistical 
        learning and **prevent data leakage**.
        """
    )

    st.markdown("### 📋 Preprocessing Architecture")
    st.markdown(
        """
        ```mermaid
        flowchart LR
            Raw[Raw Dataset: student-mat.csv] --> Split[Reproducible Train/Test Split: 80/20]
            Split --> Train[X_train & y_train]
            Split --> Test[X_test & y_test]
            Train --> Fit[Fit Preprocessor: Scaler + Encoders ONLY on X_train]
            Fit --> TransTrain[Transform X_train]
            Fit --> TransTest[Transform X_test without refitting]
            TransTrain --> Models[Train ML Regressors]
            TransTest --> Eval[Evaluate Generalization Metrics]
        ```
        """
    )

    st.divider()

    st.markdown("### 1. Feature Type Classification & Encoding Strategy")
    enc_col1, enc_col2, enc_col3 = st.columns(3)

    with enc_col1:
        st.markdown("#### 🔲 Binary Categorical")
        st.markdown(
            """
            Features with exactly two classes:
            - `school`, `sex`, `address`, `famsize`, `Pstatus`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`.
            - **Handling:** One-Hot Encoded with `drop='first'` to avoid multicollinearity.
            """
        )

    with enc_col2:
        st.markdown("#### 🏷️ Nominal Multi-Class")
        st.markdown(
            """
            Categories without inherent order:
            - `Mjob`, `Fjob` (5 classes)
            - `reason` (4 classes)
            - `guardian` (3 classes)
            - **Handling:** One-Hot Encoded with `handle_unknown='ignore'`.
            """
        )

    with enc_col3:
        st.markdown("#### 📏 Ordinal & Numerical")
        st.markdown(
            """
            Features with natural ordered magnitude:
            - Ordinal: `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`.
            - Continuous: `age`, `absences` (plus `G1`, `G2` in Exp B).
            - **Handling:** Standardized via `StandardScaler(mean=0, std=1)`.
            """
        )

    st.divider()

    st.markdown("### 2. Outlier Investigation (IQR Method)")
    st.markdown(
        """
        Outliers were investigated using the Interquartile Range (**IQR**) formula:
        $$\\text{IQR} = Q_3 - Q_1$$
        $$\\text{Lower Bound} = Q_1 - 1.5 \\times \\text{IQR}, \\quad \\text{Upper Bound} = Q_3 + 1.5 \\times \\text{IQR}$$
        """
    )
    iqr_summary = detect_outliers_iqr(df)
    iqr_rows = []
    for col, v in iqr_summary.items():
        iqr_rows.append({
            "Feature": col,
            "Q1 (25th)": v["Q1"],
            "Q3 (75th)": v["Q3"],
            "IQR": v["IQR"],
            "Lower Bound": v["lower_bound"],
            "Upper Bound": v["upper_bound"],
            "Outlier Count": v["outlier_count"],
            "Outlier %": f"{v['outlier_percentage']}%",
            "Sample Outlier Values": str(v["outlier_values"][:5])
        })
    st.dataframe(pd.DataFrame(iqr_rows), width="stretch")
    st.caption("Note: Outliers were retained rather than deleted because extreme absences and zero grades are genuine educational events.")

    st.divider()

    st.markdown("### 3. Strict Prevention of Data Leakage")
    st.info(
        """
        **Methodological Rigor:** 
        To guarantee that test evaluation reflects true generalization, all statistical transformers 
        (`StandardScaler` means/variances and `OneHotEncoder` category dictionaries) are fitted **strictly 
        on the training split (80%)**. The test split (20%) is transformed using the pre-fitted parameters 
        inside Scikit-learn `Pipeline` objects.
        """
    )

# -------------------------------------------------------------
# Section 5: Model Training & Model Comparison
# -------------------------------------------------------------
elif navigation_selection.startswith("5."):
    st.title("🤖 Model Training & Comparison")
    if not is_student_compatible:
        exp_data = load_custom_experiment_or_stop()
        df_comparison = get_comparison_dataframe(exp_data)
        st.markdown(
            f"Trained all **6 regression algorithms** + Mean Baseline on **`{active_filename}`** "
            f"(target: **`{exp_data['target_col']}`**, **{len(exp_data['feature_cols'])}** features, "
            f"**{exp_data['X_train_shape'][0]}** train / **{exp_data['X_test_shape'][0]}** test rows, "
            f"**{exp_data['cv_folds']}-fold CV**)."
        )
        if exp_data["dropped_target_rows"] > 0:
            st.caption(f"Note: Dropped {exp_data['dropped_target_rows']} row(s) with missing or non-numeric `{exp_data['target_col']}` values.")

        st.markdown("### 📊 Performance Comparison Table")
        st.dataframe(df_comparison, width="stretch")

        st.markdown("### 📈 Visual Comparison: MAE, RMSE, and R²")
        st.plotly_chart(plot_model_comparison_metrics(df_comparison), width="stretch")

        best_row = df_comparison.iloc[0]
        st.success(
            f"**Best model on `{active_filename}`:** `{best_row['Model']}` "
            f"(MAE = {best_row['MAE (Test)']:.3f}, RMSE = {best_row['RMSE (Test)']:.3f}, R² = {best_row['R² Score (Test)']:.3f})"
        )
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.markdown("#### 1. MAE (Mean Absolute Error)\nAverage absolute error in target units. **Lower is better.**")
        m2.markdown("#### 2. RMSE (Root Mean Squared Error)\nPenalizes larger mistakes more heavily. **Lower is better.**")
        m3.markdown("#### 3. R² Score\nVariance explained vs predicting the mean. **Higher is better (1.0 is perfect).**")
        st.stop()
    st.markdown(
        """
        Train and evaluate all **6 Machine Learning Regression Algorithms** plus a baseline mean predictor 
        across the two academic experiments.
        """
    )

    exp_choice = st.radio(
        "Select Experiment to Inspect:",
        [
            "Experiment A: Early Academic Performance Prediction (Without G1 & G2)",
            "Experiment B: Grade-Based Prediction (With G1 & G2)"
        ],
        horizontal=True
    )
    is_exp_a = "Experiment A" in exp_choice

    with st.spinner("Retrieving model results..."):
        exp_data = get_cached_experiment_a(df, dataset_id) if is_exp_a else get_cached_experiment_b(df, dataset_id)
        df_comparison = get_comparison_dataframe(exp_data)

    st.markdown("### 📊 Performance Comparison Table")
    st.dataframe(df_comparison, width="stretch")

    st.markdown("### 📈 Visual Comparison: MAE, RMSE, and R²")
    fig_metrics = plot_model_comparison_metrics(df_comparison)
    st.plotly_chart(fig_metrics, width="stretch")

    st.divider()

    st.markdown("### 📖 Understanding Evaluation Metrics in Simple English")
    m_col1, m_col2, m_col3 = st.columns(3)

    with m_col1:
        st.markdown("#### 1. Mean Absolute Error (MAE)")
        st.markdown(
            """
            $$\\text{MAE} = \\frac{1}{n} \\sum_{i=1}^{n} |y_i - \\hat{y}_i|$$
            - **Meaning:** Average absolute difference between the predicted grade and the actual grade.
            - **Unit:** In actual grade points (0–20 scale).
            - **Lower is better.** An MAE of 1.4 means predictions are on average within 1.4 marks of truth.
            """
        )

    with m_col2:
        st.markdown("#### 2. Root Mean Squared Error (RMSE)")
        st.markdown(
            """
            $$\\text{RMSE} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^{n} (y_i - \\hat{y}_i)^2}$$
            - **Meaning:** Square root of the average squared errors.
            - **Characteristics:** Penalizes larger mistakes much more severely than small ones.
            - **Lower is better.**
            """
        )

    with m_col3:
        st.markdown("#### 3. R² Score (Coefficient of Determination)")
        st.markdown(
            """
            $$R^2 = 1 - \\frac{\\sum (y_i - \\hat{y}_i)^2}{\\sum (y_i - \\bar{y})^2}$$
            - **Meaning:** Percentage of grade variance explained by the model compared to the baseline mean.
            - **Scale:** 1.0 is perfect prediction; 0.0 is equivalent to just guessing the average.
            - **Higher is better.**
            """
        )

    st.divider()

    st.markdown("### 💡 Comparative Findings Between Experiment A and B")
    if is_exp_a:
        st.markdown(
            """
            - **In Experiment A (Early Prediction without G1 & G2):** 
              The models attempt to forecast final exam results using only student socio-demographics, lifestyle, 
              study habits, and past failures. The R² score is modest (around **0.15 to 0.25**). 
              This proves that while socio-demographic indicators provide early formative warning signals, 
              they cannot deterministically pinpoint exact final examination marks without actual coursework results.
            """
        )
    else:
        st.markdown(
            """
            - **In Experiment B (With G1 & G2):** 
              The R² score surges dramatically to over **0.80 to 0.85**, and MAE drops below **1.5 grade points**!
              Linear Regression and Gradient Boosting perform exceptionally well here because midterm exam marks 
              are direct empirical measurements of subject mastery.
            """
        )

# -------------------------------------------------------------
# Section 6: Feature Importance Analysis
# -------------------------------------------------------------
elif navigation_selection.startswith("6."):
    st.title("🌟 Feature Importance Analysis")
    if not is_student_compatible:
        exp_data = load_custom_experiment_or_stop()
        st.markdown(
            f"Top predictive features for **`{active_filename}`** (target: **`{exp_data['target_col']}`**), "
            "evaluated on the held-out test split."
        )
        st.markdown(
            """
            <div class="academic-note">
                <strong>⚠️ Predictive Importance ≠ Causation</strong><br>
                High importance means the model relied on that feature to reduce prediction error—not that changing it directly causes the target to change.
            </div>
            """, unsafe_allow_html=True
        )
        fi_model = st.selectbox(
            "Select Model:",
            [
                "Random Forest Regressor",
                "Gradient Boosting Regressor",
                "Decision Tree Regressor",
                "Linear Regression",
                "Support Vector Regression (SVR)",
                "K-Nearest Neighbors",
            ],
            key=f"fi_model_{dataset_id}",
        )
        pipeline = exp_data["fitted_pipelines"][fi_model]
        _, X_sample, _, y_sample, _, _ = prepare_generic_train_test_data(
            df,
            target_col=exp_data["target_col"],
            feature_cols=exp_data["feature_cols"],
            test_size=custom_test_size,
            random_state=42,
        )
        df_imp = compute_feature_importance(pipeline, fi_model, X_sample, y_sample, top_k=10)
        st.subheader(f"Top 10 Important Features for {fi_model}")
        st.plotly_chart(plot_feature_importance_bars(df_imp, f"({fi_model})"), width="stretch")
        st.dataframe(df_imp[["Rank", "Feature", "Relative Importance (%)", "Method"]], width="stretch")
        st.subheader("🔍 Grouped Feature Importance (Original Columns)")
        st.dataframe(group_encoded_features(df_imp).head(10), width="stretch")
        st.stop()
    st.markdown(
        """
        Understand which student attributes provide the highest predictive signal in the trained models.
        """
    )
    st.markdown(
        """
        <div class="academic-note">
            <strong>⚠️ Educational Principle: Predictive Importance ≠ Direct Causality</strong><br>
            A high feature importance ranking means the algorithm found that feature valuable for reducing 
            prediction errors across students. It does <em>not</em> imply that directly altering that single 
            feature will cause a proportionate percentage change in a student's grade.
        </div>
        """, unsafe_allow_html=True
    )

    fi_col1, fi_col2 = st.columns(2)
    with fi_col1:
        fi_exp = st.selectbox(
            "Select Experiment:",
            ["Experiment A: Early Prediction (Without G1/G2)", "Experiment B: Grade-Based (With G1/G2)"]
        )
    with fi_col2:
        fi_model = st.selectbox(
            "Select Model:",
            [
                "Random Forest Regressor",
                "Gradient Boosting Regressor",
                "Decision Tree Regressor",
                "Linear Regression",
                "Support Vector Regression (SVR)",
                "K-Nearest Neighbors",
            ]
        )

    is_exp_a = "Experiment A" in fi_exp
    exp_key = "A" if is_exp_a else "B"
    exp_data = get_cached_experiment_a(df, dataset_id) if is_exp_a else get_cached_experiment_b(df, dataset_id)
    pipeline = exp_data["fitted_pipelines"].get(fi_model)

    if pipeline is not None:
        _, X_sample, _, y_sample = prepare_train_test_data(
            df, experiment=exp_key, test_size=0.20, random_state=42
        )

        df_imp = compute_feature_importance(pipeline, fi_model, X_sample, y_sample, top_k=10)

        st.subheader(f"Top 10 Important Features for {fi_model} ({fi_exp.split(':')[0]})")
        fig_imp = plot_feature_importance_bars(df_imp, f"({fi_model})")
        st.plotly_chart(fig_imp, width="stretch")

        st.markdown("### 📋 Detailed Feature Importance Rankings")
        st.dataframe(df_imp[["Rank", "Feature", "Relative Importance (%)", "Method"]], width="stretch")

        st.markdown("### 🔍 Grouped Feature Importance (Parent Attributes)")
        df_grouped = group_encoded_features(df_imp)
        st.dataframe(df_grouped.head(8), width="stretch")

        st.markdown(
            f"""
            **Explanation in Simple English for {fi_model}:**
            - In **Experiment A**, the most influential predictive features are typically **`failures`** (past academic setbacks), 
              **`absences`**, **`Medu`** (mother's education level), and **`age`**.
            - In **Experiment B**, **`G2`** (period 2 exam) and **`G1`** (period 1 exam) overwhelmingly account for over **70–80%** 
              of total model predictive weight, demonstrating that recent academic performance is the single best predictor of final success.
            """
        )

# -------------------------------------------------------------
# Section 7: Student Grade Prediction Simulator
# -------------------------------------------------------------
elif navigation_selection.startswith("7."):
    st.title("🎯 Prediction Simulator" if not is_student_compatible else "🎯 Student Grade Prediction Simulator")
    if not is_student_compatible:
        exp_data = load_custom_experiment_or_stop()
        target_name = exp_data["target_col"]
        fg = exp_data["feature_groups"]
        model_list = [
            "Gradient Boosting Regressor",
            "Random Forest Regressor",
            "Linear Regression",
            "Decision Tree Regressor",
            "Support Vector Regression (SVR)",
            "K-Nearest Neighbors",
        ]
        chosen_model_name = st.selectbox("Choose Machine Learning Algorithm:", model_list, key=f"pred_model_{dataset_id}")
        fitted_pipe = exp_data["fitted_pipelines"][chosen_model_name]
        model_mae = exp_data["results"][chosen_model_name]["MAE"]
        t_min, t_max = exp_data["target_min"], exp_data["target_max"]

        st.markdown(f"Enter feature values matching **`{active_filename}`** to predict **`{target_name}`**.")
        with st.form("custom_prediction_form"):
            input_values = {}
            feat_cols = exp_data["feature_cols"]
            cols_per_row = 3
            for i in range(0, len(feat_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for col_widget, fname in zip(row_cols, feat_cols[i:i + cols_per_row]):
                    with col_widget:
                        if fname in fg["numeric"]:
                            s_num = pd.to_numeric(df[fname], errors="coerce").dropna()
                            med_val = float(s_num.median()) if len(s_num) else 0.0
                            input_values[fname] = st.number_input(
                                fname,
                                value=round(med_val, 3),
                                key=f"inp_{dataset_id}_{fname}",
                            )
                        else:
                            opts = sorted(df[fname].dropna().astype(str).unique().tolist())
                            if not opts:
                                opts = [""]
                            input_values[fname] = st.selectbox(
                                fname,
                                options=opts,
                                key=f"inp_{dataset_id}_{fname}",
                            )
            submitted = st.form_submit_button(f"🚀 Predict {target_name}", width="stretch")

        if submitted:
            input_df = pd.DataFrame([input_values], columns=exp_data["feature_cols"])
            pred_val = float(fitted_pipe.predict(input_df)[0])
            st.markdown(
                f"""
                <div class="pred-card">
                    <h3 style="color: #93C5FD; margin-top: 0;">Predicted {target_name}</h3>
                    <div style="font-size: 3rem; font-weight: 800; color: #FFFFFF;">
                        {pred_val:,.3f}
                    </div>
                    <div style="font-size: 0.9rem; color: #CBD5E1; margin-top: 8px;">
                        Dataset range observed: <strong>{t_min:,.2f} – {t_max:,.2f}</strong>
                    </div>
                    <div style="font-size: 0.85rem; color: #94A3B8; margin-top: 10px;">
                        Algorithm: <strong>{chosen_model_name}</strong> |
                        Expected Error Margin (Test MAE): <strong>±{model_mae:,.3f}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if pred_val < t_min or pred_val > t_max:
                st.warning(f"Note: The predicted value ({pred_val:,.3f}) lies outside the observed `{target_name}` range ({t_min:,.2f}–{t_max:,.2f}).")
            st.caption("Disclaimer: Predictions are statistical estimates based on historical patterns and are not guaranteed results.")
        st.stop()
    st.markdown(
        """
        Interactive tool for academic advisors, educators, and students. 
        Enter student demographic, family, lifestyle, and academic habits to simulate their predicted final Mathematics grade (**G3**).
        """
    )

    pred_exp = st.selectbox(
        "Choose Prediction Experiment:",
        [
            "Experiment A: Early Prediction (Without Midterm Exams G1 & G2)",
            "Experiment B: Grade-Based Prediction (With Midterm Exams G1 & G2)"
        ]
    )
    is_exp_a = "Experiment A" in pred_exp

    model_list = [
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
        "Linear Regression",
        "Decision Tree Regressor",
        "Support Vector Regression (SVR)",
        "K-Nearest Neighbors"
    ]
    chosen_model_name = st.selectbox("Choose Machine Learning Algorithm:", model_list)

    exp_data = get_cached_experiment_a(df, dataset_id) if is_exp_a else get_cached_experiment_b(df, dataset_id)
    fitted_pipe = exp_data["fitted_pipelines"][chosen_model_name]
    model_mae = exp_data["results"][chosen_model_name]["MAE"]

    st.divider()

    st.subheader("📝 Enter Student Information")

    with st.form("student_prediction_form"):
        # Section A: Student Information
        st.markdown("#### A. Student Demographics")
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        with s_col1:
            inp_school = st.selectbox("School", options=["GP", "MS"], format_func=lambda x: "Gabriel Pereira (GP)" if x=="GP" else "Mousinho da Silveira (MS)")
            inp_sex = st.selectbox("Sex", options=["F", "M"], format_func=lambda x: "Female (F)" if x=="F" else "Male (M)")
        with s_col2:
            inp_age = st.slider("Age (Years)", min_value=15, max_value=22, value=17)
            inp_address = st.selectbox("Address", options=["U", "R"], format_func=lambda x: "Urban (U)" if x=="U" else "Rural (R)")
        with s_col3:
            inp_famsize = st.selectbox("Family Size", options=["GT3", "LE3"], format_func=lambda x: "> 3 Members (GT3)" if x=="GT3" else "≤ 3 Members (LE3)")
            inp_pstatus = st.selectbox("Parent Cohabitation", options=["T", "A"], format_func=lambda x: "Living Together (T)" if x=="T" else "Apart / Separated (A)")
        with s_col4:
            inp_reason = st.selectbox("Reason for School", options=["course", "reputation", "home", "other"])
            inp_guardian = st.selectbox("Guardian", options=["mother", "father", "other"])

        # Section B: Family Background
        st.markdown("#### B. Family Background")
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            inp_medu = st.selectbox("Mother's Education (Medu)", options=[0, 1, 2, 3, 4], index=2,
                                    format_func=lambda x: FEATURE_METADATA["Medu"]["options"][x])
            inp_mjob = st.selectbox("Mother's Job (Mjob)", options=["teacher", "health", "services", "at_home", "other"], index=4)
        with f_col2:
            inp_fedu = st.selectbox("Father's Education (Fedu)", options=[0, 1, 2, 3, 4], index=2,
                                    format_func=lambda x: FEATURE_METADATA["Fedu"]["options"][x])
            inp_fjob = st.selectbox("Father's Job (Fjob)", options=["teacher", "health", "services", "at_home", "other"], index=4)
        with f_col3:
            inp_famrel = st.slider("Family Relationship Quality (1-5)", min_value=1, max_value=5, value=4)
            inp_traveltime = st.slider("Commute Travel Time (1-4)", min_value=1, max_value=4, value=1)
        with f_col4:
            inp_famsup = st.selectbox("Family Educational Support", options=["yes", "no"], index=1)
            inp_schoolsup = st.selectbox("School Support / Extra Classes", options=["no", "yes"], index=0)

        # Section C: Academic Habits
        st.markdown("#### C. Academic Information & Study Habits")
        a_col1, a_col2, a_col3, a_col4 = st.columns(4)
        with a_col1:
            inp_studytime = st.slider("Weekly Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)", min_value=1, max_value=4, value=2)
            inp_failures = st.slider("Past Class Failures (0 to 4)", min_value=0, max_value=4, value=0)
        with a_col2:
            inp_paid = st.selectbox("Extra Paid Math Classes", options=["no", "yes"], index=0)
            inp_higher = st.selectbox("Desire for Higher Education", options=["yes", "no"], index=0)
        with a_col3:
            inp_absences = st.slider("School Absences (0 to 93 days)", min_value=0, max_value=93, value=4)
            inp_activities = st.selectbox("Extra-Curricular Activities", options=["yes", "no"], index=1)
        with a_col4:
            inp_nursery = st.selectbox("Attended Nursery School", options=["yes", "no"], index=0)
            inp_internet = st.selectbox("Internet Access at Home", options=["yes", "no"], index=0)

        # Section D: Lifestyle and Health
        st.markdown("#### D. Lifestyle & Social Activities")
        l_col1, l_col2, l_col3, l_col4 = st.columns(4)
        with l_col1:
            inp_freetime = st.slider("Free Time After School (1-5)", min_value=1, max_value=5, value=3)
            inp_goout = st.slider("Going Out with Friends (1-5)", min_value=1, max_value=5, value=3)
        with l_col2:
            inp_dalc = st.slider("Weekday Alcohol (1: Very Low - 5: High)", min_value=1, max_value=5, value=1)
            inp_walc = st.slider("Weekend Alcohol (1: Very Low - 5: High)", min_value=1, max_value=5, value=1)
        with l_col3:
            inp_health = st.slider("Current Health Status (1: Bad - 5: Good)", min_value=1, max_value=5, value=4)
            inp_romantic = st.selectbox("In a Romantic Relationship", options=["no", "yes"], index=0)
        with l_col4:
            st.write("")

        # Section E: Midterm Grades (Only if Experiment B)
        if not is_exp_a:
            st.markdown("#### E. Examination Grades (G1 & G2)")
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                inp_g1 = st.slider("Period 1 Exam Grade (G1: 0–20)", min_value=0, max_value=20, value=11)
            with g_col2:
                inp_g2 = st.slider("Period 2 Exam Grade (G2: 0–20)", min_value=0, max_value=20, value=11)

        submitted = st.form_submit_button("🚀 Predict Final Mathematics Grade", width="stretch")

    if submitted:
        input_dict = {
            "school": inp_school,
            "sex": inp_sex,
            "age": inp_age,
            "address": inp_address,
            "famsize": inp_famsize,
            "Pstatus": inp_pstatus,
            "Medu": inp_medu,
            "Fedu": inp_fedu,
            "Mjob": inp_mjob,
            "Fjob": inp_fjob,
            "reason": inp_reason,
            "guardian": inp_guardian,
            "traveltime": inp_traveltime,
            "studytime": inp_studytime,
            "failures": inp_failures,
            "schoolsup": inp_schoolsup,
            "famsup": inp_famsup,
            "paid": inp_paid,
            "activities": inp_activities,
            "nursery": inp_nursery,
            "higher": inp_higher,
            "internet": inp_internet,
            "romantic": inp_romantic,
            "famrel": inp_famrel,
            "freetime": inp_freetime,
            "goout": inp_goout,
            "Dalc": inp_dalc,
            "Walc": inp_walc,
            "health": inp_health,
            "absences": inp_absences,
        }

        if not is_exp_a:
            input_dict["G1"] = inp_g1
            input_dict["G2"] = inp_g2

        # Convert to single-row dataframe
        input_df = pd.DataFrame([input_dict])

        # Generate prediction
        raw_pred = float(fitted_pipe.predict(input_df)[0])
        clamped_pred = max(GRADE_MIN, min(GRADE_MAX, raw_pred))
        clamped_note = ""
        if raw_pred < 0:
            clamped_note = f"(Raw model output was {raw_pred:.2f}; bounded to 0.0 minimum)"
        elif raw_pred > 20:
            clamped_note = f"(Raw model output was {raw_pred:.2f}; bounded to 20.0 maximum)"

        label, color, desc = get_grade_classification(clamped_pred)

        st.markdown(
            f"""
            <div class="pred-card">
                <h3 style="color: #93C5FD; margin-top: 0;">Predicted Mathematics Grade (G3)</h3>
                <div style="font-size: 3.2rem; font-weight: 800; color: #FFFFFF;">
                    {clamped_pred:.2f} <span style="font-size: 1.5rem; color: #94A3B8;">/ 20.0</span>
                </div>
                <div style="font-size: 1.2rem; font-weight: 600; color: {color}; margin-top: 6px;">
                    Academic Standing: {label}
                </div>
                <p style="color: #CBD5E1; margin-top: 8px; font-size: 0.95rem;">
                    {desc} {clamped_note}
                </p>
                <div style="font-size: 0.85rem; color: #94A3B8; margin-top: 12px;">
                    Algorithm: <strong>{chosen_model_name}</strong> | 
                    Expected Error Margin (Test MAE): <strong>±{model_mae:.2f} points</strong>
                </div>
            </div>
            """, unsafe_allow_html=True
        )

        st.progress(clamped_pred / 20.0)

        # Contextual insights
        st.subheader("💡 Key Academic Profile Drivers")
        ins_col1, ins_col2 = st.columns(2)
        with ins_col1:
            st.markdown("##### 🟢 Favorable Indicators")
            positives = []
            if inp_studytime >= 3:
                positives.append("High weekly study investment (≥ 5 hours/week).")
            if inp_failures == 0:
                positives.append("Clean academic record (0 past course failures).")
            if inp_higher == "yes":
                positives.append("Strong internal motivation to pursue university higher education.")
            if inp_medu >= 3:
                positives.append("High maternal education supporting academic encouragement.")
            if not is_exp_a and inp_g2 >= 12:
                positives.append(f"Strong second-period exam performance (G2 = {inp_g2}/20).")
            if not positives:
                positives.append("Steady baseline attendance.")
            for p in positives:
                st.markdown(f"- {p}")

        with ins_col2:
            st.markdown("##### 🟡 Areas for Attention / Risk Factors")
            risks = []
            if inp_failures > 0:
                risks.append(f"History of {inp_failures} past academic failures (strong negative risk factor).")
            if inp_absences > 12:
                risks.append(f"High number of school absences ({inp_absences} classes missed).")
            if inp_studytime == 1:
                risks.append("Low weekly study time (< 2 hours/week).")
            if inp_dalc >= 3 or inp_walc >= 4:
                risks.append("Elevated alcohol consumption patterns affecting study focus.")
            if not is_exp_a and inp_g2 < 10:
                risks.append(f"Low second-period exam grade (G2 = {inp_g2}/20) requires immediate tutoring.")
            if not risks:
                risks.append("No major academic risk factors detected.")
            for r in risks:
                st.markdown(f"- {r}")

        st.caption("Disclaimer: This tool offers formative data-driven predictions. Individual learning trajectories can always improve with dedication and academic mentorship.")

# -------------------------------------------------------------
# Section 8: Actual vs Predicted Diagnostics
# -------------------------------------------------------------
elif navigation_selection.startswith("8."):
    st.title("📉 Actual vs Predicted Diagnostics")
    if not is_student_compatible:
        exp_data = load_custom_experiment_or_stop()
        target_name = exp_data["target_col"]
        model_options = [
            "Gradient Boosting Regressor",
            "Random Forest Regressor",
            "Linear Regression",
            "Decision Tree Regressor",
            "Support Vector Regression (SVR)",
            "K-Nearest Neighbors",
        ]
        diag_model = st.selectbox("Choose Model for Residual Analysis:", model_options, key=f"diag_model_{dataset_id}")
        m_info = exp_data["results"][diag_model]
        y_test = exp_data["y_test"]
        y_test_pred = m_info["y_test_pred"]
        residuals = m_info["residuals"]

        st.markdown(f"### Performance Summary: {diag_model} (`{active_filename}` → `{target_name}`)")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("MAE (Test Error)", f"{m_info['MAE']:.3f}")
        d2.metric("RMSE (Test)", f"{m_info['RMSE']:.3f}")
        d3.metric("R² Score", f"{m_info['R2']:.3f}")
        d4.metric(f"{exp_data['cv_folds']}-Fold CV MAE", f"{m_info['CV_MAE']:.3f}")

        st.divider()
        st.subheader("1. Actual vs Predicted Scatter Plot")
        st.plotly_chart(
            plot_actual_vs_predicted(y_test, y_test_pred, diag_model, target_label=target_name, fixed_range=None),
            width="stretch",
        )
        dc1, dc2 = st.columns(2)
        with dc1:
            st.subheader("2. Residual Error Distribution")
            st.plotly_chart(
                plot_residuals_distribution(residuals, diag_model, target_label=target_name),
                width="stretch",
            )
        with dc2:
            st.subheader("3. Residuals vs Predicted Values")
            st.plotly_chart(
                plot_residuals_vs_predicted(y_test_pred, residuals, diag_model, target_label=target_name),
                width="stretch",
            )
        st.caption("Points close to the dashed y = x line and residuals centered symmetrically around 0 indicate accurate, unbiased predictions.")
        st.stop()
    st.markdown(
        """
        Evaluate model prediction accuracy and inspect residual error distributions across test students.
        """
    )

    diag_exp = st.selectbox(
        "Choose Experiment for Diagnostics:",
        ["Experiment A: Early Prediction (Without G1/G2)", "Experiment B: Grade-Based (With G1/G2)"]
    )
    is_exp_a = "Experiment A" in diag_exp

    model_options = [
        "Linear Regression",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
        "Decision Tree Regressor",
        "Support Vector Regression (SVR)",
        "K-Nearest Neighbors"
    ]
    diag_model = st.selectbox("Choose Model for Residual Analysis:", model_options)

    exp_data = get_cached_experiment_a(df, dataset_id) if is_exp_a else get_cached_experiment_b(df, dataset_id)
    m_info = exp_data["results"][diag_model]
    y_test = exp_data["y_test"]
    y_test_pred = m_info["y_test_pred"]
    residuals = m_info["residuals"]

    st.markdown(f"### Performance Summary: {diag_model}")
    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
    d_col1.metric("MAE (Test Error)", f"{m_info['MAE']:.2f}")
    d_col2.metric("RMSE (Test)", f"{m_info['RMSE']:.2f}")
    d_col3.metric("R² Score", f"{m_info['R2']:.3f}")
    d_col4.metric("5-Fold CV MAE", f"{m_info['CV_MAE']:.2f}")

    st.divider()

    st.subheader("1. Actual vs Predicted Scatter Plot")
    fig_act_pred = plot_actual_vs_predicted(y_test, y_test_pred, diag_model)
    st.plotly_chart(fig_act_pred, width="stretch")

    d_chart1, d_chart2 = st.columns(2)
    with d_chart1:
        st.subheader("2. Residual Error Distribution")
        fig_res_dist = plot_residuals_distribution(residuals, diag_model)
        st.plotly_chart(fig_res_dist, width="stretch")

    with d_chart2:
        st.subheader("3. Residuals vs Predicted Values")
        fig_res_pred = plot_residuals_vs_predicted(y_test_pred, residuals, diag_model)
        st.plotly_chart(fig_res_pred, width="stretch")

    st.markdown("### 🔍 Model Diagnostic Findings & Error Analysis")
    st.markdown(
        """
        - **Symmetry of Residuals:** For passing students (G3 ≥ 10), residual errors are clustered tightly around 0, 
          indicating unbiased predictions.
        - **The Zero-Grade Dropout Anomaly:** The largest residuals occur for students whose actual grade was **0**. 
          Because these students often had decent attendance or homework marks before abandoning the final exam, 
          pure regression models predict a score between 6 and 10, producing an error of +6 to +10 on those specific rows.
        - **Heteroscedasticity:** Residual spread is relatively uniform across passing grades, confirming good stability.
        """
    )

# -------------------------------------------------------------
# Footer
# -------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #94A3B8; font-size: 0.85rem;'>"
    "Student Academic Performance Prediction System | CSE Undergraduate Machine Learning Project<br>"
    "Developed with Python, Pandas, Scikit-learn, Plotly & Streamlit"
    "</div>",
    unsafe_allow_html=True
)
