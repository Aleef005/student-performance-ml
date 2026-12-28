"""
Interactive Data Visualizations Module using Plotly
Generates all 12 required EDA charts, model comparison charts, feature importance bar charts,
and residual diagnostic plots with consistent professional styling.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Clean theme palette
PRIMARY_COLOR = "#2563EB"   # Modern Royal Blue
SECONDARY_COLOR = "#0D9488" # Teal
ACCENT_COLOR = "#E11D48"    # Rose
NEUTRAL_DARK = "#1E293B"    # Slate
BG_CARD = "#FFFFFF"


def _add_ols_trendline(fig: go.Figure, x, y, color: str, name: str = "OLS Trendline") -> go.Figure:
    """Adds a least-squares linear trendline using NumPy (no statsmodels required)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if valid.sum() >= 2 and np.std(x_arr[valid]) > 0:
        slope, intercept = np.polyfit(x_arr[valid], y_arr[valid], 1)
        xs = np.array([x_arr[valid].min(), x_arr[valid].max()])
        ys = slope * xs + intercept
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", name=name,
                line=dict(color=color, width=2.5),
            )
        )
    return fig

# -------------------------------------------------------------
# EDA Visualizations (All 12 Required Charts)
# -------------------------------------------------------------

def plot_final_grade_distribution(df: pd.DataFrame) -> go.Figure:
    """1. Final grade distribution (G3) with mean and pass threshold lines."""
    g3 = df["G3"]
    mean_val = g3.mean()
    median_val = g3.median()

    fig = px.histogram(
        df, x="G3", nbins=21,
        title="Final Mathematics Grade Distribution (G3)",
        labels={"G3": "Final Mathematics Grade (0–20 Scale)"},
        color_discrete_sequence=[PRIMARY_COLOR],
        opacity=0.85
    )
    fig.add_vline(x=10.0, line_dash="dash", line_color="#E11D48",
                  annotation_text="Pass Threshold (10)", annotation_position="top left")
    fig.add_vline(x=mean_val, line_dash="dot", line_color="#10B981",
                  annotation_text=f"Mean: {mean_val:.2f}", annotation_position="top right")
    fig.add_vline(x=median_val, line_dash="dashdot", line_color="#F59E0B",
                  annotation_text=f"Median: {median_val:.1f}", annotation_position="bottom right")

    fig.update_layout(
        xaxis=dict(range=[-0.5, 20.5], dtick=2),
        yaxis_title="Number of Students",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_studytime_vs_grade(df: pd.DataFrame) -> go.Figure:
    """2. Study time vs final grade."""
    time_map = {
        1: "1: < 2 Hours",
        2: "2: 2–5 Hours",
        3: "3: 5–10 Hours",
        4: "4: > 10 Hours"
    }
    df_temp = df.copy()
    df_temp["Study Time Tier"] = df_temp["studytime"].map(time_map)

    fig = px.box(
        df_temp, x="Study Time Tier", y="G3",
        color="Study Time Tier",
        title="Weekly Study Time vs Final Grade (G3)",
        labels={"G3": "Final Grade (0–20)", "Study Time Tier": "Weekly Study Time"},
        color_discrete_sequence=px.colors.qualitative.Prism,
        points="all"
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_absences_vs_grade(df: pd.DataFrame) -> go.Figure:
    """3. Absences vs final grade."""
    fig = px.scatter(
        df, x="absences", y="G3",
        color="G3",
        title="School Absences vs Final Mathematics Grade (G3)",
        labels={"absences": "Number of Absences", "G3": "Final Grade (G3)"},
        color_continuous_scale="Viridis",
        hover_data=["age", "sex", "failures"]
    )
    _add_ols_trendline(fig, df["absences"], df["G3"], color="#E11D48")
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_failures_vs_grade(df: pd.DataFrame) -> go.Figure:
    """4. Previous failures vs final grade."""
    fail_map = {0: "0 Failures", 1: "1 Failure", 2: "2 Failures", 3: "3+ Failures", 4: "4+ Failures"}
    df_temp = df.copy()
    df_temp["Previous Failures"] = df_temp["failures"].map(fail_map).fillna("4+ Failures")

    fig = px.violin(
        df_temp, x="Previous Failures", y="G3",
        color="Previous Failures",
        box=True, points="all",
        title="Past Class Failures vs Final Grade (G3)",
        labels={"G3": "Final Grade (0–20)", "Previous Failures": "Past Failures"},
        color_discrete_sequence=px.colors.diverging.Spectral
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_age_vs_grade(df: pd.DataFrame) -> go.Figure:
    """5. Age vs final grade."""
    fig = px.box(
        df, x="age", y="G3",
        color="age",
        title="Student Age vs Final Grade (G3)",
        labels={"age": "Age in Years", "G3": "Final Grade (G3)"},
        points="all",
        color_discrete_sequence=px.colors.sequential.Tealgrn
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_family_education_vs_grade(df: pd.DataFrame) -> go.Figure:
    """6. Family education vs final grade."""
    edu_map = {
        0: "0: None",
        1: "1: 4th Grade",
        2: "2: 5th–9th",
        3: "3: Secondary",
        4: "4: Higher"
    }
    df_temp = df.copy()
    df_temp["Mother's Edu"] = df_temp["Medu"].map(edu_map)
    df_temp["Father's Edu"] = df_temp["Fedu"].map(edu_map)

    m_mean = df_temp.groupby("Mother's Edu")["G3"].mean().reset_index()
    f_mean = df_temp.groupby("Father's Edu")["G3"].mean().reset_index()
    m_mean["Parent"] = "Mother (Medu)"
    m_mean.rename(columns={"Mother's Edu": "Education Level"}, inplace=True)
    f_mean["Parent"] = "Father (Fedu)"
    f_mean.rename(columns={"Father's Edu": "Education Level"}, inplace=True)
    combined = pd.concat([m_mean, f_mean], ignore_index=True)

    fig = px.bar(
        combined, x="Education Level", y="G3",
        color="Parent", barmode="group",
        title="Parental Education Level vs Average Final Grade (G3)",
        labels={"G3": "Mean Final Grade", "Education Level": "Education Level"},
        color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR],
        text_auto=".2f"
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_g1_vs_g3(df: pd.DataFrame) -> go.Figure:
    """7. First-period grade (G1) vs final grade (G3)."""
    fig = px.scatter(
        df, x="G1", y="G3",
        title="First-Period Grade (G1) vs Final Grade (G3)",
        labels={"G1": "Period 1 Exam Grade (G1)", "G3": "Final Exam Grade (G3)"},
        color="failures",
        color_continuous_scale="Plasma",
        hover_data=["school", "studytime", "absences"]
    )
    _add_ols_trendline(fig, df["G1"], df["G3"], color="#2563EB")
    # Add identity line
    fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20,
                  line=dict(color="#9CA3AF", dash="dot"))
    fig.update_layout(
        template="plotly_white",
        xaxis=dict(range=[-0.5, 20.5]),
        yaxis=dict(range=[-0.5, 20.5]),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_g2_vs_g3(df: pd.DataFrame) -> go.Figure:
    """8. Second-period grade (G2) vs final grade (G3)."""
    fig = px.scatter(
        df, x="G2", y="G3",
        title="Second-Period Grade (G2) vs Final Grade (G3)",
        labels={"G2": "Period 2 Exam Grade (G2)", "G3": "Final Exam Grade (G3)"},
        color="studytime",
        color_continuous_scale="Viridis",
        hover_data=["school", "failures", "absences"]
    )
    _add_ols_trendline(fig, df["G2"], df["G3"], color="#0D9488")
    fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20,
                  line=dict(color="#9CA3AF", dash="dot"))
    fig.update_layout(
        template="plotly_white",
        xaxis=dict(range=[-0.5, 20.5]),
        yaxis=dict(range=[-0.5, 20.5]),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """9. Correlation heatmap of numerical and ordinal attributes."""
    numeric_cols = [
        "age", "Medu", "Fedu", "traveltime", "studytime",
        "failures", "famrel", "freetime", "goout", "Dalc",
        "Walc", "health", "absences", "G1", "G2", "G3"
    ]
    sub_df = df[[c for c in numeric_cols if c in df.columns]]
    corr = sub_df.corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap (Numerical & Ordinal Features)",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=60, r=40, t=60, b=60),
        xaxis_tickangle=-45
    )
    return fig

def plot_gender_performance(df: pd.DataFrame) -> go.Figure:
    """10. Gender-wise academic performance."""
    df_temp = df.copy()
    df_temp["Gender"] = df_temp["sex"].map({"F": "Female (F)", "M": "Male (M)"})

    fig = px.box(
        df_temp, x="Gender", y="G3",
        color="Gender",
        title="Gender-Wise Final Grade Distribution (G3)",
        labels={"G3": "Final Mathematics Grade (0–20)", "Gender": "Sex"},
        color_discrete_sequence=["#EC4899", "#3B82F6"],
        points="all"
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_address_performance(df: pd.DataFrame) -> go.Figure:
    """11. Urban vs rural student performance."""
    df_temp = df.copy()
    df_temp["Address Type"] = df_temp["address"].map({"U": "Urban (City)", "R": "Rural (Country)"})

    fig = px.box(
        df_temp, x="Address Type", y="G3",
        color="Address Type",
        title="Urban vs Rural Student Academic Performance (G3)",
        labels={"G3": "Final Grade (0–20)", "Address Type": "Address Type"},
        color_discrete_sequence=["#10B981", "#F59E0B"],
        points="all"
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

def plot_school_performance(df: pd.DataFrame) -> go.Figure:
    """12. School-wise academic performance."""
    df_temp = df.copy()
    df_temp["School"] = df_temp["school"].map({
        "GP": "Gabriel Pereira (GP)",
        "MS": "Mousinho da Silveira (MS)"
    })

    fig = px.box(
        df_temp, x="School", y="G3",
        color="School",
        title="School-Wise Academic Performance Comparison (G3)",
        labels={"G3": "Final Grade (0–20)", "School": "School Name"},
        color_discrete_sequence=["#8B5CF6", "#06B6D4"],
        points="all"
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#E11D48", annotation_text="Pass (10)")
    fig.update_layout(template="plotly_white", showlegend=False, margin=dict(l=40, r=40, t=60, b=40))
    return fig

# -------------------------------------------------------------
# Model Comparison & Diagnostic Visualizations
# -------------------------------------------------------------

def plot_model_comparison_metrics(df_comparison: pd.DataFrame) -> go.Figure:
    """Bar chart comparing MAE, RMSE, and R2 across all models with crisp alignment."""
    models = df_comparison["Model"].tolist()
    # Display best model (first row, lowest RMSE) at the top of the horizontal bars
    ordered_models = list(reversed(models))

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            "<b>Mean Absolute Error (MAE)</b><br><sub>Lower is better</sub>",
            "<b>Root Mean Squared Error (RMSE)</b><br><sub>Lower is better</sub>",
            "<b>R² Score</b><br><sub>Higher is better</sub>",
        ),
        shared_yaxes=True,
        horizontal_spacing=0.07,
    )

    def _fmt_bar(v: float) -> str:
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"

    # MAE
    fig.add_trace(
        go.Bar(
            y=models, x=df_comparison["MAE (Test)"],
            orientation="h", name="MAE", marker_color="#3B82F6",
            text=df_comparison["MAE (Test)"].apply(_fmt_bar),
            textposition="outside", cliponaxis=False,
        ),
        row=1, col=1
    )

    # RMSE
    fig.add_trace(
        go.Bar(
            y=models, x=df_comparison["RMSE (Test)"],
            orientation="h", name="RMSE", marker_color="#E11D48",
            text=df_comparison["RMSE (Test)"].apply(_fmt_bar),
            textposition="outside", cliponaxis=False,
        ),
        row=1, col=2
    )

    # R²
    fig.add_trace(
        go.Bar(
            y=models, x=df_comparison["R² Score (Test)"],
            orientation="h", name="R²", marker_color="#10B981",
            text=df_comparison["R² Score (Test)"].apply(lambda v: f"{v:.2f}"),
            textposition="outside", cliponaxis=False,
        ),
        row=1, col=3
    )

    # Pad each x-axis range so outside bar labels never collide with subplot borders
    mae_max = max(float(df_comparison["MAE (Test)"].max()), 1e-6)
    rmse_max = max(float(df_comparison["RMSE (Test)"].max()), 1e-6)
    r2_min = min(float(df_comparison["R² Score (Test)"].min()), 0.0)
    r2_max = max(float(df_comparison["R² Score (Test)"].max()), 0.1)
    r2_span = max(r2_max - r2_min, 0.2)

    fig.update_xaxes(range=[0, mae_max * 1.28], automargin=True, row=1, col=1)
    fig.update_xaxes(range=[0, rmse_max * 1.28], automargin=True, row=1, col=2)
    fig.update_xaxes(
        range=[r2_min - (r2_span * 0.22 if r2_min < 0 else 0.0), r2_max + r2_span * 0.28],
        zeroline=True, zerolinecolor="#94A3B8", zerolinewidth=1.2,
        automargin=True, row=1, col=3
    )
    fig.update_yaxes(
        categoryorder="array", categoryarray=ordered_models,
        automargin=True, row=1, col=1
    )

    # Center and vertically align all three subplot titles on the exact same baseline
    fig.update_annotations(
        font=dict(size=13, color="#0F172A"),
        align="center",
        xanchor="center",
        yanchor="bottom",
        yshift=14,
    )

    fig.update_layout(
        template="plotly_white",
        height=470,
        showlegend=False,
        margin=dict(l=20, r=30, t=92, b=44),
    )
    return fig

def plot_feature_importance_bars(df_imp: pd.DataFrame, title_suffix: str = "") -> go.Figure:
    """Horizontal bar chart showing top features."""
    df_sorted = df_imp.sort_values(by="Importance", ascending=True)

    fig = px.bar(
        df_sorted,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Top Predictive Features {title_suffix}",
        labels={"Importance": "Predictive Importance Score", "Feature": "Feature Name"},
        color="Importance",
        color_continuous_scale="Blues"
    )
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=150, r=40, t=60, b=40)
    )
    return fig

def plot_actual_vs_predicted(
    y_actual: List[float],
    y_pred: List[float],
    model_name: str,
    target_label: str = "Final Grade (G3)",
    fixed_range: Optional[tuple] = (-1, 21),
) -> go.Figure:
    """Scatter plot of Actual vs Predicted values with 45-degree identity line."""
    df_plot = pd.DataFrame({"Actual": y_actual, "Predicted": y_pred})

    fig = px.scatter(
        df_plot, x="Actual", y="Predicted",
        title=f"Actual vs Predicted ({target_label}): {model_name}",
        labels={"Actual": f"Actual {target_label}", "Predicted": f"Predicted {target_label}"},
        opacity=0.8
    )
    _add_ols_trendline(fig, y_actual, y_pred, color="#2563EB", name="OLS Fit")

    all_vals = list(y_actual) + list(y_pred)
    lo = float(min(all_vals)) if all_vals else 0.0
    hi = float(max(all_vals)) if all_vals else 1.0
    span = max(hi - lo, 1e-6)
    line_lo = 0.0 if fixed_range is not None else lo - span * 0.02
    line_hi = 20.0 if fixed_range is not None else hi + span * 0.02

    # Ideal 45-degree line y = x
    fig.add_shape(
        type="line", x0=line_lo, y0=line_lo, x1=line_hi, y1=line_hi,
        line=dict(color="#E11D48", dash="dash", width=2),
        name="Perfect Prediction Line (y=x)"
    )

    if fixed_range is not None:
        axis_cfg = dict(range=list(fixed_range), dtick=2)
    else:
        pad = span * 0.08
        axis_cfg = dict(range=[lo - pad, hi + pad])

    fig.update_layout(
        template="plotly_white",
        xaxis=axis_cfg,
        yaxis=axis_cfg,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_residuals_distribution(
    residuals: List[float],
    model_name: str,
    target_label: str = "G3",
) -> go.Figure:
    """Histogram of prediction residuals with zero line."""
    fig = px.histogram(
        x=residuals, nbins=20,
        title=f"Residual Error Distribution (Actual - Predicted): {model_name}",
        labels={"x": f"Residual Error ({target_label} Actual - {target_label} Predicted)"},
        color_discrete_sequence=["#6366F1"],
        opacity=0.85
    )
    fig.add_vline(x=0.0, line_dash="solid", line_color="#E11D48", line_width=2,
                  annotation_text="Zero Error Line", annotation_position="top right")

    fig.update_layout(
        template="plotly_white",
        yaxis_title="Frequency",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_residuals_vs_predicted(
    y_pred: List[float],
    residuals: List[float],
    model_name: str,
    target_label: str = "G3",
) -> go.Figure:
    """Residuals vs Predicted plot to diagnose heteroscedasticity."""
    df_plot = pd.DataFrame({"Predicted": y_pred, "Residuals": residuals})

    fig = px.scatter(
        df_plot, x="Predicted", y="Residuals",
        title=f"Residuals vs Predicted Values: {model_name}",
        labels={"Predicted": f"Predicted {target_label}", "Residuals": "Residual (Actual - Predicted)"},
        color_discrete_sequence=["#0D9488"],
        opacity=0.8
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#E11D48", line_width=2)

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig
