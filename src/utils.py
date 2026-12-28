"""
Utility functions for Streamlit UI, formatting, styling, and text explanations.
"""

from typing import Dict, Any, Tuple
from .config import GRADE_CATEGORIES, FEATURE_METADATA

def get_grade_classification(grade: float) -> Tuple[str, str, str]:
    """
    Returns (classification_label, color_hex, description) based on the Portuguese
    secondary school 0-20 grading scale.
    """
    if grade < 9.5:
        return "Fail (Reprovado)", "#EF4444", "Grade is below the passing threshold of 10. Student requires academic intervention."
    elif 9.5 <= grade < 13.5:
        return "Sufficient / Satisfactory (Suficiente)", "#F59E0B", "Basic competency achieved; room for improvement."
    elif 13.5 <= grade < 15.5:
        return "Good (Bom)", "#3B82F6", "Solid academic performance with consistent understanding."
    elif 15.5 <= grade < 17.5:
        return "Very Good (Muito Bom)", "#10B981", "High academic attainment; demonstrates strong problem solving."
    else:
        return "Excellent (Excelente)", "#8B5CF6", "Outstanding mastery of mathematics concepts."

def format_metric_delta(val: float, baseline: float, lower_is_better: bool = True) -> str:
    """Formats comparison with baseline."""
    diff = val - baseline
    if lower_is_better:
        return f"{diff:+.2f} ({'Better' if diff < 0 else 'Worse'})"
    else:
        return f"{diff:+.2f} ({'Better' if diff > 0 else 'Worse'})"

CUSTOM_CSS = """
<style>
    /* Global Container Adjustments */
    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 12px;
    }
    .metric-title {
        color: #64748B;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        color: #0F172A;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .metric-subtitle {
        color: #94A3B8;
        font-size: 0.75rem;
    }
    
    /* Result Prediction Card */
    .pred-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        color: white;
        border-radius: 14px;
        padding: 24px;
        box-shadow: 0 10px 25px -5px rgba(0,0,0,0.2);
        margin-top: 15px;
        margin-bottom: 20px;
    }
    
    /* Caution callouts */
    .academic-note {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 4px;
        color: #92400E;
        font-size: 0.9rem;
        margin: 12px 0;
    }
    
    .academic-info {
        background-color: #EFF6FF;
        border-left: 4px solid #2563EB;
        padding: 12px 16px;
        border-radius: 4px;
        color: #1E40AF;
        font-size: 0.9rem;
        margin: 12px 0;
    }
</style>
"""
