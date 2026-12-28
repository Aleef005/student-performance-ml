"""
Configuration and Metadata for Student Academic Performance Prediction Project
Preserves exact UCI dataset column names and feature definitions.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "student-mat.csv"
DOCS_PATH = DATA_DIR / "student.txt"
MODELS_DIR = BASE_DIR / "saved_models"

# Target Variable
TARGET_COL = "G3"

# Grade Scale
GRADE_MIN = 0.0
GRADE_MAX = 20.0
PASSING_GRADE = 10.0

# Portuguese Secondary Education Grading Scale
GRADE_CATEGORIES = {
    "Fail": (0.0, 9.49),
    "Sufficient / Satisfactory": (9.5, 13.49),
    "Good": (13.5, 15.49),
    "Very Good": (15.5, 17.49),
    "Excellent": (17.5, 20.0),
}

# All 33 Columns Categorized
FEATURE_GROUPS = {
    "Student Information": [
        "school", "sex", "age", "address", "famsize", "Pstatus"
    ],
    "Family Background": [
        "Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel"
    ],
    "Academic Information": [
        "studytime", "failures", "schoolsup", "famsup", "paid",
        "higher", "G1", "G2", "G3"
    ],
    "Lifestyle and Activities": [
        "activities", "nursery", "freetime", "goout",
        "Dalc", "Walc", "health", "romantic"
    ],
    "Other Information": [
        "reason", "traveltime", "internet", "absences"
    ]
}

# Experiment Feature Sets
EXPERIMENT_A_EXCLUDE = ["G1", "G2", "G3"]  # Early prediction (without exam scores)
EXPERIMENT_B_EXCLUDE = ["G3"]              # Grade-based prediction (with G1 & G2)

# Column Categorizations for ML Preprocessing
BINARY_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic"
]

NOMINAL_FEATURES = [
    "Mjob", "Fjob", "reason", "guardian"
]

ORDINAL_FEATURES = [
    "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health"
]

NUMERICAL_FEATURES_EXP_A = ["age", "absences"]
NUMERICAL_FEATURES_EXP_B = ["age", "absences", "G1", "G2"]

# Feature Descriptions and Value Meanings
FEATURE_METADATA = {
    "school": {
        "group": "Student Information",
        "type": "Categorical (Binary)",
        "description": "Student's secondary school",
        "options": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
        "default": "GP"
    },
    "sex": {
        "group": "Student Information",
        "type": "Categorical (Binary)",
        "description": "Student's sex",
        "options": {"F": "Female", "M": "Male"},
        "default": "F"
    },
    "age": {
        "group": "Student Information",
        "type": "Numerical (Discrete)",
        "description": "Student's age in years (15 to 22)",
        "min": 15, "max": 22, "default": 17
    },
    "address": {
        "group": "Student Information",
        "type": "Categorical (Binary)",
        "description": "Home address zone",
        "options": {"U": "Urban", "R": "Rural"},
        "default": "U"
    },
    "famsize": {
        "group": "Student Information",
        "type": "Categorical (Binary)",
        "description": "Family household size",
        "options": {"LE3": "Less or equal to 3 members", "GT3": "Greater than 3 members"},
        "default": "GT3"
    },
    "Pstatus": {
        "group": "Student Information",
        "type": "Categorical (Binary)",
        "description": "Parental cohabitation status",
        "options": {"T": "Living together", "A": "Living apart / separated"},
        "default": "T"
    },
    "Medu": {
        "group": "Family Background",
        "type": "Ordinal",
        "description": "Mother's highest educational attainment",
        "options": {
            0: "0 - None / No education",
            1: "1 - Primary education (4th grade)",
            2: "2 - 5th to 9th grade",
            3: "3 - Secondary education",
            4: "4 - Higher education"
        },
        "min": 0, "max": 4, "default": 2
    },
    "Fedu": {
        "group": "Family Background",
        "type": "Ordinal",
        "description": "Father's highest educational attainment",
        "options": {
            0: "0 - None / No education",
            1: "1 - Primary education (4th grade)",
            2: "2 - 5th to 9th grade",
            3: "3 - Secondary education",
            4: "4 - Higher education"
        },
        "min": 0, "max": 4, "default": 2
    },
    "Mjob": {
        "group": "Family Background",
        "type": "Nominal",
        "description": "Mother's employment sector",
        "options": {
            "teacher": "Teacher / Education",
            "health": "Health care related",
            "services": "Civil services / Administrative",
            "at_home": "At home / Homemaker",
            "other": "Other"
        },
        "default": "other"
    },
    "Fjob": {
        "group": "Family Background",
        "type": "Nominal",
        "description": "Father's employment sector",
        "options": {
            "teacher": "Teacher / Education",
            "health": "Health care related",
            "services": "Civil services / Administrative",
            "at_home": "At home / Homemaker",
            "other": "Other"
        },
        "default": "other"
    },
    "reason": {
        "group": "Other Information",
        "type": "Nominal",
        "description": "Primary reason for choosing this school",
        "options": {
            "home": "Close to home",
            "reputation": "School reputation",
            "course": "Course preference",
            "other": "Other"
        },
        "default": "course"
    },
    "guardian": {
        "group": "Family Background",
        "type": "Nominal",
        "description": "Student's legal guardian",
        "options": {
            "mother": "Mother",
            "father": "Father",
            "other": "Other (relative/guardian)"
        },
        "default": "mother"
    },
    "traveltime": {
        "group": "Other Information",
        "type": "Ordinal",
        "description": "Daily home-to-school travel commute time",
        "options": {
            1: "1 - Under 15 minutes",
            2: "2 - 15 to 30 minutes",
            3: "3 - 30 minutes to 1 hour",
            4: "4 - Over 1 hour"
        },
        "min": 1, "max": 4, "default": 1
    },
    "studytime": {
        "group": "Academic Information",
        "type": "Ordinal",
        "description": "Weekly individual study time outside class",
        "options": {
            1: "1 - Under 2 hours",
            2: "2 - 2 to 5 hours",
            3: "3 - 5 to 10 hours",
            4: "4 - Over 10 hours"
        },
        "min": 1, "max": 4, "default": 2
    },
    "failures": {
        "group": "Academic Information",
        "type": "Ordinal / Count",
        "description": "Number of previous academic class failures",
        "options": {
            0: "0 past failures",
            1: "1 past failure",
            2: "2 past failures",
            3: "3 past failures",
            4: "4+ past failures"
        },
        "min": 0, "max": 4, "default": 0
    },
    "schoolsup": {
        "group": "Academic Information",
        "type": "Categorical (Binary)",
        "description": "Extra educational support from school",
        "options": {"yes": "Yes", "no": "No"},
        "default": "no"
    },
    "famsup": {
        "group": "Academic Information",
        "type": "Categorical (Binary)",
        "description": "Family educational tutoring or support",
        "options": {"yes": "Yes", "no": "No"},
        "default": "no"
    },
    "paid": {
        "group": "Academic Information",
        "type": "Categorical (Binary)",
        "description": "Extra paid tutoring classes in Mathematics",
        "options": {"yes": "Yes", "no": "No"},
        "default": "no"
    },
    "activities": {
        "group": "Lifestyle and Activities",
        "type": "Categorical (Binary)",
        "description": "Participation in extra-curricular activities",
        "options": {"yes": "Yes", "no": "No"},
        "default": "no"
    },
    "nursery": {
        "group": "Lifestyle and Activities",
        "type": "Categorical (Binary)",
        "description": "Attended nursery preschool in early childhood",
        "options": {"yes": "Yes", "no": "No"},
        "default": "yes"
    },
    "higher": {
        "group": "Academic Information",
        "type": "Categorical (Binary)",
        "description": "Desire and motivation to pursue higher education",
        "options": {"yes": "Yes", "no": "No"},
        "default": "yes"
    },
    "internet": {
        "group": "Other Information",
        "type": "Categorical (Binary)",
        "description": "Internet accessibility at home",
        "options": {"yes": "Yes", "no": "No"},
        "default": "yes"
    },
    "romantic": {
        "group": "Lifestyle and Activities",
        "type": "Categorical (Binary)",
        "description": "Involved in a romantic relationship",
        "options": {"yes": "Yes", "no": "No"},
        "default": "no"
    },
    "famrel": {
        "group": "Family Background",
        "type": "Ordinal",
        "description": "Quality of family relationships",
        "options": {
            1: "1 - Very bad",
            2: "2 - Bad",
            3: "3 - Average",
            4: "4 - Good",
            5: "5 - Excellent"
        },
        "min": 1, "max": 5, "default": 4
    },
    "freetime": {
        "group": "Lifestyle and Activities",
        "type": "Ordinal",
        "description": "Free time after school",
        "options": {
            1: "1 - Very low",
            2: "2 - Low",
            3: "3 - Moderate",
            4: "4 - High",
            5: "5 - Very high"
        },
        "min": 1, "max": 5, "default": 3
    },
    "goout": {
        "group": "Lifestyle and Activities",
        "type": "Ordinal",
        "description": "Frequency of going out with friends",
        "options": {
            1: "1 - Very low",
            2: "2 - Low",
            3: "3 - Moderate",
            4: "4 - High",
            5: "5 - Very high"
        },
        "min": 1, "max": 5, "default": 3
    },
    "Dalc": {
        "group": "Lifestyle and Activities",
        "type": "Ordinal",
        "description": "Workday (weekday) alcohol consumption",
        "options": {
            1: "1 - Very low",
            2: "2 - Low",
            3: "3 - Moderate",
            4: "4 - High",
            5: "5 - Very high"
        },
        "min": 1, "max": 5, "default": 1
    },
    "Walc": {
        "group": "Lifestyle and Activities",
        "type": "Ordinal",
        "description": "Weekend alcohol consumption",
        "options": {
            1: "1 - Very low",
            2: "2 - Low",
            3: "3 - Moderate",
            4: "4 - High",
            5: "5 - Very high"
        },
        "min": 1, "max": 5, "default": 1
    },
    "health": {
        "group": "Lifestyle and Activities",
        "type": "Ordinal",
        "description": "Self-reported current health status",
        "options": {
            1: "1 - Very bad",
            2: "2 - Bad",
            3: "3 - Moderate",
            4: "4 - Good",
            5: "5 - Very good"
        },
        "min": 1, "max": 5, "default": 4
    },
    "absences": {
        "group": "Other Information",
        "type": "Numerical (Count)",
        "description": "Number of school absences across academic terms (0 to 93)",
        "min": 0, "max": 93, "default": 4
    },
    "G1": {
        "group": "Academic Information",
        "type": "Numerical (Grade)",
        "description": "First-period examination grade in Mathematics (0 to 20)",
        "min": 0, "max": 20, "default": 11
    },
    "G2": {
        "group": "Academic Information",
        "type": "Numerical (Grade)",
        "description": "Second-period examination grade in Mathematics (0 to 20)",
        "min": 0, "max": 20, "default": 11
    },
    "G3": {
        "group": "Academic Information",
        "type": "Numerical (Grade, Target)",
        "description": "Final Mathematics grade (target variable, 0 to 20)",
        "min": 0, "max": 20, "default": 11
    }
}
