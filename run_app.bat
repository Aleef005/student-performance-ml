@echo off
echo ==============================================================================
echo Student Academic Performance Prediction Using Machine Learning
echo Undergraduate CSE Academic Project
echo ==============================================================================
echo.

cd /d "%~dp0"

echo [1/3] Checking Python installation...
python --version
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH! Please install Python 3.10+
    pause
    exit /b 1
)

echo.
echo [2/3] Checking and installing required packages (pandas, scikit-learn, streamlit, plotly)...
python -m pip install -r requirements.txt

echo.
echo [3/3] Launching Streamlit Interactive Dashboard...
echo Local URL: http://localhost:8501
python -m streamlit run app.py

pause
