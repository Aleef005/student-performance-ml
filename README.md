# Student Academic Performance Prediction Using Machine Learning

An end-to-end, interactive machine learning application designed for analyzing secondary school student academic data, exploring behavioral and demographic patterns, training and benchmarking six regression algorithms, and predicting students' final mathematics examination grades (**G3**).

---

## 📌 Project Overview

In secondary and higher education, identifying students at risk of underperformance early allows educators and counselors to deliver timely, targeted academic support. This project implements a comprehensive machine learning system using the authentic **UCI Student Performance Dataset (`student-mat.csv`)**.

### Key Highlights
- **100% Authentic UCI Dataset:** Analyzes 395 students across 33 socio-demographic, lifestyle, and academic features with **zero synthetic data**.
- **Dual Experimental Framework:**
  - **Experiment A (Early Academic Prediction):** Forecasts final mathematics grades without using midterm exams (`G1` and `G2`).
  - **Experiment B (Grade-Based Prediction):** Incorporates midterm examination results (`G1` and `G2`) to examine how continuous assessment improves predictive accuracy.
- **6 Machine Learning Algorithms + Baseline:** Evaluates and compares Ordinary Least Squares Linear Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Regression (SVR), and Gradient Boosting Regressor against a Mean Dummy Regressor.
- **Strict Data Leakage Prevention:** Preprocessing transformers (`StandardScaler`, `OneHotEncoder`) are fitted exclusively on training splits (80%) inside Scikit-learn `Pipeline` objects.
- **Dual Web Frontends:**
  - **Vercel-Ready Web App (`api/index.py` + `public/`):** FastAPI serverless backend + responsive HTML/CSS/Plotly.js dashboard (supports Light & Dark mode) designed for free deployment on Vercel.
  - **Local Streamlit Dashboard (`app.py`):** Full 9-section Streamlit interface preserved for local academic demos or Streamlit Community Cloud.

---

## 🗂️ Project Directory Structure

```text
student_performance_ml/
│
├── api/
│   └── index.py                     # FastAPI backend for Vercel serverless deployment
│
├── public/
│   ├── index.html                   # Responsive 9-section dashboard UI
│   ├── styles.css                   # Clean light/dark theme styling
│   └── app.js                       # Interactive Plotly.js charts & API client
│
├── saved_models/
│   ├── experiment_A_pipelines.pkl   # Pre-trained scikit-learn pipelines (Exp A)
│   ├── experiment_B_pipelines.pkl   # Pre-trained scikit-learn pipelines (Exp B)
│   ├── experiment_A_metrics.json    # Actual test & 5-fold CV metrics (Exp A)
│   ├── experiment_B_metrics.json    # Actual test & 5-fold CV metrics (Exp B)
│   └── feature_importance.json      # Precomputed top-10 feature importances
│
├── data/
│   ├── student-mat.csv              # Authentic UCI dataset (395 records, 33 columns)
│   └── student.txt                  # Original UCI attribute documentation
│
├── src/
│   ├── __init__.py                  # Python package marker
│   ├── config.py                    # Metadata, categories, and feature definitions
│   ├── data_loader.py               # Data loading, validation, and summary metrics
│   ├── preprocessing.py             # ColumnTransformer, train-test split, IQR outliers
│   ├── models.py                    # 6 ML regressors, pipeline assembly, training & CV
│   ├── feature_importance.py        # MDI tree, coefficient & permutation importances
│   ├── visualizations.py            # Plotly charts for Streamlit app
│   └── utils.py                     # Formatting helpers, CSS styles, grade classifications
│
├── vercel.json                      # Vercel routing config (/api/* → FastAPI)
├── .vercelignore                    # Excludes Streamlit/local files from Vercel bundle
├── .gitignore                       # Tracks data/ and saved_models/ for deployment
├── app.py                           # Original 9-tab Streamlit dashboard
├── train_models.py                  # Trains & exports .pkl and .json artifacts
├── standalone_engine.py             # Pure-Python zero-dependency ML engine
├── verify_project.py                # Automated 6-step test and verification suite
├── run_app.bat                      # 1-Click Windows launcher (Streamlit)
├── requirements.txt                 # Slim dependencies for Vercel (FastAPI + ML)
├── requirements-streamlit.txt       # Full dependencies for local Streamlit app
└── README.md                        # Complete project documentation and viva guide
```

---

## 📊 Dataset Information & Feature Dictionary

The dataset `student-mat.csv` originates from the research of **Paulo Cortez and Alice Silva (2008)** at the University of Minho, Portugal. It includes **395 students** and **33 attributes**:

### A. Student Information
1. `school` – Student's secondary school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira).
2. `sex` – Student's sex (`F` = Female, `M` = Male).
3. `age` – Student's age in years (15 to 22).
4. `address` – Home address zone (`U` = Urban, `R` = Rural).
5. `famsize` – Household family size (`LE3` = $\le 3$ members, `GT3` = $> 3$ members).
6. `Pstatus` – Parents' cohabitation status (`T` = Living together, `A` = Living apart/separated).

### B. Family Background
7. `Medu` – Mother's education level (`0` = None, `1` = Primary 4th grade, `2` = 5th–9th grade, `3` = Secondary, `4` = Higher education).
8. `Fedu` – Father's education level (`0` = None, `1` = Primary 4th grade, `2` = 5th–9th grade, `3` = Secondary, `4` = Higher education).
9. `Mjob` – Mother's occupation (`teacher`, `health`, `services`, `at_home`, `other`).
10. `Fjob` – Father's occupation (`teacher`, `health`, `services`, `at_home`, `other`).
11. `guardian` – Student's legal guardian (`mother`, `father`, `other`).
12. `famrel` – Quality of family relationships (1 = Very bad to 5 = Excellent).

### C. Academic Information & Study Habits
13. `studytime` – Weekly study hours outside class (`1` = $<2$h, `2` = 2–5h, `3` = 5–10h, `4` = $>10$h).
14. `failures` – Number of past academic class failures ($0$ to $4$).
15. `schoolsup` – Extra educational support from school (`yes` or `no`).
16. `famsup` – Family educational tutoring/support (`yes` or `no`).
17. `paid` – Extra paid tutoring classes in Mathematics (`yes` or `no`).
18. `higher` – Aspiration and motivation to pursue higher education (`yes` or `no`).
19. `G1` – First-period mathematics examination grade (0 to 20).
20. `G2` – Second-period mathematics examination grade (0 to 20).
21. `G3` – **Final mathematics examination grade** (0 to 20, **Target Output**).

### D. Lifestyle, Health & Social Activities
22. `activities` – Participation in extra-curricular activities (`yes` or `no`).
23. `nursery` – Attended nursery/preschool in early childhood (`yes` or `no`).
24. `freetime` – Free time after school (1 = Very low to 5 = Very high).
25. `goout` – Frequency of going out with friends (1 = Very low to 5 = Very high).
26. `Dalc` – Workday (weekday) alcohol consumption (1 = Very low to 5 = Very high).
27. `Walc` – Weekend alcohol consumption (1 = Very low to 5 = Very high).
28. `health` – Self-reported current health status (1 = Very bad to 5 = Very good).
29. `romantic` – Involved in a romantic relationship (`yes` or `no`).

### E. Other Factors
30. `reason` – Primary reason for school selection (`home`, `reputation`, `course`, `other`).
31. `traveltime` – Commute travel time (`1` = $<15$ min, `2` = 15–30 min, `3` = 30 min–1h, `4` = $>1$h).
32. `internet` – Internet access at home (`yes` or `no`).
33. `absences` – Total number of school absences throughout the academic year (0 to 93).

---

## 🚀 Quickstart, Local Run & Cloud Deployment

### Option 1: Deploy to Streamlit Community Cloud (Recommended & Free)
1. **Push this project to a GitHub repository:**
   ```powershell
   cd C:\Users\hasna\.gemini\antigravity\scratch\student_performance_ml
   git init
   git add .
   git commit -m "Student Academic Performance Prediction ML app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   Make sure `app.py`, `requirements.txt`, `src/`, and `data/student-mat.csv` are pushed.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app → Deploy a public app from GitHub** (or **Yup, I have an app**).
4. Choose your repository, set branch to `main`, and set **Main file path** to `app.py`.
5. Click **Deploy!** You'll get a public URL like `https://<your-app>.streamlit.app`.

*(Tip: `requirements.txt` is already configured for Streamlit Community Cloud. All OLS trendlines use NumPy directly, so `statsmodels` is not required.)*

### Option 2: Run the Streamlit Dashboard Locally
```powershell
cd C:\Users\hasna\.gemini\antigravity\scratch\student_performance_ml
pip install -r requirements.txt
streamlit run app.py
```
*(Or double-click `run_app.bat`. Opens at `http://localhost:8501`.)*

### Option 3: Optional Vercel Deployment (FastAPI + Plotly.js)
Streamlit cannot run directly on Vercel because Vercel uses stateless serverless functions. This repo also includes an optional FastAPI + HTML/Plotly.js version (`api/index.py` + `public/`) with slim dependencies in `requirements-vercel.txt`. To deploy that on Vercel, replace `requirements.txt` with `requirements-vercel.txt` before pushing.

### Run Automated Verification Suite
```powershell
python verify_project.py
```

---

## 🔬 Experimental Framework

### Experiment A: Early Academic Performance Prediction
- **Objective:** Evaluate whether student demographic background, family educational support, study habits, lifestyle, and attendance can predict final grades **before any examination takes place**.
- **Input Features (30 columns):** All features excluding `G1`, `G2`, and `G3`.
- **Finding:** Achieves test $R^2 \approx 0.15 - 0.25$ and $\text{MAE} \approx 3.2$ grade points. Demonstrates that while background indicators provide early formative warning signals, they cannot replace actual assessment results.

### Experiment B: Grade-Based Prediction
- **Objective:** Quantify how mid-term continuous assessments (`G1` and `G2`) enhance end-of-year predictive accuracy.
- **Input Features (32 columns):** All features including `G1` and `G2`, excluding `G3`.
- **Finding:** Test $R^2$ surges to over **$0.80 - 0.85$**, and $\text{MAE}$ drops below **$1.4$ grade points**. First and second-period grades provide the strongest predictive signals.

---

## 🤖 Machine Learning Algorithms Benchmarked

| # | Algorithm | Implementation | Primary Characteristics |
|---|---|---|---|
| **0** | **Baseline Regressor** | `DummyRegressor(strategy='mean')` | Predicts training set mean grade ($\approx 10.42$). Sets the benchmark ($R^2 = 0.0$). |
| **1** | **Linear Regression** | `LinearRegression()` | Ordinary Least Squares linear relationship. Fast, interpretable, and highly effective in Exp B. |
| **2** | **Decision Tree** | `DecisionTreeRegressor()` | Non-linear hierarchical splits based on variance reduction (MSE). |
| **3** | **Random Forest** | `RandomForestRegressor()` | Ensemble of 150 bagged decision trees with random feature subsets. Prevents overfitting. |
| **4** | **K-Nearest Neighbors** | `KNeighborsRegressor(k=7)` | Distance-weighted average of $k=7$ nearest neighbors in standardized Euclidean space. |
| **5** | **Support Vector Regressor** | `SVR(kernel='rbf')` | Maximizes margin within an $\epsilon$-insensitive tube using non-linear radial basis functions. |
| **6** | **Gradient Boosting** | `GradientBoostingRegressor()` | Sequentially trains shallow trees that fit the negative gradient (residuals) of previous models. |

---

## 📏 Model Evaluation Metrics Explained

1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
   - Measures the average magnitude of absolute prediction errors on the 0–20 scale.
   - An MAE of 1.4 means that, on average, predictions deviate by 1.4 marks from actual grades.

2. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   - Penalizes larger individual mistakes more severely because errors are squared before averaging.

3. **Coefficient of Determination ($R^2$ Score):**
   $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$
   - Quantifies the proportion of variance in final grades explained by the model compared to predicting the dataset mean.

---

## 🌟 Feature Importance Insights

1. **Mean Decrease in Impurity (MDI):** For tree models (Random Forest, Gradient Boosting), importance reflects how much each feature split reduced variance across all trees.
2. **Permutation Importance:** For Linear Regression and SVR, features are randomly shuffled on test data to measure the resulting degradation in MAE.
3. **Core Finding:**
   - In **Experiment A**, top predictive drivers are `failures` (past academic setbacks), `absences`, `Medu` (mother's education level), and `age`.
   - In **Experiment B**, `G2` and `G1` account for over **75%** of model predictive weight.

> **⚠️ Crucial Educational Caveat:** Feature importance indicates statistical association within this sample, **not direct causality**. Altering a feature does not guarantee an immediate change in student performance.

---

## 🎤 CSE Undergraduate Viva Voce Q&A Cheat Sheet

**Q1: Why is G3 the target variable and not G1 or G2?**  
*Answer:* In the Portuguese secondary school curriculum, G1 (period 1) and G2 (period 2) are midterm assessments, while G3 is the final end-of-year examination grade determining overall pass or fail status.

**Q2: What is data leakage and how did you prevent it?**  
*Answer:* Data leakage occurs when information from outside the training dataset is inadvertently used to fit the model. We prevented it by performing the 80/20 train-test split first. All encoders and scalers inside our `ColumnTransformer` were fitted strictly on `X_train` and merely transformed `X_test`.

**Q3: Why are there 38 students with a grade of 0 in G3?**  
*Answer:* In Portuguese schools, students who drop out, skip the final exam, or face disciplinary actions receive a mark of 0. This creates a zero-inflated anomaly that continuous regression models underpredict.

**Q4: Why does Linear Regression perform comparably or better than Random Forest in Experiment B?**  
*Answer:* In Experiment B, G2 and G1 have an exceptionally strong linear relationship ($r \approx 0.90$) with G3. Linear regression fits linear functions directly, whereas decision trees must approximate lines using piecewise constant step functions.

---

## 📚 References & Attribution

1. **Cortez, P., & Silva, A. (2008).** *Using Data Mining to Predict Secondary School Student Performance*. In Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal. EUROSIS, ISBN 978-9077381-39-7.
2. **UCI Machine Learning Repository:** Student Performance Data Set (`student-mat.csv`).
