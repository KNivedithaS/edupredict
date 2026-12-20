# EduPredict – Student Performance Analytics & Prediction System

An end-to-end machine learning project that analyses student academic and personal background data to estimate final academic performance using regression models.

## Project Overview

EduPredict is a student performance analytics and prediction system developed using Python and machine learning.

The project explores how different student-related factors are associated with academic performance and uses these factors to estimate a student's final grade.

It is designed as an academic decision-support tool that can help educators identify students who may benefit from additional academic support. Predictions are intended for informational purposes and should not replace individual assessment or professional judgement.

The primary experiment focuses on early performance prediction. Previous-period grades (`G1` and `G2`) are excluded so that the model does not depend on earlier examination scores.

## Project Objectives

- Inspect and validate student datasets.
- Perform exploratory data analysis and visualisation.
- Analyse relationships between student attributes and final grades.
- Train and compare regression algorithms.
- Improve model performance through hyperparameter tuning.
- Evaluate predictions against a baseline model.
- Generate individual and batch predictions.
- Validate functionality using automated tests.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Model storage | Joblib |
| Automated testing | Pytest |
| Version control | Git, GitHub |

## Dataset

The project uses the **UCI Student Performance Dataset**, which contains student information collected from two Portuguese secondary schools.

Two datasets are included in the original source:

- `student-por.csv` – Portuguese language subject
- `student-mat.csv` – Mathematics subject

The Portuguese dataset is used for the primary modelling experiment.

| Dataset detail | Information |
|---|---|
| Primary dataset | Student Portuguese |
| Records | 649 |
| Original columns | 33 |
| Prediction target | G3 |
| Grade scale | 0–20 |
| Prediction features | 30 |

The target variable `G3` represents the final grade.

The variables `G1` and `G2`, representing earlier-period grades, are excluded from the primary experiment to maintain the early-prediction objective.

Original datasets are stored locally in `data/raw/` and are not included in this repository. A small illustrative sample dataset is provided in `data/sample/` for testing batch predictions.

**Dataset source:** [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

## Project Workflow

**Data Inspection**

Examined dataset dimensions, columns, data types, summary statistics and basic data characteristics.

**Data Validation**

Checked required columns, missing values, duplicate records, categorical values and numerical ranges.

**Exploratory Data Analysis**

Created visualisations to examine grade distributions, study time, absences and relationships between variables.

**Feature Analysis**

Analysed numerical correlations and categorical feature relationships to understand their association with final grades.

**Model Training**

Trained and compared:
- Linear Regression
- Ridge Regression
- Random Forest Regressor

**Model Improvement**

Used GridSearchCV and cross-validation to tune and compare:
- Ridge Regression
- Random Forest
- Extra Trees
- Gradient Boosting

**Model Evaluation**

Compared the selected model against a Dummy Regressor baseline. Examined prediction errors, residuals and feature importance.

**Prediction**

Implemented two prediction interfaces:
- Individual student prediction through terminal input.
- Batch prediction using a semicolon-separated CSV file.

**Automated Testing**

Created test cases for dataset validation, model loading and prediction functionality.

## Model Performance

The tuned Random Forest Regressor was selected based on the cross-validation comparison.

| Evaluation metric | Result |
|---|---:|
| Cross-validation R² | 0.3020 |
| Test R² | 0.2121 |
| Test MAE | 2.0333 |
| Test RMSE | 2.7719 |

### Baseline Comparison

The Dummy Regressor was used as a baseline to check whether the trained model performed better than a simple mean-based prediction.

| Metric | Tuned Random Forest | Dummy Regressor |
|---|---:|---:|
| R² | 0.2121 | -0.0322 |
| MAE | 2.0333 | 2.3946 |
| RMSE | 2.7719 | 3.1726 |

The tuned Random Forest performs better than the baseline on the test set. However, its R² indicates that its predictive ability is limited.

The model should therefore be treated as an experimental academic prediction tool rather than a reliable method of determining an individual student's final result.

## Key Findings

- Past class failures had the highest feature importance in the selected Random Forest model.
- Absences were another relatively important feature.
- Study time and parental education also showed positive numerical correlations with final grades.
- The model had difficulty predicting students at the lower and higher ends of the grade scale.
- Feature importance and correlation indicate statistical relationships, not cause-and-effect relationships.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/KNivedithaS/edupredict.git
cd edupredict
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the original datasets

Download the UCI Student Performance dataset and place the two CSV files inside:

```text
data/raw/
```

Required files:

```text
student-por.csv
student-mat.csv
```

## Running the Project

### 1. Data Inspection

```bash
python src/data_inspection.py
```

### 2. Data Validation

```bash
python src/data_validation.py
```

### 3. Exploratory Data Analysis

```bash
python src/eda.py
```

Generated visualisations are saved in:

```text
reports/figures/
```

### 4. Feature Analysis

```bash
python src/feature_analysis.py
```

### 5. Train and Improve the Model

```bash
python src/train_model.py
python src/improve_model.py
```

### 6. Evaluate and Finalise the Model

```bash
python src/evaluate_improved_model.py
python src/finalize_model.py
```

The final trained model is stored at:

```text
models/student_model.joblib
```

### 7. Individual Student Prediction

Run:

```bash
python src/predict.py
```

Enter the requested student details in the terminal to receive an estimated final grade.

### 8. Batch Student Prediction

Run:

```bash
python src/batch_predict.py
```

When prompted, enter:

```text
data/sample/sample_students.csv
```

The program processes the five illustrative student records and generates predicted final grades.

The output is saved to:

```text
reports/batch_predictions.csv
```

The batch prediction input must use semicolon-separated CSV format and contain all 30 required input features.

### 9. Run Automated Tests

```bash
python -m pytest -v
```

The current test suite contains 15 automated tests covering:

- Dataset loading and model loading.
- Prediction output and prediction range.
- Batch prediction functionality.
- Missing columns and empty datasets.
- Invalid categorical values.
- Invalid numerical ranges.
- Missing values and duplicate records.

## Project Structure

```text
edupredict/
│
├── data/
│   ├── raw/
│   │   └── Original UCI datasets (not tracked)
│   └── sample/
│       └── sample_students.csv
│
├── models/
│   └── student_model.joblib
│
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── model_diagnostics.csv
│   ├── model_improvement_comparison.csv
│   ├── improved_model_diagnostics.csv
│   ├── improved_feature_importance.csv
│   ├── improved_actual_vs_predicted.png
│   └── improved_residual_plot.png
│
├── src/
│   ├── data_inspection.py
│   ├── data_validation.py
│   ├── eda.py
│   ├── feature_analysis.py
│   ├── train_model.py
│   ├── improve_model.py
│   ├── evaluate_model.py
│   ├── evaluate_improved_model.py
│   ├── finalize_model.py
│   ├── predict.py
│   └── batch_predict.py
│
├── tests/
│   ├── test_model.py
│   ├── test_data_validation.py
│   └── test_prediction.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations

- The dataset represents students from two Portuguese secondary schools and may not generalise to other educational institutions or populations.
- The model has modest predictive performance and can produce substantial errors.
- Some features describe personal and family circumstances and may introduce bias.
- The dataset is observational, so relationships between variables should not be interpreted as causal effects.
- Feature importance does not establish that a particular factor causes a change in academic performance.
- Predictions should not be used as the sole basis for academic decisions.

## Future Improvements

- Evaluate model performance on additional and more diverse student datasets.
- Investigate prediction errors and fairness across student groups.
- Improve prediction performance through additional experiments and feature engineering.
- Add more comprehensive input validation and prediction reports.
- Explore explainability methods to make model predictions easier to interpret.

## Author

**K. Niveditha Sai**

GitHub: [KNivedithaS](https://github.com/KNivedithaS)

Project Repository: [EduPredict](https://github.com/KNivedithaS/edupredict)