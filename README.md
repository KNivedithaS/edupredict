# EduPredict – Student Performance Analytics & Prediction System

An end-to-end machine learning project that analyses student academic and personal background data and predicts final academic performance using regression models.

## Project Overview

EduPredict explores how student-related factors are associated with academic performance and develops a machine learning model to estimate students' final grades.

The project is designed as an academic decision-support and learning tool. Its objective is to demonstrate data preprocessing, exploratory data analysis, feature analysis, machine learning, model evaluation and prediction workflows.

The model uses student information available before the final examination. Previous period grades (G1 and G2) are excluded from the primary experiment to explore early prediction without relying on earlier examination scores.

## Objectives

- Inspect and validate student datasets.
- Perform exploratory data analysis and visualisation.
- Analyse relationships between student attributes and final grades.
- Train and compare regression algorithms.
- Evaluate model performance using appropriate metrics.
- Generate individual and batch predictions.
- Test the project using automated test cases.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Model storage | Joblib |
| Automated testing | Pytest |
| Version control | Git, GitHub |

## Dataset

The project uses the UCI Student Performance dataset, including:

- Portuguese language dataset (`student-por.csv`)
- Mathematics dataset (`student-mat.csv`)

The Portuguese dataset, containing 649 records and 33 columns, is used for the primary modelling experiment.

The target variable is `G3`, representing the final grade on a 0–20 scale.

The primary model excludes `G1` and `G2` to avoid relying on previous period grades.

Original dataset files are kept locally and are not included in the Git repository.

## Project Workflow

1. **Data inspection:** Understand dataset structure, columns, data types and summary statistics.
2. **Data validation:** Check required columns, missing values, duplicates, categories and numerical ranges.
3. **Exploratory data analysis:** Explore grade distributions, feature relationships and visual patterns.
4. **Feature analysis:** Examine numerical correlations and categorical feature relationships.
5. **Model training:** Train Linear Regression, Ridge Regression and Random Forest models.
6. **Model improvement:** Compare Ridge, Random Forest, Extra Trees and Gradient Boosting using cross-validation and parameter tuning.
7. **Model evaluation:** Compare predictions with a baseline and analyse residuals and feature importance.
8. **Prediction:** Generate individual and batch student grade predictions.
9. **Testing:** Run automated tests for data validation, model loading and prediction workflows.

## Model Results

The tuned Random Forest was selected as the best candidate among the evaluated models.

| Metric | Result |
|---|---:|
| Cross-validation R² | 0.3020 |
| Test R² | 0.2121 |
| Test MAE | 2.0333 |
| Test RMSE | 2.7719 |

The Dummy Regressor baseline achieved a test R² of -0.0322 and MAE of 2.3946.

The tuned Random Forest performs better than the baseline, but its predictive performance remains modest. These results should not be interpreted as evidence that the model can reliably determine an individual student's academic outcome.

## Key Findings

- Past failures received the highest feature importance in the selected Random Forest model.
- Absences were the second most important feature in the reported feature-importance results.
- The model showed difficulty predicting students with very low and very high final grades.
- Feature importance describes how the model uses variables; it does not establish causation.

## Running the Project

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

### 4. Add the datasets

Place the original CSV files inside:

```text
data/raw/
```

Required files:

- `student-por.csv`
- `student-mat.csv`

### 5. Run data analysis

```bash
python src/data_inspection.py
python src/data_validation.py
python src/eda.py
python src/feature_analysis.py
```

### 6. Train the model

```bash
python src/train_model.py
```

### 7. Improve and evaluate the model

```bash
python src/improve_model.py
python src/evaluate_improved_model.py
python src/finalize_model.py
```

### 8. Generate predictions

Individual prediction:

```bash
python src/predict.py
```

Batch prediction:

```bash
python src/batch_predict.py
```

### 9. Run automated tests

```bash
python -m pytest -v
```

## Project Structure

```text
edupredict/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│   └── figures/
│
├── src/
│   ├── data_inspection.py
│   ├── data_validation.py
│   ├── eda.py
│   ├── feature_analysis.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── improve_model.py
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

## Testing

The project currently contains 15 automated tests, covering:

- Dataset loading and model loading.
- Prediction output and prediction range.
- Batch prediction output.
- Missing columns and empty datasets.
- Invalid categorical and numerical values.
- Missing values and duplicate records.

Test command:

```bash
python -m pytest -v
```

## Limitations

- The dataset represents students from two Portuguese secondary schools and may not represent other educational settings.
- Model performance is modest and predictions can have substantial errors.
- Some input features represent personal and family circumstances and may introduce bias.
- Feature importance does not imply causation.
- Predictions should not be used as the sole basis for academic decisions