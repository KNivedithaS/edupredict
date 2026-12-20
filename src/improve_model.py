
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from data_inspection import load_dataset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports"


def improve_model():

    # Load dataset
    df = load_dataset("student-por.csv")

    # Exclude previous grades to avoid leakage
    X = df.drop(columns=["G1", "G2", "G3"])
    y = df["G3"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Identify feature types
    categorical = X.select_dtypes(
    include=["object", "str", "category"]
    ).columns.tolist()

    numerical = X.select_dtypes(
        include="number"
    ).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numerical", StandardScaler(), numerical)
    ])

    # Models and parameter grids
    models = {
        "Ridge": (
            Ridge(),
            {
                "model__alpha": [0.1, 1, 10, 50]
            }
        ),

        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 4]
            }
        ),

        "Extra Trees": (
            ExtraTreesRegressor(random_state=42),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 4]
            }
        ),

        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
                "model__min_samples_leaf": [2, 4]
            }
        )
    }

    # Cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []
    best_models = {}

    for name, (algorithm, parameters) in models.items():

        print(f"\nTuning {name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ])

        search = GridSearchCV(
            pipeline,
            parameters,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        best_models[name] = search.best_estimator_

        results.append({
            "Model": name,
            "CV_R2": search.best_score_,
            "Best_Parameters": str(search.best_params_)
        })

        print("Best CV R2:", round(search.best_score_, 4))
        print("Best parameters:", search.best_params_)

    # Compare cross-validation results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="CV_R2", ascending=False
    )

    print("\nMODEL IMPROVEMENT COMPARISON")
    print(results_df.to_string(index=False))

    # Select model using cross-validation only
    best_name = results_df.iloc[0]["Model"]
    best_model = best_models[best_name]

    # Evaluate selected model on untouched test set
    predictions = best_model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_rmse = mean_squared_error(y_test, predictions) ** 0.5

    print("\nSELECTED MODEL:", best_name)
    print("Test R2:", round(test_r2, 4))
    print("Test MAE:", round(test_mae, 4))
    print("Test RMSE:", round(test_rmse, 4))

    # Save results and model
    MODEL_PATH.mkdir(exist_ok=True)
    REPORT_PATH.mkdir(exist_ok=True)

    results_df.to_csv(
        REPORT_PATH / "model_improvement_comparison.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODEL_PATH / "student_model_improved.joblib"
    )

    print("\nImproved model and comparison report saved.")


if __name__ == "__main__":
    improve_model()
