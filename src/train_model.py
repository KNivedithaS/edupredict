
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from data_inspection import load_dataset


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models"

MODEL_PATH.mkdir(exist_ok=True)


def prepare_data(df):

    # Remove previous grades to support early prediction
    X = df.drop(columns=["G1", "G2", "G3"])

    # Target variable
    y = df["G3"]

    return X, y


def build_preprocessor(X):

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)
    return preprocessor


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    return {
        "R2": round(r2, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4)
    }


def train_models():

    # Load primary dataset
    df = load_dataset("student-por.csv")

    # Prepare features and target
    X, y = prepare_data(df)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Preprocessing
    preprocessor = build_preprocessor(X)

    # Models
    models = {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(alpha=1.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            random_state=42
        )
    }

    results = []
    trained_models = {}

    for name, algorithm in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", algorithm)
            ]
        )

        # Train model
        pipeline.fit(X_train, y_train)

        # Test evaluation
        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        # Cross-validation on training data
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

        cv_r2 = cv_results["test_score"].mean()

        metrics["CV_R2"] = round(cv_r2, 4)

        results.append({
            "Model": name,
            **metrics
        })

        trained_models[name] = pipeline

        print("Evaluation:", metrics)

    # Results table
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="R2",
        ascending=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    # Select model using cross-validation score
    best_model_name = max(
        trained_models,
        key=lambda name: next(
            result["CV_R2"]
            for result in results
            if result["Model"] == name
        )
    )

    best_model = trained_models[best_model_name]

    # Save selected model
    joblib.dump(
        best_model,
        MODEL_PATH / "student_model.joblib"
    )

    # Save comparison results
    results_df.to_csv(
        PROJECT_ROOT / "reports" / "model_comparison.csv",
        index=False
    )

    print("\nSelected Model:", best_model_name)
    print("Saved model: models/student_model.joblib")
    print("Model comparison saved in reports/")


if __name__ == "__main__":
    train_models()
