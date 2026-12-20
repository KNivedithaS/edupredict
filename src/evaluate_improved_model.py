
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from data_inspection import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_model_improved.joblib"
REPORT_PATH = PROJECT_ROOT / "reports"


def evaluate_model():

    # Load dataset
    df = load_dataset("student-por.csv")

    # Separate input and target
    X = df.drop(columns=["G1", "G2", "G3"])
    y = df["G3"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Predict using trained model
    predictions = model.predict(X_test)

    # Create baseline model
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    # Compare models
    results = []

    for name, pred in [
        ("Random Forest", predictions),
        ("Dummy Baseline", baseline_predictions)
    ]:
        results.append({
            "Model": name,
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5
        })

    results_df = pd.DataFrame(results)

    print("\nMODEL EVALUATION")
    print(results_df.to_string(index=False))

    REPORT_PATH.mkdir(exist_ok=True)

    results_df.to_csv(
        REPORT_PATH / "improved_model_diagnostics.csv",
        index=False
    )

    # Actual vs Predicted plot
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, predictions, alpha=0.6)
    plt.plot([0, 20], [0, 20], linestyle="--")
    plt.xlabel("Actual Grade")
    plt.ylabel("Predicted Grade")
    plt.title("Actual vs Predicted Grades")
    plt.tight_layout()
    plt.savefig(REPORT_PATH / "improved_actual_vs_predicted.png")
    plt.close()

    # Residual analysis
    residuals = y_test - predictions

    plt.figure(figsize=(8, 5))
    plt.scatter(predictions, residuals, alpha=0.6)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted Grade")
    plt.ylabel("Residual")
    plt.title("Residual Analysis")
    plt.tight_layout()
    plt.savefig(REPORT_PATH / "improved_residual_plot.png")
    plt.close()

    # Feature importance
    preprocessor = model.named_steps["preprocessor"]
    random_forest = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": random_forest.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    importance_df.to_csv(
        REPORT_PATH / "improved_feature_importance.csv",
        index=False
    )

    print("\nTOP 10 IMPORTANT FEATURES")
    print(importance_df.head(10).to_string(index=False))

    print("\nReports saved successfully.")


if __name__ == "__main__":
    evaluate_model()
