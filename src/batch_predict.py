
from pathlib import Path

import joblib
import pandas as pd

from data_inspection import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "batch_predictions.csv"


def predict_batch(input_data, model, expected_columns):

    missing_columns = [
        col for col in expected_columns
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if input_data.empty:
        raise ValueError("Input dataset is empty.")

    student_data = input_data[expected_columns]

    predictions = model.predict(student_data)

    results = student_data.copy()
    results["Predicted_G3"] = predictions.round(2)

    return results


def batch_predict():

    print("\n" + "=" * 45)
    print("       EDUPREDICT - BATCH PREDICTION")
    print("=" * 45)

    if not MODEL_PATH.exists():
        print("\nError: Trained model not found.")
        return

    file_path = input(
        "\nEnter student CSV file path: "
    ).strip().strip('"')

    file_path = Path(file_path)

    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    if not file_path.exists():
        print("\nError: File not found.")
        return

    try:
        # Read semicolon-separated CSV
        input_data = pd.read_csv(file_path, sep=";")

        # Get required feature columns
        reference_data = load_dataset("student-por.csv")

        expected_columns = [
            col for col in reference_data.columns
            if col not in ["G1", "G2", "G3"]
        ]

        # Load trained model
        model = joblib.load(MODEL_PATH)

        # Generate predictions
        results = predict_batch(
            input_data,
            model,
            expected_columns
        )

        # Save prediction results
        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        results.to_csv(OUTPUT_PATH, index=False)

        print("\nBatch prediction completed!")
        print("Total students:", len(results))

        print("\nPrediction preview:")
        print(
            results[["Predicted_G3"]]
            .head(10)
            .to_string(index=False)
        )

        print("\nResults saved at:")
        print(OUTPUT_PATH)

    except Exception as error:
        print("\nUnable to process the CSV file.")
        print("Reason:", error)


if __name__ == "__main__":
    batch_predict()
