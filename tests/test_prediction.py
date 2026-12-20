
from pathlib import Path
import sys

import joblib
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from batch_predict import predict_batch


MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-por.csv"


@pytest.fixture
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture
def dataset():
    return pd.read_csv(DATA_PATH, sep=";")


@pytest.fixture
def expected_columns(dataset):
    return [
        col for col in dataset.columns
        if col not in ["G1", "G2", "G3"]
    ]


def test_batch_prediction_output(model, dataset, expected_columns):

    input_data = dataset[expected_columns].head(5)

    result = predict_batch(input_data, model, expected_columns)

    assert len(result) == 5
    assert "Predicted_G3" in result.columns


def test_batch_prediction_values(model, dataset, expected_columns):

    input_data = dataset[expected_columns].head(5)

    result = predict_batch(input_data, model, expected_columns)

    assert result["Predicted_G3"].notna().all()
    assert result["Predicted_G3"].between(0, 20).all()


def test_missing_columns(model, dataset, expected_columns):

    input_data = dataset[expected_columns].drop(
        columns=["age"]
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        predict_batch(input_data, model, expected_columns)


def test_empty_dataset(model, expected_columns):

    input_data = pd.DataFrame(columns=expected_columns)

    with pytest.raises(ValueError, match="Input dataset is empty"):
        predict_batch(input_data, model, expected_columns)
