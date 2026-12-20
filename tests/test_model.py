
from pathlib import Path

import joblib
import pandas as pd
import pytest

from sklearn.metrics import r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-por.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"


@pytest.fixture
def dataset():
    return pd.read_csv(DATA_PATH, sep=";")


@pytest.fixture
def model():
    return joblib.load(MODEL_PATH)


def test_dataset_loading(dataset):
    assert not dataset.empty
    assert "G3" in dataset.columns
    assert len(dataset) == 649


def test_model_loading(model):
    assert model is not None
    assert hasattr(model, "predict")


def test_prediction_output(model, dataset):

    X = dataset.drop(columns=["G1", "G2", "G3"])

    prediction = model.predict(X.head(5))

    assert len(prediction) == 5
    assert all(pd.notna(prediction))


def test_prediction_range(model, dataset):

    X = dataset.drop(columns=["G1", "G2", "G3"])

    predictions = model.predict(X.head(10))

    assert all(0 <= value <= 20 for value in predictions)


def test_batch_prediction_count(model, dataset):

    X = dataset.drop(columns=["G1", "G2", "G3"])

    predictions = model.predict(X)

    assert len(predictions) == len(dataset)
