
from pathlib import Path
import sys

import pandas as pd
import pytest

# Allow importing modules from src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_validation import validate_dataset


DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-por.csv"


@pytest.fixture
def valid_dataset():
    return pd.read_csv(DATA_PATH, sep=";")


def test_valid_dataset_passes(valid_dataset):
    result = validate_dataset(valid_dataset, "Test Dataset")

    assert result["status"] == "PASSED"
    assert result["issues"] == []


def test_missing_column_is_detected(valid_dataset):
    df = valid_dataset.drop(columns=["age"])

    result = validate_dataset(df, "Missing Column Test")

    assert result["status"] == "FAILED"
    assert any("Missing columns" in issue for issue in result["issues"])


def test_invalid_category_is_detected(valid_dataset):
    df = valid_dataset.copy()
    df.loc[0, "school"] = "INVALID"

    result = validate_dataset(df, "Invalid Category Test")

    assert result["status"] == "FAILED"
    assert any("school" in issue for issue in result["issues"])


def test_invalid_numeric_range_is_detected(valid_dataset):
    df = valid_dataset.copy()
    df.loc[0, "age"] = 30

    result = validate_dataset(df, "Invalid Numeric Test")

    assert result["status"] == "FAILED"
    assert any("age" in issue for issue in result["issues"])


def test_missing_values_are_detected(valid_dataset):
    df = valid_dataset.copy()
    df.loc[0, "age"] = None

    result = validate_dataset(df, "Missing Value Test")

    assert result["status"] == "FAILED"
    assert result["missing_values"] > 0


def test_duplicate_records_are_detected(valid_dataset):
    df = pd.concat(
        [valid_dataset, valid_dataset.iloc[[0]]],
        ignore_index=True
    )

    result = validate_dataset(df, "Duplicate Test")

    assert result["status"] == "FAILED"
    assert result["duplicates"] == 1
