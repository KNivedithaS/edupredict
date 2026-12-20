
import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_PATH = PROJECT_ROOT / "data" / "raw"

# Load datasets
def load_dataset(filename):
    file_path = DATA_PATH / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path, sep=";")


def inspect_dataset(df, dataset_name):

    print(f"\n{'=' * 50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'=' * 50}")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nStatistical Summary:")
    print(df.describe(include="all"))


if __name__ == "__main__":

    portuguese_df = load_dataset("student-por.csv")
    mathematics_df = load_dataset("student-mat.csv")

    inspect_dataset(
        portuguese_df,
        "Portuguese Students"
    )

    inspect_dataset(
        mathematics_df,
        "Mathematics Students"
    )
