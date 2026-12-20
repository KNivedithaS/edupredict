
import pandas as pd
from pathlib import Path

from data_inspection import load_dataset


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)


# Features excluded from early prediction
EXCLUDED_FEATURES = ["G1", "G2", "G3"]


def analyze_features(df, subject):

    print("\n" + "=" * 60)
    print(f"FEATURE ANALYSIS: {subject}")
    print("=" * 60)

    # Separate numerical and categorical features
    numerical_df = df.select_dtypes(
        include="number"
    ).drop(
        columns=EXCLUDED_FEATURES
    )

    categorical_df = df.select_dtypes(
        include=["object", "str", "category"]
    )

    # 1. Numerical feature correlation
    print("\nNUMERICAL FEATURE CORRELATION WITH G3")

    correlations = (
        numerical_df
        .corrwith(df["G3"])
        .sort_values(ascending=False)
    )

    print(correlations.round(3))

    correlations.to_csv(
        REPORT_PATH / f"{subject.lower()}_numerical_analysis.csv",
        header=["Correlation with G3"]
    )

    # 2. Categorical feature analysis
    print("\nCATEGORICAL FEATURE ANALYSIS")

    categorical_results = []

    for column in categorical_df.columns:

        grouped = df.groupby(
            column,
            observed=True
        )["G3"].agg(
            ["count", "mean", "median"]
        ).round(2)

        print(f"\n{column}:")
        print(grouped)

        for category, row in grouped.iterrows():

            categorical_results.append({
                "feature": column,
                "category": category,
                "student_count": row["count"],
                "average_G3": row["mean"],
                "median_G3": row["median"]
            })

    categorical_report = pd.DataFrame(
        categorical_results
    )

    categorical_report.to_csv(
        REPORT_PATH / f"{subject.lower()}_categorical_analysis.csv",
        index=False
    )

    # 3. Overall target statistics
    print("\nTARGET VARIABLE SUMMARY")

    print(df["G3"].describe())

    print("\nFeature analysis completed.")


if __name__ == "__main__":

    portuguese_df = load_dataset("student-por.csv")

    analyze_features(
        portuguese_df,
        "Portuguese"
    )
