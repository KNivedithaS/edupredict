
import pandas as pd
from data_inspection import load_dataset


# Expected dataset columns
EXPECTED_COLUMNS = [
    "school", "sex", "age", "address", "famsize",
    "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime",
    "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences",
    "G1", "G2", "G3"
]


# Valid categorical values
CATEGORICAL_RULES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"]
}


# Valid numerical ranges
NUMERIC_RULES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, None),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20)
}


def validate_dataset(df, dataset_name):

    print("\n" + "=" * 55)
    print(f"DATA QUALITY REPORT: {dataset_name}")
    print("=" * 55)

    issues = []

    # 1. Dataset dimensions
    print("\nDataset Shape:", df.shape)

    # 2. Required column validation
    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    extra_columns = [
        col for col in df.columns
        if col not in EXPECTED_COLUMNS
    ]

    if missing_columns:
        issues.append(f"Missing columns: {missing_columns}")

    if extra_columns:
        issues.append(f"Unexpected columns: {extra_columns}")

    # 3. Missing value validation
    missing_values = int(df.isnull().sum().sum())

    if missing_values > 0:
        issues.append(
            f"Missing values found: {missing_values}"
        )

    # 4. Duplicate validation
    duplicates = int(df.duplicated().sum())

    if duplicates > 0:
        issues.append(
            f"Duplicate records found: {duplicates}"
        )

    # 5. Categorical validation
    for column, allowed_values in CATEGORICAL_RULES.items():

        if column not in df.columns:
            continue

        invalid = df.loc[
            df[column].notna() &
            ~df[column].isin(allowed_values),
            column
        ].unique().tolist()

        if invalid:
            issues.append(
                f"{column}: Invalid categories {invalid}"
            )

    # 6. Numerical range validation
    for column, (minimum, maximum) in NUMERIC_RULES.items():

        if column not in df.columns:
            continue

        values = pd.to_numeric(df[column], errors="coerce")

        invalid = (
            values.isna() & df[column].notna()
        )

        if minimum is not None:
            invalid |= values < minimum

        if maximum is not None:
            invalid |= values > maximum

        if invalid.any():
            issues.append(
                f"{column}: {int(invalid.sum())} invalid values"
            )

    # 7. Final report
    print("\nValidation Results:")

    if not issues:
        print("All validation checks passed.")
        status = "PASSED"

    else:
        status = "FAILED"

        for issue in issues:
            print("ERROR:", issue)

    print("\nFinal Status:", status)
    print("=" * 55)

    return {
        "dataset": dataset_name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": missing_values,
        "duplicates": duplicates,
        "status": status,
        "issues": issues
    }


if __name__ == "__main__":

    portuguese_df = load_dataset("student-por.csv")
    mathematics_df = load_dataset("student-mat.csv")

    por_report = validate_dataset(
        portuguese_df,
        "Portuguese Students"
    )

    mat_report = validate_dataset(
        mathematics_df,
        "Mathematics Students"
    )

    print("\nFINAL DATASET SUMMARY")

    print(pd.DataFrame([
        por_report,
        mat_report
    ])[[
        "dataset",
        "rows",
        "columns",
        "missing_values",
        "duplicates",
        "status"
    ]])
