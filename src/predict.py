
from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"


def get_choice(question, options):
    while True:
        value = input(
            f"{question} ({'/'.join(options)}): "
        ).strip()

        # Accept uppercase and lowercase input
        value = value.upper() if all(
            option.isupper() for option in options
        ) else value.lower()

        normalized_options = [
            option.upper() if all(
                item.isupper() for item in options
            ) else option.lower()
            for option in options
        ]

        if value in normalized_options:
            return options[normalized_options.index(value)]

        print("Invalid choice. Please select:", ", ".join(options))


def get_number(question, minimum, maximum=None):
    while True:
        try:
            value = int(input(f"{question}: "))

            if value < minimum:
                print(f"Enter a value of at least {minimum}.")
            elif maximum is not None and value > maximum:
                print(f"Enter a value up to {maximum}.")
            else:
                return value

        except ValueError:
            print("Please enter a valid whole number.")


def collect_student_details():

    print("\n" + "=" * 45)
    print("       EDUPREDICT - STUDENT DETAILS")
    print("=" * 45)

    student = {}

    student["school"] = get_choice("School", ["GP", "MS"])
    student["sex"] = get_choice("Sex", ["F", "M"])
    student["age"] = get_number("Age", 15, 22)
    student["address"] = get_choice("Address", ["U", "R"])
    student["famsize"] = get_choice("Family size", ["LE3", "GT3"])
    student["Pstatus"] = get_choice("Parents' status", ["T", "A"])

    student["Medu"] = get_number("Mother's education (0-4)", 0, 4)
    student["Fedu"] = get_number("Father's education (0-4)", 0, 4)

    jobs = ["teacher", "health", "services", "at_home", "other"]

    student["Mjob"] = get_choice("Mother's job", jobs)
    student["Fjob"] = get_choice("Father's job", jobs)

    student["reason"] = get_choice(
        "Reason for choosing school",
        ["home", "reputation", "course", "other"]
    )

    student["guardian"] = get_choice(
        "Guardian", ["mother", "father", "other"]
    )

    student["traveltime"] = get_number("Travel time (1-4)", 1, 4)
    student["studytime"] = get_number("Study time (1-4)", 1, 4)
    student["failures"] = get_number("Past failures (0-3)", 0, 3)

    yes_no_fields = [
        "schoolsup", "famsup", "paid", "activities",
        "nursery", "higher", "internet", "romantic"
    ]

    for field in yes_no_fields:
        student[field] = get_choice(
            f"{field} (yes/no)", ["yes", "no"]
        )

    rating_fields = [
        "famrel", "freetime", "goout",
        "Dalc", "Walc", "health"
    ]

    for field in rating_fields:
        student[field] = get_number(f"{field} (1-5)", 1, 5)

    student["absences"] = get_number("Number of absences", 0)

    return pd.DataFrame([student])


def main():

    print("\nWelcome to EduPredict!")
    print("Student Performance Prediction System")

    if not MODEL_PATH.exists():
        print("\nError: Trained model not found.")
        print("Please train the model before making predictions.")
        return

    model = joblib.load(MODEL_PATH)

    student_data = collect_student_details()

    prediction = model.predict(student_data)[0]

    prediction = max(0, min(20, prediction))

    print("\n" + "=" * 45)
    print("          PREDICTION RESULT")
    print("=" * 45)

    print(f"Estimated Final Grade: {prediction:.2f} / 20")

    print("\nNote:")
    print("This is an estimated grade, not an actual result.")
    print("Predictions may contain significant errors.")
    print("Use this result only as an informational reference.")

    print("=" * 45)


if __name__ == "__main__":
    main()
