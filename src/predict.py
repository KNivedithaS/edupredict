
from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"


def get_choice(question, options, descriptions=None):
    while True:
        print(f"\n{question}")

        for code, description in (descriptions or {}).items():
            print(f"  {code} - {description}")

        value = input("Enter your choice: ").strip().lower()
        value = value.replace(" ", "_")

        normalized = {
            option.lower(): option for option in options
        }

        if value in normalized:
            return normalized[value]

        print("Invalid choice. Please try again.")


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

    print("\n" + "=" * 50)
    print("       EDUPREDICT - STUDENT DETAILS")
    print("=" * 50)

    student = {}

    student["school"] = get_choice(
        "School",
        ["GP", "MS"],
        {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}
    )

    student["sex"] = get_choice(
        "Sex", ["F", "M"],
        {"F": "Female", "M": "Male"}
    )

    student["age"] = get_number("Age (15-22)", 15, 22)

    student["address"] = get_choice(
        "Home address",
        ["U", "R"],
        {"U": "Urban", "R": "Rural"}
    )

    student["famsize"] = get_choice(
        "Family size",
        ["LE3", "GT3"],
        {"LE3": "3 or fewer members", "GT3": "More than 3 members"}
    )

    student["Pstatus"] = get_choice(
        "Parents' living status",
        ["T", "A"],
        {"T": "Living together", "A": "Living apart"}
    )

    education = {
        0: "No education",
        1: "Primary education (up to 4th grade)",
        2: "5th to 9th grade",
        3: "Secondary education",
        4: "Higher education"
    }

    student["Medu"] = get_choice(
        "Mother's education level",
        ["0", "1", "2", "3", "4"],
        {str(k): v for k, v in education.items()}
    )
    student["Medu"] = int(student["Medu"])

    student["Fedu"] = get_choice(
        "Father's education level",
        ["0", "1", "2", "3", "4"],
        {str(k): v for k, v in education.items()}
    )
    student["Fedu"] = int(student["Fedu"])

    jobs = ["teacher", "health", "services", "at_home", "other"]

    job_descriptions = {
        "teacher": "Teacher",
        "health": "Healthcare",
        "services": "Services",
        "at_home": "At home",
        "other": "Other"
    }

    student["Mjob"] = get_choice(
        "Mother's occupation", jobs, job_descriptions
    )

    student["Fjob"] = get_choice(
        "Father's occupation", jobs, job_descriptions
    )

    student["reason"] = get_choice(
        "Main reason for choosing this school",
        ["home", "reputation", "course", "other"],
        {
            "home": "Close to home",
            "reputation": "School reputation",
            "course": "Course preference",
            "other": "Other reason"
        }
    )

    student["guardian"] = get_choice(
        "Main guardian",
        ["mother", "father", "other"],
        {
            "mother": "Mother",
            "father": "Father",
            "other": "Other"
        }
    )

    student["traveltime"] = get_choice(
        "Travel time to school",
        ["1", "2", "3", "4"],
        {
            "1": "Less than 15 minutes",
            "2": "15 to 30 minutes",
            "3": "30 minutes to 1 hour",
            "4": "More than 1 hour"
        }
    )
    student["traveltime"] = int(student["traveltime"])

    student["studytime"] = get_choice(
        "Weekly study time",
        ["1", "2", "3", "4"],
        {
            "1": "Less than 2 hours",
            "2": "2 to 5 hours",
            "3": "5 to 10 hours",
            "4": "More than 10 hours"
        }
    )
    student["studytime"] = int(student["studytime"])

    student["failures"] = get_number(
        "Number of past class failures (0-3)", 0, 3
    )

    yes_no_fields = [
        "schoolsup", "famsup", "paid", "activities",
        "nursery", "higher", "internet", "romantic"
    ]

    descriptions = {
        "schoolsup": "Extra educational support",
        "famsup": "Family educational support",
        "paid": "Extra paid classes",
        "activities": "Extracurricular activities",
        "nursery": "Attended nursery school",
        "higher": "Wants to pursue higher education",
        "internet": "Internet access at home",
        "romantic": "Currently in a romantic relationship"
    }

    for field in yes_no_fields:
        student[field] = get_choice(
            descriptions[field], ["yes", "no"],
            {"yes": "Yes", "no": "No"}
        )

    rating_fields = {
    "famrel": "Family relationship quality",
    "freetime": "Free time after school",
    "goout": "Going out with friends",
    "Dalc": "Workday alcohol consumption",
    "Walc": "Weekend alcohol consumption",
    "health": "Current health status"
    }

    for field, question in rating_fields.items():

        if field == "health":
            description = "1 = Very poor, 5 = Very good"
        elif field in ["Dalc", "Walc"]:
            description = "1 = Very low, 5 = Very high"
        elif field == "famrel":
            description = "1 = Very bad, 5 = Excellent"
        else:
            description = "1 = Very low, 5 = Very high"

        print(f"\n{question}")
        print(description)

        student[field] = get_number("Enter rating (1-5)", 1, 5)

    student["absences"] = get_number("Number of school absences", 0)

    return pd.DataFrame([student])



def main():

    print("\nWelcome to EduPredict!")
    print("Student Performance Prediction System")

    if not MODEL_PATH.exists():
        print("\nError: Trained model not found.")
        print("Please check the models folder.")
        return

    model = joblib.load(MODEL_PATH)

    student_data = collect_student_details()

    prediction = model.predict(student_data)[0]
    prediction = max(0, min(20, prediction))

    print("\n" + "=" * 50)
    print("              PREDICTION RESULT")
    print("=" * 50)

    print(f"\nEstimated Final Grade: {prediction:.2f} / 20")

    print("\nImportant:")
    print("This is an estimated grade, not an actual result.")
    print("Predictions may contain errors.")
    print("Use this result only as an informational reference.")

    print("=" * 50)


if __name__ == "__main__":
    main()
