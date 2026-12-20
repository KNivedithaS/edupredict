
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMPROVED_MODEL = PROJECT_ROOT / "models" / "student_model_improved.joblib"
FINAL_MODEL = PROJECT_ROOT / "models" / "student_model.joblib"


def finalize_model():

    if not IMPROVED_MODEL.exists():
        raise FileNotFoundError("Improved model not found. Train it first.")

    model = joblib.load(IMPROVED_MODEL)

    joblib.dump(model, FINAL_MODEL)

    print("Final model selected successfully.")
    print("Model: Tuned Random Forest")
    print("Saved at:", FINAL_MODEL)


if __name__ == "__main__":
    finalize_model()
