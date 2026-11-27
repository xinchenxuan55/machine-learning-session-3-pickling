"""Session 3 practice: serializing Python data and a trained model."""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


class GradeTracker:
    """A small custom object used to demonstrate pickling."""

    def __init__(self, course_name: str):
        self.course_name = course_name
        self.student_grades: dict[str, int] = {}
        self.last_updated = datetime.now()

    def add_grade(self, student_name: str, grade: int) -> None:
        self.student_grades[student_name] = grade
        self.last_updated = datetime.now()

    def get_average(self) -> float:
        if not self.student_grades:
            return 0.0
        return sum(self.student_grades.values()) / len(self.student_grades)

    def get_top_student(self) -> tuple[str, int] | None:
        if not self.student_grades:
            return None
        return max(self.student_grades.items(), key=lambda item: item[1])

    def __str__(self) -> str:
        return (
            f"GradeTracker for '{self.course_name}' with "
            f"{len(self.student_grades)} students"
        )


def save_pickle(path: Path, value: object) -> None:
    with path.open("wb") as file:
        pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> object:
    with path.open("rb") as file:
        return pickle.load(file)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # Part 1: regular Python data structures.
    favorite_fruits = ["apple", "banana", "mango", "strawberry"]
    student_scores = {
        "Alice": 92,
        "Bob": 85,
        "Charlie": 78,
        "Diana": 95,
    }
    complex_data = {
        "fruits": favorite_fruits,
        "scores": student_scores,
        "metrics": [1.2, 3.4, 5.6, 7.8],
        "active": True,
    }

    save_pickle(OUTPUT_DIR / "fruits.pkl", favorite_fruits)
    save_pickle(OUTPUT_DIR / "scores.pkl", student_scores)
    save_pickle(OUTPUT_DIR / "complex_data.pkl", complex_data)

    loaded_fruits = load_pickle(OUTPUT_DIR / "fruits.pkl")
    loaded_scores = load_pickle(OUTPUT_DIR / "scores.pkl")
    loaded_complex_data = load_pickle(OUTPUT_DIR / "complex_data.pkl")
    assert loaded_fruits == favorite_fruits
    assert loaded_scores == student_scores
    assert loaded_complex_data == complex_data

    # Part 2: a custom Python object.
    ml_course = GradeTracker("Introduction to Machine Learning")
    for name, grade in {
        "Alice": 95,
        "Bob": 87,
        "Charlie": 91,
        "Diana": 84,
        "Eve": 78,
    }.items():
        ml_course.add_grade(name, grade)

    original_average = ml_course.get_average()
    save_pickle(OUTPUT_DIR / "ml_course_grades.pkl", ml_course)

    loaded_grades = load_pickle(OUTPUT_DIR / "ml_course_grades.pkl")
    assert isinstance(loaded_grades, GradeTracker)
    assert loaded_grades.student_grades == ml_course.student_grades

    loaded_grades.add_grade("Frank", 89)
    loaded_grades.add_grade("Grace", 92)
    loaded_grades.add_grade("Hannah", 79)
    save_pickle(OUTPUT_DIR / "ml_course_grades_updated.pkl", loaded_grades)

    updated_grades = load_pickle(OUTPUT_DIR / "ml_course_grades_updated.pkl")
    assert isinstance(updated_grades, GradeTracker)
    assert len(updated_grades.student_grades) == 8

    # Part 3: train and pickle a scikit-learn model.
    rng = np.random.default_rng(42)
    study_hours = rng.uniform(1, 25, 30).reshape(-1, 1)
    noise = rng.normal(0, 5, 30).reshape(-1, 1)
    test_scores = 50 + 2 * study_hours + noise

    model = LinearRegression()
    model.fit(study_hours, test_scores)
    predictions = model.predict(study_hours)

    mse = float(mean_squared_error(test_scores, predictions))
    r2 = float(r2_score(test_scores, predictions))
    coefficient = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])

    model_path = OUTPUT_DIR / "study_hours_model.pkl"
    save_pickle(model_path, model)

    loaded_model = load_pickle(model_path)
    assert isinstance(loaded_model, LinearRegression)

    new_study_hours = np.array([5, 10, 15, 20]).reshape(-1, 1)
    predicted_scores = loaded_model.predict(new_study_hours)

    def predict_score(hours_studied: float) -> float:
        """Predict a score from weekly study hours."""
        if hours_studied < 0:
            raise ValueError("Study hours cannot be negative.")
        hours = np.array([[hours_studied]])
        return float(loaded_model.predict(hours)[0][0])

    example_prediction = predict_score(12.5)

    plt.figure(figsize=(10, 6))
    plt.scatter(study_hours, test_scores, color="blue", label="Actual scores")
    plt.plot(study_hours, predictions, color="red", linewidth=2, label="Predicted scores")
    plt.xlabel("Study Hours per Week")
    plt.ylabel("Test Score")
    plt.title("Study Hours vs. Test Scores")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "study_hours_model.png", dpi=160)
    plt.close()

    # Part 4: joblib alternative.
    joblib_path = OUTPUT_DIR / "study_hours_model.joblib"
    joblib.dump(model, joblib_path)
    loaded_model_joblib = joblib.load(joblib_path)

    test_hours = np.array([[17.5]])
    pickle_prediction = float(loaded_model.predict(test_hours)[0][0])
    joblib_prediction = float(loaded_model_joblib.predict(test_hours)[0][0])
    assert np.isclose(pickle_prediction, joblib_prediction)

    generated_files = sorted(path for path in OUTPUT_DIR.iterdir() if path.is_file())
    result = {
        "student": "Chenxuan Xin",
        "student_id": "26723812",
        "original_grade_average": round(original_average, 2),
        "updated_grade_average": round(updated_grades.get_average(), 2),
        "linear_regression": {
            "coefficient": round(coefficient, 2),
            "intercept": round(intercept, 2),
            "mse": round(mse, 2),
            "r2": round(r2, 4),
            "study_hours": new_study_hours.flatten().tolist(),
            "predicted_scores": [
                round(float(value), 2) for value in predicted_scores.flatten()
            ],
            "prediction_for_12_5_hours": round(example_prediction, 2),
        },
        "pickle_vs_joblib_same_prediction": bool(
            np.isclose(pickle_prediction, joblib_prediction)
        ),
        "generated_files": {
            path.name: {
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in generated_files
        },
    }
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Pickle practice completed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Generated {len(generated_files)} files.")
    print(f"Grade average: {original_average:.2f} -> {updated_grades.get_average():.2f}")
    print(f"Model coefficient: {coefficient:.2f}")
    print(f"Model intercept: {intercept:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"R2: {r2:.4f}")
    print(f"Prediction for 12.5 study hours: {example_prediction:.2f}")
    print(f"Pickle/joblib predictions match: {pickle_prediction == joblib_prediction}")


if __name__ == "__main__":
    main()
