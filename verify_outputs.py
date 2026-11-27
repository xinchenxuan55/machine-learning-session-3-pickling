"""Reload every generated object and verify the saved model."""

import json
import pickle
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

from pickle_practice import GradeTracker


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


def load_pickle(name: str):
    with (OUTPUT_DIR / name).open("rb") as file:
        return pickle.load(file)


fruits = load_pickle("fruits.pkl")
scores = load_pickle("scores.pkl")
complex_data = load_pickle("complex_data.pkl")
grades = load_pickle("ml_course_grades.pkl")
updated_grades = load_pickle("ml_course_grades_updated.pkl")
model = load_pickle("study_hours_model.pkl")
joblib_model = joblib.load(OUTPUT_DIR / "study_hours_model.joblib")

assert fruits == ["apple", "banana", "mango", "strawberry"]
assert scores["Alice"] == 92
assert complex_data["active"] is True
assert isinstance(grades, GradeTracker)
assert isinstance(updated_grades, GradeTracker)
assert len(grades.student_grades) == 5
assert len(updated_grades.student_grades) == 8
assert isinstance(model, LinearRegression)
assert isinstance(joblib_model, LinearRegression)

sample = np.array([[12.5]])
pickle_prediction = float(model.predict(sample)[0][0])
joblib_prediction = float(joblib_model.predict(sample)[0][0])
assert np.isclose(pickle_prediction, joblib_prediction)

results = json.loads((OUTPUT_DIR / "results.json").read_text(encoding="utf-8"))
assert results["student_id"] == "26723812"
assert results["pickle_vs_joblib_same_prediction"] is True

print("All pickle, joblib, and JSON outputs verified successfully.")
print(f"Prediction for 12.5 study hours: {pickle_prediction:.2f}")
print(f"Updated class average: {updated_grades.get_average():.2f}")
