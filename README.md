# Session 3: Pickling Data and Machine-Learning Models

Name: Chenxuan Xin  
Student ID: 26723812

This repository completes the Session 3 practice on serializing Python
objects and a trained scikit-learn model.

## What the script demonstrates

1. Saving and loading Python lists and dictionaries with `pickle`.
2. Saving and loading a custom `GradeTracker` object.
3. Training a scikit-learn linear-regression model.
4. Saving and loading that model with both `pickle` and `joblib`.
5. Loading the saved model and using it to predict scores for new inputs.

## Generated files

The `outputs/` directory contains:

- `fruits.pkl`
- `scores.pkl`
- `complex_data.pkl`
- `ml_course_grades.pkl`
- `ml_course_grades_updated.pkl`
- `study_hours_model.pkl`
- `study_hours_model.joblib`
- `study_hours_model.png`
- `results.json`

## Run

```bash
python -m pip install -r requirements.txt
python pickle_practice.py
```

The output directory is recreated by the script, and each serialized file is
loaded again as a verification step.

To verify the saved files independently:

```bash
python verify_outputs.py
```

## Security note

Only unpickle files from a trusted source. Python pickle files can execute code
while being loaded.
