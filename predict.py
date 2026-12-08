import joblib
import pandas as pd

model = joblib.load("heart_model.joblib")
THRESHOLD = 0.3

# (column, question, type)
questions = [
    ("age",      "Age (years)", int),
    ("sex",      "Sex (1 = male, 0 = female)", int),
    ("cp",       "Chest pain type (0-3)", int),
    ("trestbps", "Resting blood pressure (mm Hg)", int),
    ("chol",     "Cholesterol (mg/dl)", int),
    ("fbs",      "Fasting blood sugar > 120? (1 = yes, 0 = no)", int),
    ("restecg",  "Resting ECG result (0-2)", int),
    ("thalach",  "Maximum heart rate reached", int),
    ("exang",    "Exercise-induced chest pain? (1 = yes, 0 = no)", int),
    ("oldpeak",  "ST depression (oldpeak, e.g. 1.5)", float),
    ("slope",    "Slope of peak exercise ST segment (0-2)", int),
    ("ca",       "Number of major vessels blocked (0-4)", int),
    ("thal",     "Thal test result (0-3)", int),
]

def ask(column, question, kind):
    while True:
        try:
            return kind(input(f"{question}: "))
        except ValueError:
            print("  Please enter a valid number.")

patient = {col: ask(col, q, kind) for col, q, kind in questions}

risk = model.predict_proba(pd.DataFrame([patient]))[0, 1]
label = "HIGH RISK" if risk >= THRESHOLD else "low risk"

print(f"\nEstimated risk: {risk:.1%} -> {label}")
print("This is a learning project, not medical advice.")