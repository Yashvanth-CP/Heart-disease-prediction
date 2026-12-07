import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from sklearn.metrics import recall_score, precision_score


# 1. Load
df = pd.read_csv("heart.csv")
assert "target" in df.columns, "target column missing - download the full dataset!"

# 2. Remove duplicate rows (prevents data leakage)
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)
print(df["target"].value_counts())

# 3. Split features (X) and answer (y)
X = df.drop("target", axis=1)
y = 1 - df["target"]    # now 1 = disease, 0 = healthy

# 4. Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Model 1: Logistic Regression (scaling + model in one pipeline)
log_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
log_model.fit(X_train, y_train)
pred_log = log_model.predict(X_test)

# 6. Model 2: Random Forest
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
pred_rf = rf_model.predict(X_test)

# 7. Evaluate
for name, pred in [("Logistic Regression", pred_log), ("Random Forest", pred_rf)]:
    print(f"\n=== {name} ===")
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred))



cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in [("Logistic Regression", log_model), ("Random Forest", rf_model)]:
    scores = cross_val_score(model, X, y, cv=cv, scoring="recall")
    print(f"{name}: recall = {scores.mean():.3f} (+/- {scores.std():.3f})")


import pandas as pd

log_model.fit(X, y)
weights = log_model.named_steps["clf"].coef_[0]

importance = pd.Series(weights, index=X.columns).sort_values()
print(importance)

print(df.groupby("target")[["oldpeak", "exang", "ca", "thalach"]].mean())


cat_cols = ["cp", "restecg", "slope", "thal"]
num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "fbs", "exang"]

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
])

log_model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])

scores = cross_val_score(log_model, X, y, cv=cv, scoring="recall")
print(f"recall (disease caught): {scores.mean():.3f} (+/- {scores.std():.3f})")
old_model = Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000))])

for name, m in [("Plain scaling", old_model), ("One-hot", log_model)]:
    r = cross_val_score(m, X, y, cv=cv, scoring="recall")
    a = cross_val_score(m, X, y, cv=cv, scoring="accuracy")
    print(f"{name}: recall={r.mean():.3f}  accuracy={a.mean():.3f}")

# Mistakes of the one-hot model across all 302 patients
pred = cross_val_predict(log_model, X, y, cv=cv)
print(confusion_matrix(y, pred))
print(classification_report(y, pred))

proba = cross_val_predict(log_model, X, y, cv=cv, method="predict_proba")[:, 1]

for t in [0.5, 0.4, 0.3, 0.2]:
    p = (proba >= t).astype(int)
    print(f"threshold {t}: recall={recall_score(y, p):.3f}  "
          f"precision={precision_score(y, p):.3f}  missed={((y==1)&(p==0)).sum()}")
    import joblib

log_model.fit(X, y)                       # train on all 302 patients
joblib.dump(log_model, "heart_model.joblib")