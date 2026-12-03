"""
Heart Disease Risk Predictor
============================
A small machine-learning project that predicts whether a patient is at
risk of heart disease, using simple health measurements.

Two models are trained and compared honestly:
  1. Logistic Regression  (simple, linear)
  2. Random Forest        (ensemble of decision trees)

Dataset: a synthetic dataset generated in this script with realistic
medical ranges and a known risk pattern (age, cholesterol, blood
pressure, max heart rate, chest-pain type). The point of the project is
the complete ML workflow: data -> cleaning -> split -> train ->
evaluate -> predict for a new patient.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ------------------------------------------------------------------
# 1. Create the dataset (1,000 patients)
# ------------------------------------------------------------------
rng = np.random.default_rng(42)          # fixed seed = same data every run

n = 1000
age = rng.integers(29, 78, n)                       # years
sex = rng.integers(0, 2, n)                         # 0 = female, 1 = male
chest_pain = rng.integers(0, 4, n)                  # 0-3 chest pain types
resting_bp = rng.normal(130, 18, n).round()         # mm Hg
cholesterol = rng.normal(245, 50, n).round()        # mg/dl
fasting_sugar = (rng.random(n) < 0.15).astype(int)  # 1 if > 120 mg/dl
max_hr = (170 - 0.6 * age + rng.normal(0, 15, n)).round()  # drops with age
exercise_angina = (rng.random(n) < 0.33).astype(int)       # 0/1

# Hidden risk score: the "real world" rule the models must discover.
risk_score = (
    0.045 * (age - 50)
    + 0.012 * (cholesterol - 240)
    + 0.018 * (resting_bp - 130)
    - 0.030 * (max_hr - 150)
    + 0.55 * (chest_pain == 3)
    + 0.45 * exercise_angina
    + 0.30 * sex
    + rng.normal(0, 0.9, n)               # noise: real life is not perfect
)
target = (risk_score > 0.4).astype(int)   # 1 = disease risk, 0 = healthy

df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "chest_pain": chest_pain,
    "resting_bp": resting_bp,
    "cholesterol": cholesterol,
    "fasting_sugar": fasting_sugar,
    "max_hr": max_hr,
    "exercise_angina": exercise_angina,
    "target": target,
})
df.to_csv("heart_data.csv", index=False)
print("Dataset shape:", df.shape)
print("Patients at risk:", int(df["target"].sum()), "/", len(df))

# ------------------------------------------------------------------
# 2. Split into training and test data (80% / 20%)
# ------------------------------------------------------------------
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features so big numbers (cholesterol) do not dominate small
# ones (sex). Fit the scaler on TRAINING data only (no leakage).
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ------------------------------------------------------------------
# 3. Train both models
# ------------------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_s, y_train)

forest = RandomForestClassifier(n_estimators=200, random_state=42)
forest.fit(X_train, y_train)              # trees do not need scaling

# ------------------------------------------------------------------
# 4. Evaluate honestly on the test data (data the models never saw)
# ------------------------------------------------------------------
for name, model, X_t in [
    ("Logistic Regression", log_reg, X_test_s),
    ("Random Forest", forest, X_test),
]:
    pred = model.predict(X_t)
    print(f"\n{name} accuracy: {accuracy_score(y_test, pred):.4f}")

print("\nRandom Forest detailed report:")
print(classification_report(y_test, forest.predict(X_test)))

# Which measurements matter most, according to the forest?
importance = pd.Series(forest.feature_importances_, index=X.columns)
print("Feature importance (Random Forest):")
print(importance.sort_values(ascending=False).round(3).to_string())

# ------------------------------------------------------------------
# 5. Predict for one new patient
# ------------------------------------------------------------------
new_patient = pd.DataFrame([{
    "age": 58, "sex": 1, "chest_pain": 3, "resting_bp": 150,
    "cholesterol": 290, "fasting_sugar": 0, "max_hr": 122,
    "exercise_angina": 1,
}])
result = forest.predict(new_patient)[0]
probability = forest.predict_proba(new_patient)[0][1]
print("\nNew patient (58-year-old man, high cholesterol, chest pain):")
print("Prediction:", "AT RISK" if result == 1 else "healthy",
      f"(risk probability {probability:.1%})")
