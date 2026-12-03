# Heart Disease Risk Predictor

A small machine-learning project that predicts whether a patient is at risk of heart disease from simple health measurements.

## What it does

Given a patient's age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood sugar, maximum heart rate and exercise-induced angina, the model predicts **at risk (1)** or **healthy (0)**, with a risk probability.

## Dataset

A synthetic dataset of 1,000 patients is generated inside the script with realistic medical ranges and a hidden risk pattern (the models must discover it). This keeps the project self-contained: one file, no downloads.

## Models compared

| Model | Idea |
|---|---|
| Logistic Regression | Draws one straight decision boundary |
| Random Forest | 200 decision trees voting together |

Features are scaled with `StandardScaler` (fit on training data only — no leakage) for Logistic Regression; the forest uses raw values. Data is split 80/20 with stratification so both parts keep the same risk ratio.

## Results

See the printed output when you run the script: accuracy for both models, a full classification report, feature importance from the forest, and a prediction for a sample 58-year-old patient.

## How to run

```bash
pip install numpy pandas scikit-learn
python heart_disease_predictor.py
```

## Concepts used

- Train/test split and stratification
- Feature scaling and data leakage
- Logistic Regression vs Random Forest
- Accuracy, precision, recall, F1 (classification report)
- Feature importance
- Predicting with probability (`predict_proba`)
