import joblib
import pandas as pd
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models'

# dec 1
patient_data_heart = {
    'age': 71,
    'sex': 0,
    'cp': 0,
    'trestbps': 112,
    'chol': 160,
    'fbs': 0,
    'restecg': 1,
    'thalach': 125,
    'exang': 0,
    'oldpeak': 1.6,
    'slope': 1,
    'ca':1,
    'thal': 2
}
#dec 0
patient_data_diabetes = {
    'HighBP': 1.0,
    'HighChol': 0.0,
    'CholCheck': 1.0,
    'BMI': 27.0,
    'Smoker': 0.0,
    'Stroke': 0.0,
    'HeartDiseaseorAttack': 0.0,
    'PhysActivity': 1.0,
    'Fruits': 1.0,
    'Veggies': 1.0,
    'HvyAlcoholConsump': 0.0,
    'AnyHealthcare': 1.0,
    'NoDocbcCost': 0.0,
    'GenHlth': 2.0,
    'MentHlth': 0.0,
    'PhysHlth': 0.0,
    'DiffWalk': 0.0,
    'Sex': 0.0,
    'Age': 11.0,
    'Education': 3.0,
    'Income': 6.0
}
# sprawdzanie nauczonych modeli na pojedynczym pacjencie
# choroby serca
patient = pd.DataFrame([patient_data_heart])

model_1 = joblib.load(MODELS_DIR / 'rf_heart.pkl')
model_2 = joblib.load(MODELS_DIR / 'xgb_heart.pkl')

rf_pred = model_1.predict_proba(patient)
xgb_pred = model_2.predict_proba(patient)

rf_pred0 = rf_pred[0][0]
rf_pred1 = rf_pred[0][1]

xgb_pred0 = xgb_pred[0][0]
xgb_pred1 = xgb_pred[0][1]

print(f'RF heart: 0: {rf_pred0 * 100:.2f}% || 1: {rf_pred1* 100:.2f}%')
print(f'XGBoost heart: 0: {xgb_pred0* 100:.2f}% ||  1: {xgb_pred1* 100:.2f}%')

print("============================================")
# cukrzycy

patient_2 = pd.DataFrame([patient_data_diabetes])

model_3 = joblib.load(MODELS_DIR / 'rf_diabetes.pkl')
model_4 = joblib.load(MODELS_DIR / 'xgb_diabetes.pkl')

rf_pred_d = model_3.predict_proba(patient_2)
xgb_pred_d = model_4.predict_proba(patient_2)

rf_pred0_d = rf_pred_d[0][0]
rf_pred1_d = rf_pred_d[0][1]
rf_pred2_d = rf_pred_d[0][2]

xgb_pred0_d = xgb_pred_d[0][0]
xgb_pred1_d = xgb_pred_d[0][1]
xgb_pred2_d = xgb_pred_d[0][2]

print(f'RF diab: 0: {rf_pred0_d * 100:.2f}% || 1: {rf_pred1_d * 100:.2f}% || 2: {rf_pred2_d * 100:.2f}%')
print(f'XGBoost diab: 0: {xgb_pred0_d* 100:.2f}% ||  1: {xgb_pred1_d* 100:.2f}% ||  2: {xgb_pred2_d* 100:.2f}%')