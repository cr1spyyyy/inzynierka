import os
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent  # katalog glowny projektu
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'

def train_models(csv_path, target_col, prefix):

    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234, stratify=y)

    # RF train
    rf = RandomForestClassifier(n_estimators=100, random_state=234, max_depth=8)
    rf.fit(X_train, y_train)
    joblib.dump(rf, MODELS_DIR / f'rf_{prefix}.pkl')
    print(f"RF zapisany do models/rf_{prefix}.pkl")
    print(f"RF accuracy:{rf.score(X_test, y_test)*100:.2f}%")

    # XGBoost train
    xgb = XGBClassifier(n_estimators=100, random_state=234, max_depth=4, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, MODELS_DIR / f'xgb_{prefix}.pkl')
    print(f"XGBoost zapisany do models/xgb_{prefix}.pkl")
    print(f"XGBoost accuracy:{xgb.score(X_test, y_test)*100:.2f}%")


train_models(DATA_DIR / 'diabetes.csv', 'Diabetes_012', 'diabetes')
train_models(DATA_DIR / 'heart_clean.csv', 'target', 'heart')