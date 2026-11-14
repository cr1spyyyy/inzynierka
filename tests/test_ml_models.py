from pathlib import Path

import joblib
import pandas as pd
import pytest

from xai_logic import HEART_FEATURES, DIABETES_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data'

# (plik modelu, cechy, liczba klas)
MODELS = [
    ('rf_heart.pkl', HEART_FEATURES, 2),
    ('xgb_heart.pkl', HEART_FEATURES, 2),
    ('rf_diabetes.pkl', DIABETES_FEATURES, 3),
    ('xgb_diabetes.pkl', DIABETES_FEATURES, 3),
]


@pytest.mark.parametrize('filename, features, n_classes', MODELS)
def test_model_loads_and_predicts(filename, features, n_classes):
    path = MODELS_DIR / filename
    assert path.exists(), f'Brak pliku modelu: {filename}'

    model = joblib.load(path)
    assert model.n_features_in_ == len(features)
    assert list(model.classes_) == list(range(n_classes))

    row = pd.DataFrame([{name: 1 for name in features}])
    probs = model.predict_proba(row)

    assert probs.shape == (1, n_classes)
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize('csv, target, features', [
    ('heart_clean.csv', 'target', HEART_FEATURES),
    ('diabetes.csv', 'Diabetes_012', DIABETES_FEATURES),
])
def test_dataset_columns_match_features(csv, target, features):
    df = pd.read_csv(DATA_DIR / csv, nrows=5)
    assert target in df.columns
    assert list(df.drop(columns=[target]).columns) == features
