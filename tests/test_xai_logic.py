from pathlib import Path

import joblib
import pandas as pd
import pytest

from xai_logic import (
    shap_explaination,
    lime_explanation,
    translated_feature_name,
    HEART_FEATURES,
    DIABETES_FEATURES,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data'

FEATURES = {'heart': HEART_FEATURES, 'diabetes': DIABETES_FEATURES}
TARGETS = {'heart': ('heart_clean.csv', 'target'), 'diabetes': ('diabetes.csv', 'Diabetes_012')}
LABELS = {'heart': 'choroby serca', 'diabetes': 'cukrzycy'}

PATIENTS = {
    'heart': {
        'age': 71, 'sex': 0, 'cp': 0, 'trestbps': 112, 'chol': 160, 'fbs': 0, 'restecg': 1,
        'thalach': 125, 'exang': 0, 'oldpeak': 1.6, 'slope': 1, 'ca': 1, 'thal': 2,
    },
    'diabetes': {
        'HighBP': 1.0, 'HighChol': 0.0, 'CholCheck': 1.0, 'BMI': 27.0, 'Smoker': 0.0,
        'Stroke': 0.0, 'HeartDiseaseorAttack': 0.0, 'PhysActivity': 1.0, 'Fruits': 1.0,
        'Veggies': 1.0, 'HvyAlcoholConsump': 0.0, 'AnyHealthcare': 1.0, 'NoDocbcCost': 0.0,
        'GenHlth': 2.0, 'MentHlth': 0.0, 'PhysHlth': 0.0, 'DiffWalk': 0.0, 'Sex': 0.0,
        'Age': 11.0, 'Education': 3.0, 'Income': 6.0,
    },
}

CASES = [
    ('heart', 'rf_heart'),
    ('heart', 'xgb_heart'),
    ('diabetes', 'rf_diabetes'),
    ('diabetes', 'xgb_diabetes'),
]


@pytest.fixture(scope='module')
def train_frames():
    return {
        disease: pd.read_csv(DATA_DIR / csv).drop(columns=[target])
        for disease, (csv, target) in TARGETS.items()
    }


def expected_prediction(disease, model_name):
    """Prawdopodobieństwo ostatniej klasy (1 dla serca, 2 dla cukrzycy) w procentach."""
    model = joblib.load(MODELS_DIR / f'{model_name}.pkl')
    df = pd.DataFrame([PATIENTS[disease]])[FEATURES[disease]]
    return round(float(model.predict_proba(df)[0][-1]) * 100, 1)


def check_result(result, disease, model_name, plots_dir, prefix):
    description, risk, prot, chart, pred = result

    assert isinstance(description, str) and description
    assert f'Ryzyko {LABELS[disease]}' in description
    assert isinstance(risk, list) and len(risk) <= 3
    assert isinstance(prot, list) and len(prot) <= 3
    assert len(risk) + len(prot) > 0
    assert chart.startswith(f'{prefix}_{disease}_')
    assert (plots_dir / chart).exists()
    assert 0 <= pred <= 100
    assert pred == expected_prediction(disease, model_name)


# --- SHAP i LIME na prawdziwych modelach ---

@pytest.mark.slow
@pytest.mark.parametrize('disease, model_name', CASES)
def test_shap_explanation(disease, model_name, plots_dir):
    result = shap_explaination(MODELS_DIR / f'{model_name}.pkl', PATIENTS[disease], disease, model_name)
    check_result(result, disease, model_name, plots_dir, 'shap')


@pytest.mark.slow
@pytest.mark.parametrize('disease, model_name', CASES)
def test_lime_explanation(disease, model_name, plots_dir, train_frames):
    result = lime_explanation(
        MODELS_DIR / f'{model_name}.pkl', PATIENTS[disease], train_frames[disease], disease, model_name
    )
    check_result(result, disease, model_name, plots_dir, 'lime')


@pytest.mark.slow
def test_shap_and_lime_return_same_prediction(plots_dir, train_frames):
    path = MODELS_DIR / 'rf_heart.pkl'
    shap_pred = shap_explaination(path, PATIENTS['heart'], 'heart', 'rf_heart')[4]
    lime_pred = lime_explanation(path, PATIENTS['heart'], train_frames['heart'], 'heart', 'rf_heart')[4]
    assert shap_pred == lime_pred


@pytest.mark.slow
def test_shap_does_not_depend_on_key_order(plots_dir):
    path = MODELS_DIR / 'rf_heart.pkl'
    normal = PATIENTS['heart']
    reversed_order = dict(reversed(list(normal.items())))
    pred_a = shap_explaination(path, normal, 'heart', 'rf_heart')[4]
    pred_b = shap_explaination(path, reversed_order, 'heart', 'rf_heart')[4]
    assert pred_a == pred_b


@pytest.mark.slow
def test_shap_missing_feature_raises(plots_dir):
    patient = dict(PATIENTS['heart'])
    patient.pop('age')
    with pytest.raises(KeyError):
        shap_explaination(MODELS_DIR / 'rf_heart.pkl', patient, 'heart', 'rf_heart')


# --- tłumaczenie nazw cech ---

def test_translation_plain_name():
    assert translated_feature_name('age', 'heart') == 'Wiek'


def test_translation_keeps_lime_condition():
    assert translated_feature_name('age <= 50.00', 'heart') == 'Wiek <= 50.00'


def test_translation_thalach_is_not_confused_with_thal():
    assert 'tętno' in translated_feature_name('thalach <= 140.00', 'heart')
    assert 'scyntygrafii' in translated_feature_name('thal > 2.00', 'heart')


def test_translation_diabetes():
    assert 'Wskaźnik masy ciała' in translated_feature_name('BMI > 30.00', 'diabetes')


def test_translation_unknown_feature_is_unchanged():
    assert translated_feature_name('cos_innego', 'heart') == 'cos_innego'


@pytest.mark.parametrize('disease', ['heart', 'diabetes'])
def test_every_feature_has_translation(disease):
    for feature in FEATURES[disease]:
        assert translated_feature_name(feature, disease) != feature
