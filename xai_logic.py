import time
import uuid
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import shap
from lime import lime_tabular

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / 'static' / 'plots'

HEART_FEATURES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

DIABETES_FEATURES = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits',
    'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk',
    'Sex', 'Age', 'Education', 'Income'
]

DISEASE_LABELS = {
    'heart': 'choroby serca',
    'diabetes': 'cukrzycy',
}


def _feature_order(disease_type):
    return HEART_FEATURES if disease_type == 'heart' else DIABETES_FEATURES


def _target_class(model):
    """Indeks klasy, której prawdopodobieństwo wyjaśniamy (2 = cukrzyca w zbiorze 0/1/2, 1 = choroba serca)."""
    return 2 if len(model.classes_) == 3 else 1


def shap_explaination(model_path, patient_data, disease_type, model_name):
    """
    :param model_path: ścieżka modelu (str lub Path)
    :param patient_data: dane pacjenta (dict)
    :param disease_type: typ choroby, który badamy (heart lub diabetes)
    :param model_name: nazwa modelu
    :return: opis analizy modelu, czynniki zwiększajace ryzyko choroby, czynniki zmniejszajace ryzyko choroby,
             nazwa pliku z wykresem, predykcja w procentach
    """

    feature_order = _feature_order(disease_type)

    df_raw = pd.DataFrame([patient_data])
    patient_data = df_raw[feature_order]
    model = joblib.load(model_path)

    choosen_cc = _target_class(model)

    time_start = time.time()

    # explainer shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(patient_data)

    time_stop = time.time()

    if len(shap_values.shape) == 3:
        single_shap = shap_values[0][..., choosen_cc]
    else:
        single_shap = shap_values[0]

    names = list(patient_data.keys())
    values = single_shap.data
    importance = single_shap.values

    zipped_data = list(zip(names, values, importance))

    # podzial na zwiekszajace i zmniejszajace ryzyko
    risk_params = []
    protective_params = []

    for feat_name, feat_value, feat_importance in zipped_data:
        if feat_importance > 0:
            risk_params.append((feat_name, feat_value, feat_importance))
        else:
            protective_params.append((feat_name, feat_value, feat_importance))

    # sortowanie najbardziej wplywowych
    risk_params.sort(reverse=True, key=lambda x: x[2])
    protective_params.sort(key=lambda x: x[2])

    # lista parametrow zwiekszajacych ryzyko choroby
    risk_strings = []
    risk_strings_desc = []
    for name, value, imp in risk_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        risk_strings.append(f"{pl_name} - {value} - (wpływ: +{imp:.2f})")
        risk_strings_desc.append(f"{pl_name} (wpływ: +{imp:.2f})")

    risk_text_formatted = ", ".join(risk_strings_desc)

    # lista parametrow obnizajacych ryzyko
    protective_strings = []
    protective_strings_desc = []
    for name, value, imp in protective_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        protective_strings.append(f"{pl_name} - {value} - (wpływ: {imp:.2f})")
        protective_strings_desc.append(f"{pl_name} (wpływ: {imp:.2f})")

    protective_text_formatted = ", ".join(protective_strings_desc)

    model_name = 'rf' if 'rf' in model_name else 'xgb'
    display_name = "Random Forest" if model_name == 'rf' else "XGBoost"
    unique_id = uuid.uuid4().hex[:8]

    # unikatowa nazwa pliku wynikowego
    filename = f"shap_{disease_type}_{model_name}_{unique_id}.png"

    plt.close('all')  # Czyszczenie starych figur z pamięci
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    shap.plots.waterfall(single_shap, show=False)
    
    fig = plt.gcf()
    fig.savefig(PLOTS_DIR / filename, bbox_inches='tight', dpi=150)
    plt.close(fig)

    answer_time = time_stop - time_start

    prediction = model.predict_proba(patient_data)[0][choosen_cc]
    prediction = round(float(prediction) * 100, 1)

    description = (
        f"Analiza SHAP dla modelu {display_name} wykazała, że dla tego konkretnego rekordu "
        f"najważniejszymi czynnikami zwiększającymi ryzyko choroby są: {risk_text_formatted}. "
        f"Z kolei czynnikami najbardziej obniżającymi predykcję są: {protective_text_formatted}. "
        f"Czas działania modelu: {round(answer_time, 3)}s. "
        f"Ryzyko {DISEASE_LABELS[disease_type]}: {prediction}%"
    )

    return description, risk_strings, protective_strings, filename, prediction


def lime_explanation(model_path, patient_data, train_data, disease_type, model_name):
    """
    :param model_path: ścieżka modelu (str lub Path)
    :param patient_data: dane pacjenta (dict)
    :param train_data: dane treningowe dla lime (DataFrame bez kolumny docelowej)
    :param disease_type: typ choroby, który badamy (heart lub diabetes)
    :param model_name: nazwa modelu
    :return: opis analizy modelu, czynniki zwiększajace ryzyko choroby, czynniki zmniejszajace ryzyko choroby,
             nazwa pliku z wykresem, predykcja w procentach
    """

    feature_order = _feature_order(disease_type)

    # nazwy cech i wektor danych pacjenta
    df_raw = pd.DataFrame([patient_data])
    df_ordered = df_raw[feature_order]
    feature_names = list(df_ordered.columns)
    patient_vector = df_ordered.iloc[0].values

    model = joblib.load(model_path)

    class_names = [str(c) for c in model.classes_]
    choosen_cc = _target_class(model)

    time_start = time.time()

    # explainer lime
    explainer = lime_tabular.LimeTabularExplainer(
        training_data=train_data.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    def predict_fn_with_features(x):
        df_x = pd.DataFrame(x, columns=feature_names)
        return model.predict_proba(df_x)

    exp = explainer.explain_instance(
        data_row=patient_vector,
        predict_fn=predict_fn_with_features,
        labels=(choosen_cc,)
    )

    time_stop = time.time()

    lime_params = exp.as_list(label=choosen_cc)

    risk_params = []
    protective_params = []

    for name, value in lime_params:
        if value > 0:
            risk_params.append((name, value))
        else:
            protective_params.append((name, value))

    risk_params.sort(reverse=True, key=lambda x: x[1])
    protective_params.sort(key=lambda x: x[1])

    # lista parametrow zwiekszajacych ryzyko choroby
    risk_strings = []
    for name, imp in risk_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        risk_strings.append(f"{pl_name} - (wpływ: +{imp:.2f})")

    risk_text_formatted = ", ".join(risk_strings)

    # lista parametrow obnizajacych ryzyko
    protective_strings = []
    for name, imp in protective_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        protective_strings.append(f"{pl_name} - (wpływ: {imp:.2f})")

    protective_text_formatted = ", ".join(protective_strings)

    # unikatowa nazwa pliku
    model_name = 'rf' if 'rf' in model_name else 'xgb'
    display_name = "Random Forest" if model_name == 'rf' else "XGBoost"
    unique_id = uuid.uuid4().hex[:8]
    filename = f"lime_{disease_type}_{model_name}_{unique_id}.png"

    plt.clf()

    # rysowanie wykresu
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = exp.as_pyplot_figure(label=choosen_cc)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close(fig)

    answer_time = time_stop - time_start

    prediction = model.predict_proba(df_ordered)[0][choosen_cc]
    prediction = round(float(prediction) * 100, 1)

    description = (
        f"Analiza LIME dla modelu {display_name} wykazała, że dla tego konkretnego rekordu "
        f"najważniejszymi czynnikami zwiększającymi ryzyko choroby są: {risk_text_formatted}. "
        f"Z kolei czynnikami najbardziej obniżającymi predykcję są: {protective_text_formatted}. "
        f"Czas działania modelu: {round(answer_time, 3)}s. "
        f"Ryzyko {DISEASE_LABELS[disease_type]}: {prediction}%"
    )

    return description, risk_strings, protective_strings, filename, prediction


def translated_feature_name(feature_name, disease_type):
    """
    funkcja slużąca do tlumaczenia nazw cech modelu na język Polski
    :param feature_name: nazwy cech
    :param disease_type: typ choroby (heart lub diabetes)
    :return: przetlumaczona nazwa na jezyk polski np age -> Wiek
    """

    heart_translations = {
        'age': 'Wiek',
        'sex': 'Płeć (1=M, 0=K)',
        'cp': 'Typ bólu w klatce piersiowej (cp)',
        'trestbps': 'Spoczynkowe ciśnienie krwi (trestbps)',
        'chol': 'Cholesterol całkowity (chol)',
        'fbs': 'Cukier we krwi na czczo > 120 mg/dl (fbs)',
        'restecg': 'Wynik elektrokardiografii spoczynkowej (restecg)',
        'thalach': 'Maksymalne osiągnięte tętno (thalach)',
        'exang': 'Dławica piersiowa wywołana wysiłkiem (exang)',
        'oldpeak': 'Obniżenie odcinka ST wywołane wysiłkiem (oldpeak)',
        'slope': 'Nachylenie odcinka ST w szczytowym wysiłku (slope)',
        'ca': 'Liczba głównych naczyń zablokowanych we fluroskopii (ca)',
        'thal': 'Wynik scyntygrafii serca (thal)'
    }

    diabetes_translations = {
        'HighBP': 'Wysokie ciśnienie krwi (HighBP)',
        'HighChol': 'Wysoki poziom cholesterolu (HighChol)',
        'CholCheck': 'Badanie cholesterolu w ciągu ostatnich 5 lat (CholCheck)',
        'BMI': 'Wskaźnik masy ciała (BMI)',
        'Smoker': 'Status palacza tytoniu (Smoker)',
        'Stroke': 'Przebyty udar mózgu (Stroke)',
        'HeartDiseaseorAttack': 'Choroba wieńcowa lub zawał serca (HeartDiseaseorAttack)',
        'PhysActivity': 'Aktywność fizyczna w ostatnich 30 dniach (PhysActivity)',
        'Fruits': 'Spożywanie owoców min. raz dziennie (Fruits)',
        'Veggies': 'Spożywanie warzyw min. raz dziennie (Veggies)',
        'HvyAlcoholConsump': 'Nadmierne spożywanie alkoholu (HvyAlcoholConsump)',
        'AnyHealthcare': 'Posiadanie ubezpieczenia zdrowotnego (AnyHealthcare)',
        'NoDocbcCost': 'Rezygnacja z lekarza kosztem wysokich cen (NoDocbcCost)',
        'GenHlth': 'Ogólna ocena stanu zdrowia pacjenta (GenHlth)',
        'MentHlth': 'Liczba dni złego stanu psychicznego w miesiącu (MentHlth)',
        'PhysHlth': 'Liczba dni złego stanu fizycznego w miesiącu (PhysHlth)',
        'DiffWalk': 'Trudności z poruszaniem się lub wchodzeniem po schodach (DiffWalk)',
        'Sex': 'Płeć biologiczna (Sex)',
        'Age': 'Kategoria wiekowa pacjenta (Age)',
        'Education': 'Poziom wykształcenia (Education)',
        'Income': 'Poziom dochodów rocznych gospodarstwa (Income)'
    }

    # Wybór odpowiedniego słownika
    translations = heart_translations if disease_type == 'heart' else diabetes_translations

    for key_raw, key_translated in translations.items():
        if key_raw in feature_name:
            return feature_name.replace(key_raw, key_translated)

    return feature_name
