import shap
import joblib
import time
import uuid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from lime import lime_tabular


def shap_explaination(model_path, patient_data, disease_type, model_name):
    """
    :param model_path: ścieżka modelu
    :param patient_data: dane pacjenta
    :param disease_type: typ choroby, który badamy (heart lub diabetes)
    :param model_name: nazwa modelu
    :return: opis analizy modelu, czynniki zwiększajace ryzyko choroby, czynniki zmnniejszajace ryzyko choroby, nazwa pliku z wykresem
    """

    #dane do odpowiedniego formatu

    feature_order_heart = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
    ]

    feature_order_diabetes = [
        'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump',
        'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
    ]

    feature_order = feature_order_heart if 'heart' == disease_type else feature_order_diabetes

    df_raw = pd.DataFrame([patient_data])
    patient_data = df_raw[feature_order]
    model = joblib.load(model_path)

    #licznik klas decyzyjnych (2 lub 3)
    class_count = len(model.classes_)

    if class_count == 3:
        choosen_cc = 2
    else:
        choosen_cc = 1

    time_start = time.time()

    #explainer shap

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

    # print(names)
    # print(values)
    # print(importance)
    # print(shap_values.values)

    # zipowanie nazw, wartosci i ich wplywu na decyzje (2) cukrzyca

    zipped_data = list(zip(names, values, importance))

    #print(zipped_data)

    # podzial na zwiekszajace i zmniejszajace ryzyko

    risk_params = []
    protective_params = []

    for names, values, importance in zipped_data:
        if importance > 0:
            risk_params.append((names, values, importance))
        else:
            protective_params.append((names, values, importance))

    #sortowanie najbardziej wplywowych

    risk_params.sort(reverse=True, key= lambda  x: x[2])
    protective_params.sort(key= lambda  x: x[2])

    # lista parametrow zwiekszajacych ryzyko choroby
    risk_strings = []
    risk_strings_desc = []
    for name, value, importance in risk_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        risk_strings.append(f"{pl_name} - {value} - (wpływ: +{importance:.2f})")
        risk_strings_desc.append(f"{pl_name} (wpływ: +{importance:.2f})")

    risk_text_formatted = ", ".join(risk_strings_desc)

    # lista parametrow obnizajacych ryzyko
    protective_strings = []
    protective_strings_desc = []
    for name, value, importance in protective_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        protective_strings.append(f"{pl_name} - {value} - (wpływ: {importance:.2f})")
        protective_strings_desc.append(f"{pl_name} (wpływ: {importance:.2f})")

    protective_text_formatted = ", ".join(protective_strings_desc)

    model_name = 'rf' if 'rf' in model_name else 'xgb'
    display_name = "Random Forset" if 'rf' in model_name else "XGBoost"
    unique_id = uuid.uuid4().hex[:8]

    # unikatowa nazwa pliku wynikowego

    filename = f"shap_{disease_type}_{model_name}_{unique_id}.png"

    #print(risk_params)
    #print(protective_params)

    plt.clf()

    #rysowanie wykresu

    shap.plots.waterfall(single_shap, show=False)
    plt.savefig(f"static/plots/{filename}", bbox_inches='tight', dpi=150)
    plt.close()

    answer_time = time_stop - time_start

    prediction = model.predict_proba(patient_data)[0][1]
    prediction = round(float(prediction) * 100, 1)

    description = (
        f"Analiza SHAP dla modelu {display_name} wykazała, że dla tego konkretnego rekordu "
        f"najważniejszymi czynnikami zwiększającymi ryzyko choroby są: {risk_text_formatted}. "
        f"Z kolei czynnikami najbardziej obniżającymi predykcję są: {protective_text_formatted}. "
        f"Czas działania modelu: {round(answer_time, 3)}s. "
        f"Ryzyko choroby serca: {prediction}%"
    )


    return description, risk_strings, protective_strings, filename, prediction



def lime_explanation(model_path, patient_data, train_data, disease_type, model_name):
    """
    :param model_path: ścieżka modelu
    :param patient_data: dane pacjenta
    :param train_data: dane treningowe dla lime
    :param disease_type: typ choroby, który badamy (heart lub diabetes)
    :param model_name: nazwa modelu
    :return: opis analizy modelu, czynniki zwiększajace ryzyko choroby, czynniki zmnniejszajace ryzyko choroby, nazwa pliku z wykresem
    """

    feature_order_heart = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
    ]

    feature_order_diabetes = [
        'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump',
        'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
    ]

    feature_order = feature_order_heart if 'heart' == disease_type else feature_order_diabetes

    #nazwy klas i wektor danych pacjenta
    df_raw = pd.DataFrame([patient_data])
    df_ordered = df_raw[feature_order]
    feature_names = list(df_ordered.columns)
    patient_data = df_ordered.iloc[0].values

    model = joblib.load(model_path)

    #licznik klas
    class_names = [str(c) for c in model.classes_]

    class_count = len(model.classes_)

    if class_count == 3:
        choosen_cc = 2
    else:
        choosen_cc = 1

    time_start = time.time()

    #explainer lime
    explainer = lime_tabular.LimeTabularExplainer(
        training_data=train_data.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    exp = explainer.explain_instance(
        data_row=patient_data,
        predict_fn=model.predict_proba,
        labels=(choosen_cc,)
    )

    time_stop = time.time()

    lime_params = exp.as_list(label = choosen_cc)

    risk_params = []
    protective_params = []

    for name, value in lime_params:
        if value > 0:
            risk_params.append((name, value))
        else:
            protective_params.append((name, value))

    risk_params.sort(reverse=True, key = lambda x: x[1])
    protective_params.sort(key = lambda x: x[1])

    # lista parametrow zwiekszajacych ryzyko choroby
    risk_strings = []
    for name, importance in risk_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        risk_strings.append(f"{pl_name} - (wpływ: +{importance:.2f})")

    risk_text_formatted = ", ".join(risk_strings)

    # lista parametrow obnizajacych ryzyko
    protective_strings = []
    for name, importance in protective_params[:3]:
        pl_name = translated_feature_name(name, disease_type)
        protective_strings.append(f"{pl_name} - (wpływ: {importance:.2f})")

    protective_text_formatted = ", ".join(protective_strings)

    #unikatowa nazwa pliku
    model_name = 'rf' if 'rf' in model_name else 'xgb'
    display_name = "Random Forest" if 'rf' in model_name else "XGBoost"
    unique_id = uuid.uuid4().hex[:8]
    filename = f"lime_{disease_type}_{model_name}_{unique_id}.png"

    plt.clf()

    #rysowanie wykresu
    fig = exp.as_pyplot_figure(label=choosen_cc)
    fig.tight_layout()
    fig.savefig(f"static/plots/{filename}", dpi=150)
    plt.close(fig)

    answer_time = time_stop - time_start

    prediction = model.predict_proba(df_ordered)[0][1]
    prediction = round(float(prediction) * 100, 1)

    description = (
        f"Analiza LIME dla modelu {display_name} wykazała, że dla tego konkretnego rekordu "
        f"najważniejszymi czynnikami zwiększającymi ryzyko choroby są: {risk_text_formatted}. "
        f"Z kolei czynnikami najbardziej obniżającymi predykcję są: {protective_text_formatted}. "
        f"Czas działania modelu: {round(answer_time, 3)}s. "
        f"Ryzyko choroby serca: {prediction}%"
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



#shap_explaination('models/rf_diabetes.pkl', patient_data_diabetes, 'plots/shap_rf_diabetes')
#shap_explaination('models/xgb_diabetes.pkl', patient_data_diabetes, 'plots/shap_xgb_diabetes')

#shap_explaination('models/xgb_heart.pkl', patient_data_heart, 'plots/shap_xgb_heart')
#shap_explaination('models/rf_heart.pkl', patient_data_heart, 'plots/shap_rf_heart')

#dane dla lime

df_diabetes = pd.read_csv('data/diabetes.csv')
df_heart = pd.read_csv('data/heart.csv')
x_train_diabetes = df_diabetes.drop(columns=['Diabetes_012'])
x_train_heart = df_heart.drop(columns=['target'])

#lime_explanation('models/rf_heart.pkl', patient_data_heart, x_train_heart,'plots/lime_rf_heart')
#lime_explanation('models/xgb_heart.pkl', patient_data_heart, x_train_heart,'plots/lime_xgb_heart')

#lime_explanation('models/rf_diabetes.pkl', patient_data_diabetes, x_train_diabetes,'plots/lime_rf_diabetes')
#lime_explanation('models/xgb_diabetes.pkl', patient_data_diabetes, x_train_diabetes,'plots/lime_xgb_diabetes')
