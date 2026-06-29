import shap
import joblib
import time
import matplotlib.pyplot as plt
import pandas as pd
from lime import lime_tabular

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

def shap_explaination(model_path, patient_data, plot_path):

    #dane do odpowiedniego formatu

    patient_data = pd.DataFrame([patient_data])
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


    #print(risk_params)
    #print(protective_params)

    print(f"SHAP\n"
          f"Czynniki, które najbardziej zwiększają ryzyko:\n")
    for names, values, importance in risk_params[:3]:
        print(f"{names} - (wartosc: {values}) - z wplywem: {importance: .2f}")

    print(f"\nCzynniki, które zmniejszają ryzyko: \n")

    for names,values, importance in protective_params[:3]:
        print(f"{names} - (wartosc: {values}) - z wplywem: {importance: .2f}")


    plt.clf()

    #rysowanie wykresu

    #shap.plots.waterfall(single_shap, show=False)
    #plt.savefig(f"{plot_path}.png", bbox_inches='tight', dpi=150)
    #plt.close()

    print(f"SHAP EXPLANATION: Wykres zapisano jako {plot_path}.png")

    answer_time = time_stop - time_start
    return answer_time



def lime_explanation(model_path, patient_data, train_data, plot_path):

    #nazwy klas i wektor danych pacjenta

    feature_names = list(patient_data.keys())
    patient_data = pd.DataFrame([patient_data]).iloc[0].values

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
    #print(exp.as_list(label=choosen_cc))

    risk_params = []
    protective_params = []

    for name, value in lime_params:
        if value > 0:
            risk_params.append((name, value))
        else:
            protective_params.append((name, value))

    risk_params.sort(reverse=True, key = lambda x: x[1])
    protective_params.sort(key = lambda x: x[1])

    # print(risk_params)
    # print(protective_params)

    print(f"LIME\n"
          f"Czynniki, które najbardziej zwiększają ryzyko:\n")
    for name, importance in risk_params[:3]:
        print(f"{name} - z wplywem: {importance: .2f}")

    print(f"\nCzynniki, które zmniejszają ryzyko: \n")

    for name, importance in protective_params[:3]:
        print(f"{name} - z wplywem: {importance: .2f}")

    plt.clf()

    #rysowanie wykresu
    fig = exp.as_pyplot_figure(label=choosen_cc)
    fig.savefig(f"{plot_path}.png", bbox_inches="tight", dpi=150)

    print(f"LIME EXPLANATION: Wykres zapisano jako {plot_path}.png")

    answer_time = time_stop - time_start
    return answer_time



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
lime_explanation('models/xgb_diabetes.pkl', patient_data_diabetes, x_train_diabetes,'plots/lime_xgb_diabetes')

#TODO zrobic sformatowany tekst odpowiedzi pod strone + docstringi