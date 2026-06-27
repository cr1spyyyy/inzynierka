import shap
import joblib
import time
import matplotlib.pyplot as plt
import pandas as pd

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

def shap_explaination(model_path, patient_data, plot_path):
    patient_data = pd.DataFrame([patient_data])
    model = joblib.load(model_path)

    class_count = len(model.classes_)

    if class_count == 3:
        class_count = 2
    else:
        class_count = 1

    time_start = time.time()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(patient_data)

    time_stop = time.time()
    answer_time = time_stop - time_start

    try:
        single_shap = shap_values[0][..., class_count]
    except Exception:
        single_shap = shap_values[0]

    plt.clf()

    shap.plots.waterfall(single_shap, show=False)

    plt.savefig(f"{plot_path}.png", bbox_inches='tight', dpi=150)
    plt.close()

    return answer_time


#shap_explaination('models/rf_diabetes.pkl', patient_data_diabetes, 'plots/shap_rf_diabetes')
shap_explaination('models/xgb_diabetes.pkl', patient_data_diabetes, 'plots/shap_xgb_diabetes')