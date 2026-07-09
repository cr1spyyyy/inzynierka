from flask import Flask, render_template, request, url_for
from xai_logic import shap_explaination, lime_explanation
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    return render_template('index.html')

@app.route("/predict-heart", methods=['GET'])
def heart_predict():
    return render_template('predict-heart.html')

@app.route("/result-heart", methods=['POST'])
def result_heart():
    raw_data = request.form.to_dict()
    patient_data = {}
    model = ''
    try:
        for key, value in raw_data.items():
            if key == 'oldpeak':
                patient_data[key] = float(value)
            elif key == 'model':
                model = value
            else:
                patient_data[key] = int(value)

    except (ValueError, TypeError):
            return "Sprawdź poprawność wprowadzonych danych", 400

    df_heart = pd.read_csv('data/heart.csv')
    x_train_heart = df_heart.drop(columns=['target'])

    diesease_type = 'heart'

    shap_desc, shap_risk, shap_prot, shap_chart, shap_pred = shap_explaination(f'models/{model}.pkl', patient_data, diesease_type, model)
    lime_desc, lime_risk, lime_prot, lime_chart, lime_pred = lime_explanation(f'models/{model}.pkl', patient_data, x_train_heart, diesease_type, model)

    model_name = 'Random Forest' if 'rf' in model else 'XGBoost'

    return render_template('result-heart.html',
                           selected_model_name = model_name,

                           shap_description = shap_desc,
                           shap_chart = url_for('static', filename=f'plots/{shap_chart}'),
                           shap_risk_1 = shap_risk[0], shap_risk_2 = shap_risk[1], shap_risk_3 = shap_risk[2],
                           shap_prot_1=shap_prot[0], shap_prot_2=shap_prot[1], shap_prot_3=shap_prot[2],
                           shap_pred = shap_pred,

                           lime_description = lime_desc,
                           lime_chart = url_for('static', filename=f'plots/{lime_chart}'),
                           lime_risk_1=lime_risk[0], lime_risk_2=lime_risk[1], lime_risk_3=lime_risk[2],
                           lime_prot_1 = lime_prot[0], lime_prot_2 = lime_prot[1], lime_prot_3 = lime_prot[2],
                           lime_pred = lime_pred
                           )

@app.route("/predict-diabetes", methods=['GET'])
def diabetes_predict():
    return render_template('predict-diabetes.html')

@app.route("/result-diabetes", methods=['POST'])
def result_diabetes():
    raw_data = request.form.to_dict()
    patient_data = {}

    try:
        for key, value in raw_data.items():
            patient_data[key] = float(value)

    except (ValueError, TypeError):
        return "Sprawdź poprawność podanych danych", 400


    return "ok"

@app.route("/login")
def login():
    return "login page"

@app.route("/register")
def register():
    return "register page"