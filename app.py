import os

from flask import Flask, render_template, request, url_for, redirect, session
from xai_logic import shap_explaination, lime_explanation
from models import db, User, Prediction
import pandas as pd

app = Flask(__name__)
app.secret_key = os.environ.get('KEY_FLASK')

app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

with app.app_context():
    db.create_all()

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

                           shap_description=shap_desc,
                           shap_chart=url_for('static', filename=f'plots/{shap_chart}'),
                           shap_risk=shap_risk,
                           shap_prot=shap_prot,
                           shap_pred=shap_pred,

                           lime_description=lime_desc,
                           lime_chart=url_for('static', filename=f'plots/{lime_chart}'),
                           lime_risk=lime_risk,
                           lime_prot=lime_prot,
                           lime_pred=lime_pred
                           )

@app.route("/predict-diabetes", methods=['GET'])
def diabetes_predict():
    return render_template('predict-diabetes.html')

@app.route("/result-diabetes", methods=['POST'])
def result_diabetes():
    raw_data = request.form.to_dict()
    patient_data = {}
    model = ''
    try:
        for key, value in raw_data.items():
            if key == 'model':
                model = value
            else:
                patient_data[key] = float(value)

    except (ValueError, TypeError):
        return "Sprawdź poprawność wprowadzonych danych", 400

    df_diabetes = pd.read_csv('data/diabetes.csv')
    x_train_diabetes = df_diabetes.drop(columns=['Diabetes_012'])

    diesease_type = 'diabetes'

    shap_desc, shap_risk, shap_prot, shap_chart, shap_pred = shap_explaination(f'models/{model}.pkl', patient_data, diesease_type, model)
    lime_desc, lime_risk, lime_prot, lime_chart, lime_pred = lime_explanation(f'models/{model}.pkl', patient_data, x_train_diabetes, diesease_type, model)

    model_name = 'Random Forest' if 'rf' in model else 'XGBoost'


    return render_template('result-diabetes.html',
                           selected_model_name=model_name,

                           shap_description=shap_desc,
                           shap_chart=url_for('static', filename=f'plots/{shap_chart}'),
                           shap_risk=shap_risk,
                           shap_prot=shap_prot,
                           shap_pred=shap_pred,

                           lime_description=lime_desc,
                           lime_chart=url_for('static', filename=f'plots/{lime_chart}'),
                           lime_risk=lime_risk,
                           lime_prot=lime_prot,
                           lime_pred=lime_pred
                           )

@app.route("/login")
def login():
    return render_template('login-page.html')

@app.route("/register")
def register():
    return render_template('register-page.html')