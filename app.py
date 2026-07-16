import os

from flask import Flask, render_template, request, url_for, redirect, session, flash
from xai_logic import shap_explaination, lime_explanation
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, Prediction
from datetime import timedelta
import pandas as pd

app = Flask(__name__)
app.secret_key = os.environ.get('KEY_FLASK')

app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)
app.config['SESSION_REFRESH_EACH_REQUEST'] = True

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

    chart_s = url_for('static', filename=f'plots/{shap_chart}')
    chart_l = url_for('static', filename=f'plots/{lime_chart}')

    session['heart_report'] = {
        'selected_model_name': model_name,

        'shap_description': shap_desc,
        'shap_chart' : chart_s,
        'shap_risk' : shap_risk,
        'shap_prot' : shap_prot,
        'shap_pred' : shap_pred,

        'lime_description' : lime_desc,
        'lime_chart' : chart_l,
        'lime_risk' : lime_risk,
        'lime_prot' : lime_prot,
        'lime_pred' : lime_pred
    }

    return redirect(url_for('report_heart'))

@app.route("/report-heart", methods=['GET'])
def report_heart():
    data = session.get('heart_report')

    if not data:
        return redirect(url_for('heart_predict'))

    return render_template('report-heart.html',
                           selected_model_name=data['selected_model_name'],

                           shap_description=data['shap_description'],
                           shap_chart=data['shap_chart'],
                           shap_risk=data['shap_risk'],
                           shap_prot=data['shap_prot'],
                           shap_pred=data['shap_pred'],

                           lime_description=data['lime_description'],
                           lime_chart=data['lime_chart'],
                           lime_risk=data['lime_risk'],
                           lime_prot=data['lime_prot'],
                           lime_pred=data['lime_pred']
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

    chart_s = url_for('static', filename=f'plots/{shap_chart}')
    chart_l = url_for('static', filename=f'plots/{lime_chart}')

    session['diabetes_report'] = {
        'selected_model_name': model_name,

        'shap_description': shap_desc,
        'shap_chart' : chart_s,
        'shap_risk' : shap_risk,
        'shap_prot' : shap_prot,
        'shap_pred' : shap_pred,

        'lime_description' : lime_desc,
        'lime_chart' : chart_l,
        'lime_risk' : lime_risk,
        'lime_prot' : lime_prot,
        'lime_pred' : lime_pred
    }

    return redirect(url_for('report_diabetes'))

@app.route("/report-diabetes", methods=['GET'])
def report_diabetes():
    data = session.get('diabetes_report')

    if not data:
        return redirect(url_for('diabetes_predict'))

    return render_template('report-diabetes.html',
                           selected_model_name=data['selected_model_name'],

                           shap_description=data['shap_description'],
                           shap_chart=data['shap_chart'],
                           shap_risk=data['shap_risk'],
                           shap_prot=data['shap_prot'],
                           shap_pred=data['shap_pred'],

                           lime_description=data['lime_description'],
                           lime_chart=data['lime_chart'],
                           lime_risk=data['lime_risk'],
                           lime_prot=data['lime_prot'],
                           lime_pred=data['lime_pred']
                           )

@app.route("/login", methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if not user or not check_password_hash(user.password_hash, password):
            flash("Nieprawidłowy login lub hasło", "error")
            return redirect(url_for('login'))

        session['usersame'] = user.username
        session.pernament = True

        flash(f"Witaj ponownie, {user.username}", "success")
        return redirect(url_for('home'))

    return render_template('login-page.html')

@app.route("/register", methods=['GET', 'POST'])
def register():

    if request.method == 'POST':
        # przyjęcie danych z forma
        username = request.form.get('username')
        password = request.form.get('password')
        pass_confirm = request.form.get('password_confirm')

        # sprawdzenie danych
        if password != pass_confirm:
            flash("Hasła nie są identyczne", "error")
            return redirect(url_for('register'))

        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash("Taki użytkownik już istnieje", "error")
            return redirect(url_for('register'))

        # hashowanie hasla
        hashed_pw = generate_password_hash(password, method='scrypt')

        # utworzenie nowego uzytkownika
        new_user = User(username=username, password_hash=hashed_pw)

        db.session.add(new_user)
        db.session.commit()

        flash("Konto zostało utworzone pomyślnie. Możesz się teraz zalogować", "success")
        return redirect(url_for('login'))

    return render_template('register-page.html')

@app.route("/logout")
def logout():
    session.pop('username', None)
    flash("Nastąpiło wylogowanie", "info")
    return redirect(url_for('home'))