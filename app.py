import os
import json
from pathlib import Path
from flask import Flask, render_template, request, url_for, redirect, session, flash
from xai_logic import shap_explaination, lime_explanation
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, Prediction
from datetime import timedelta
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
instance_dir = BASE_DIR / 'instance'
instance_dir.mkdir(exist_ok=True)

from functools import lru_cache
from xai_logic import shap_explaination, lime_explanation, HEART_FEATURES, DIABETES_FEATURES

DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'

ALLOWED_MODELS = {
    'heart': {'rf_heart', 'xgb_heart'},
    'diabetes': {'rf_diabetes', 'xgb_diabetes'},
}

@lru_cache(maxsize=None)
def load_train_data(csv_name, target_col):
    return pd.read_csv(DATA_DIR / csv_name).drop(columns=[target_col])

app = Flask(__name__)
app.secret_key = os.environ.get('KEY_FLASK', 'inzynier-2026-praca-wazne')

os.makedirs(app.instance_path, exist_ok=True)
default_db_path = f"sqlite:///{os.path.join(app.instance_path, 'db_xai_inzynier.db')}"

app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', default_db_path)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)
app.config['SESSION_REFRESH_EACH_REQUEST'] = True

db.init_app(app)

with app.app_context():
    db.create_all()

@app.route("/")
def home():
    return render_template('index.html')

# ==========================================   ROUTEY CHOROB SERCA   ===========================================

@app.route("/predict-heart", methods=['GET'])
def heart_predict():
    return render_template('predict-heart.html')

@app.route("/result-heart", methods=['POST'])
def result_heart():
    raw_data = request.form.to_dict()
    model = raw_data.pop('model', None)

    if model not in ALLOWED_MODELS['heart'] or set(raw_data) != set(HEART_FEATURES):
        return "Sprawdź poprawność wprowadzonych danych", 400

    try:
        patient_data = {k: float(v) if k == 'oldpeak' else int(v) for k, v in raw_data.items()}
    except (ValueError, TypeError):
        return "Sprawdź poprawność wprowadzonych danych", 400

    diesease_type = 'heart'
    x_train_heart = load_train_data('heart_clean.csv', 'target')
    model_path = MODELS_DIR / f'{model}.pkl'

    shap_desc, shap_risk, shap_prot, shap_chart, shap_pred = shap_explaination(model_path, patient_data, diesease_type, model)
    lime_desc, lime_risk, lime_prot, lime_chart, lime_pred = lime_explanation(model_path, patient_data, x_train_heart, diesease_type, model)

    final_pred = (shap_pred + lime_pred)/2
    model_name = 'Random Forest' if 'rf' in model else 'XGBoost'

    chart_s = url_for('static', filename=f'plots/{shap_chart}')
    chart_l = url_for('static', filename=f'plots/{lime_chart}')

    # zapis predykcji dla zalogowanego uzytkownika

    if 'user_id' in session:
        new_prediction = Prediction(
            user_id=session['user_id'],
            disease_type=diesease_type,
            model_name=model_name,
            prediction_result=final_pred,

            shap_description=shap_desc,
            shap_chart=shap_chart,
            shap_risk=json.dumps(shap_risk) if isinstance(shap_risk, list) else shap_risk,
            shap_prot=json.dumps(shap_prot) if isinstance(shap_prot, list) else shap_prot,
            shap_pred=shap_pred,

            lime_description=lime_desc,
            lime_chart=lime_chart,
            lime_risk=json.dumps(lime_risk) if isinstance(lime_risk, list) else lime_risk,
            lime_prot=json.dumps(lime_prot) if isinstance(lime_prot, list) else lime_prot,
            lime_pred=lime_pred
        )
        new_prediction.set_patient_data(patient_data)

        db.session.add(new_prediction)
        db.session.commit()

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

# ===========================================   ROUTEY CUKRZYCY   ===========================================

@app.route("/predict-diabetes", methods=['GET'])
def diabetes_predict():
    return render_template('predict-diabetes.html')

@app.route("/result-diabetes", methods=['POST'])
def result_diabetes():
    raw_data = request.form.to_dict()
    model = raw_data.pop('model', None)

    if model not in ALLOWED_MODELS['diabetes'] or set(raw_data) != set(DIABETES_FEATURES):
        return "Sprawdź poprawność wprowadzonych danych", 400

    try:
        patient_data = {k: float(v) for k, v in raw_data.items()}
    except (ValueError, TypeError):
        return "Sprawdź poprawność wprowadzonych danych", 400

    diesease_type = 'diabetes'
    x_train_diabetes = load_train_data('diabetes.csv', 'Diabetes_012')
    model_path = MODELS_DIR / f'{model}.pkl'

    shap_desc, shap_risk, shap_prot, shap_chart, shap_pred = shap_explaination(model_path, patient_data, diesease_type, model)
    lime_desc, lime_risk, lime_prot, lime_chart, lime_pred = lime_explanation(model_path, patient_data, x_train_diabetes, diesease_type, model)

    final_pred = (shap_pred + lime_pred)/2
    model_name = 'Random Forest' if 'rf' in model else 'XGBoost'

    chart_s = url_for('static', filename=f'plots/{shap_chart}')
    chart_l = url_for('static', filename=f'plots/{lime_chart}')

    # zapis predykcji dla zalogowanego uzytkownika

    if 'user_id' in session:
        new_prediction = Prediction(
            user_id=session['user_id'],
            disease_type=diesease_type,
            model_name=model_name,
            prediction_result=final_pred,

            shap_description=shap_desc,
            shap_chart=shap_chart,
            shap_risk=json.dumps(shap_risk) if isinstance(shap_risk, list) else shap_risk,
            shap_prot=json.dumps(shap_prot) if isinstance(shap_prot, list) else shap_prot,
            shap_pred=shap_pred,

            lime_description=lime_desc,
            lime_chart=lime_chart,
            lime_risk=json.dumps(lime_risk) if isinstance(lime_risk, list) else lime_risk,
            lime_prot=json.dumps(lime_prot) if isinstance(lime_prot, list) else lime_prot,
            lime_pred=lime_pred
        )
        new_prediction.set_patient_data(patient_data)

        db.session.add(new_prediction)
        db.session.commit()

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

# ===========================================   ROUTEY SESYJNE   ===========================================

@app.route("/login", methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('home'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if not user or not check_password_hash(user.password_hash, password):
            flash("Nieprawidłowy login lub hasło", "error")
            return redirect(url_for('login'))

        session['user_id'] = user.id
        session['username'] = user.username
        session.permanent = True

        return redirect(url_for('home'))

    return render_template('login-page.html')

@app.route("/register", methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        flash("Jesteś już zalogowany!", "info")
        return redirect(url_for('home'))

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
    session.pop('user_id', None)
    session.pop('username', None)
    return redirect(url_for('home'))

# ===========================================   ROUTEY PROFILU UZYTKOWNIKA   ===========================================

@app.route("/my-profile")
def my_profile():
    if 'user_id' not in session:
        flash("Zaloguj sie, aby zobaczyć swój profil", "error")
        return redirect(url_for('home'))

    user = db.session.get(User, session['user_id'])

    if not user:
        session.clear()
        flash("Wysąpił błąd, zaloguj sie ponownie", "error")
        return redirect(url_for('login'))

    user_predictions = user.predictions

    return render_template('my-profile.html', predictions=user_predictions)

@app.route("/report-details/<int:pred_id>")
def report_details(pred_id):
    if 'user_id' not in session:
        flash("Zaloguj się, aby zobaczyć szczegóły raporu", "error")
        return redirect(url_for('login'))

    pred = Prediction.query.filter_by(id=pred_id, user_id=session['user_id']).first_or_404()

    template_name = 'report-diabetes.html' if pred.disease_type == 'diabetes' else 'report-heart.html'

    chart_s = url_for('static', filename=f'plots/{pred.shap_chart}') if pred.shap_chart else ''
    chart_l = url_for('static', filename=f'plots/{pred.lime_chart}') if pred.lime_chart else ''

    shap_risk_list = json.loads(pred.shap_risk) if pred.shap_risk else []
    shap_prot_list = json.loads(pred.shap_prot) if pred.shap_prot else []
    lime_risk_list = json.loads(pred.lime_risk) if pred.lime_risk else []
    lime_prot_list = json.loads(pred.lime_prot) if pred.lime_prot else []

    return render_template(template_name,
                           selected_model_name=pred.model_name,

                           shap_description=pred.shap_description,
                           shap_chart=chart_s,
                           shap_risk=shap_risk_list,
                           shap_prot=shap_prot_list,
                           shap_pred=pred.shap_pred,

                           lime_description=pred.lime_description,
                           lime_chart=chart_l,
                           lime_risk=lime_risk_list,
                           lime_prot=lime_prot_list,
                           lime_pred=pred.lime_pred
                           )