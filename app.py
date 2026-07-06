from flask import Flask, render_template, request, url_for
from xai_logic import shap_explaination, lime_explanation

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

    shap_desc, shap_risk, shap_prot, shap_chart = shap_explaination(f'models/{model}.pkl', patient_data, 'heart', model)

    return render_template('result-heart.html',
                           shap_description = shap_desc,
                           shap_chart = url_for('static', filename=f'plots/{shap_chart}'),
                           shap_risk_1 = shap_risk[0], shap_risk_2 = shap_risk[1], shap_risk_3 = shap_risk[2],
                           shap_prot_1=shap_prot[0], shap_prot_2=shap_prot[1], shap_prot_3=shap_prot[2],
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