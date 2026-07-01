from flask import Flask, render_template, request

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

    try:
        for key, value in raw_data.items():
            if key == 'oldpeak':
                patient_data[key] = float(value)
            else:
                patient_data[key] = int(value)

    except (ValueError, TypeError):
            return "Sprawdź poprawność wprowadzonych danych", 400

    return "ok"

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