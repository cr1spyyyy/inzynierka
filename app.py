from flask import Flask, render_template

app = Flask(__name__)

@app.route("/")
def home():
    return render_template('index.html')

@app.route("/predict-heart")
def heart_predict():
    return "predict heart"


@app.route("/predict-diabetes")
def diabetes_predict():
    return "predict diabetes"

@app.route("/login")
def login():
    return "login page"

@app.route("/register")
def register():
    return "register page"