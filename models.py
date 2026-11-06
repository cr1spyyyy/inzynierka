from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timezone
import json

db = SQLAlchemy()

class User(db.Model):
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    predictions = db.relationship('Prediction', backref='user', lazy=True)

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    disease_type = db.Column(db.String(20), nullable=False)
    prediction_result = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    patient_data_raw = db.Column(db.Text, nullable=False)
    model_name = db.Column(db.String(50), nullable=False)

    shap_description = db.Column(db.Text, nullable=True)
    shap_chart = db.Column(db.String(255), nullable=True)
    shap_risk = db.Column(db.Text, nullable=True)
    shap_prot = db.Column(db.Text, nullable=True)
    shap_pred = db.Column(db.Float, nullable=True)

    lime_description = db.Column(db.Text, nullable=True)
    lime_chart = db.Column(db.String(255), nullable=True)
    lime_risk = db.Column(db.Text, nullable=True)
    lime_prot = db.Column(db.Text, nullable=True)
    lime_pred = db.Column(db.Float, nullable=True)

    def set_patient_data(self, data_dict):
        self.patient_data_raw = json.dumps(data_dict)

    def get_patient_data(self):
        return json.loads(self.patient_data_raw)

    def __repr__(self):
        return f'<Prediction {self.disease_type} - {self.prediction_result}%>'