import pytest
from sqlalchemy.exc import IntegrityError

from models import db, User, Prediction


def make_user(username='anna'):
    user = User(username=username, password_hash='hash')
    db.session.add(user)
    db.session.commit()
    return user


def test_user_and_prediction_relationship(app_ctx):
    user = make_user()

    pred = Prediction(user_id=user.id, disease_type='heart', prediction_result=55.5, model_name='XGBoost')
    pred.set_patient_data({'age': 50, 'oldpeak': 1.2})
    db.session.add(pred)
    db.session.commit()

    assert user.predictions == [pred]
    assert pred.user is user
    assert pred.created_at is not None
    assert user.created_at is not None


def test_patient_data_roundtrip(app_ctx):
    pred = Prediction()
    data = {'age': 50, 'oldpeak': 1.2, 'sex': 1}
    pred.set_patient_data(data)
    assert pred.get_patient_data() == data


def test_username_must_be_unique(app_ctx):
    make_user('anna')
    db.session.add(User(username='anna', password_hash='inny'))
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()


def test_prediction_requires_patient_data(app_ctx):
    user = make_user()
    db.session.add(Prediction(user_id=user.id, disease_type='heart', prediction_result=1.0, model_name='XGBoost'))
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()
