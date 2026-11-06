import pytest

from app import app as flask_app
from models import db, User, Prediction


# --- dane testowe ---

def heart_data():
    return {
        'age': 60, 'sex': 1, 'cp': 0, 'trestbps': 140, 'chol': 260, 'fbs': 0,
        'restecg': 1, 'thalach': 145, 'exang': 1, 'oldpeak': 2.0, 'slope': 1,
        'ca': 1, 'thal': 2, 'model': 'rf_heart',
    }


def diabetes_data():
    return {
        'HighBP': 1.0, 'HighChol': 0.0, 'CholCheck': 1.0, 'BMI': 27.0, 'Smoker': 0.0,
        'Stroke': 0.0, 'HeartDiseaseorAttack': 0.0, 'PhysActivity': 1.0, 'Fruits': 1.0,
        'Veggies': 1.0, 'HvyAlcoholConsump': 0.0, 'AnyHealthcare': 1.0, 'NoDocbcCost': 0.0,
        'GenHlth': 2.0, 'MentHlth': 0.0, 'PhysHlth': 0.0, 'DiffWalk': 0.0, 'Sex': 0.0,
        'Age': 11.0, 'Education': 3.0, 'Income': 6.0, 'model': 'rf_diabetes',
    }


def register(client, username='tester', password='haslo123', confirm=None):
    return client.post('/register', data={
        'username': username,
        'password': password,
        'password_confirm': password if confirm is None else confirm,
    })


def login(client, username='tester', password='haslo123'):
    return client.post('/login', data={'username': username, 'password': password})


def register_and_login(client, username='tester', password='haslo123'):
    register(client, username, password)
    return login(client, username, password)


def add_prediction(user_id, disease_type='heart'):
    """Wstawia gotową predykcję do bazy, bez uruchamiania modeli."""
    pred = Prediction(
        user_id=user_id,
        disease_type=disease_type,
        model_name='Random Forest',
        prediction_result=60.0,
        shap_description='opis shap', shap_chart=None,
        shap_risk='["a - (wpływ: +0.10)"]', shap_prot='[]', shap_pred=60.0,
        lime_description='opis lime', lime_chart=None,
        lime_risk='[]', lime_prot='["b - (wpływ: -0.10)"]', lime_pred=60.0,
    )
    pred.set_patient_data({'age': 60})
    db.session.add(pred)
    db.session.commit()
    return pred.id


# --- strony statyczne ---

@pytest.mark.parametrize('url', ['/', '/predict-heart', '/predict-diabetes', '/login', '/register'])
def test_pages_load(client, url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize('url', ['/report-heart', '/report-diabetes'])
def test_report_without_session_redirects(client, url):
    response = client.get(url)
    assert response.status_code == 302
    assert '/predict-' in response.headers['Location']


# --- heart: walidacja ---

def test_heart_incomplete_form(client):
    assert client.post('/result-heart', data={'age': 50}).status_code == 400


def test_heart_missing_model(client):
    data = heart_data()
    data.pop('model')
    assert client.post('/result-heart', data=data).status_code == 400


@pytest.mark.parametrize('bad_model', ['', 'rf_diabetes', '../app', 'nieistniejacy'])
def test_heart_rejects_unknown_model(client, bad_model):
    data = heart_data()
    data['model'] = bad_model
    assert client.post('/result-heart', data=data).status_code == 400


def test_heart_missing_feature(client):
    data = heart_data()
    data.pop('chol')
    assert client.post('/result-heart', data=data).status_code == 400


def test_heart_unexpected_feature(client):
    data = heart_data()
    data['hack'] = 1
    assert client.post('/result-heart', data=data).status_code == 400


def test_heart_non_numeric_value(client):
    data = heart_data()
    data['age'] = 'abc'
    assert client.post('/result-heart', data=data).status_code == 400


# --- diabetes: walidacja ---

def test_diabetes_incomplete_form(client):
    assert client.post('/result-diabetes', data={'HighBP': 1}).status_code == 400


def test_diabetes_missing_model(client):
    data = diabetes_data()
    data.pop('model')
    assert client.post('/result-diabetes', data=data).status_code == 400


@pytest.mark.parametrize('bad_model', ['', 'rf_heart', '../app', 'nieistniejacy'])
def test_diabetes_rejects_unknown_model(client, bad_model):
    data = diabetes_data()
    data['model'] = bad_model
    assert client.post('/result-diabetes', data=data).status_code == 400


def test_diabetes_non_numeric_value(client):
    data = diabetes_data()
    data['BMI'] = 'abc'
    assert client.post('/result-diabetes', data=data).status_code == 400


# --- predykcje (uruchamiają prawdziwe modele, SHAP i LIME) ---

@pytest.mark.slow
@pytest.mark.parametrize('model', ['rf_heart', 'xgb_heart'])
def test_heart_prediction_flow(client, model):
    data = heart_data()
    data['model'] = model
    response = client.post('/result-heart', data=data, follow_redirects=True)
    assert response.status_code == 200
    assert response.request.path == '/report-heart'


@pytest.mark.slow
@pytest.mark.parametrize('model', ['rf_diabetes', 'xgb_diabetes'])
def test_diabetes_prediction_flow(client, model):
    data = diabetes_data()
    data['model'] = model
    response = client.post('/result-diabetes', data=data, follow_redirects=True)
    assert response.status_code == 200
    assert response.request.path == '/report-diabetes'


@pytest.mark.slow
def test_anonymous_prediction_is_not_saved(client):
    client.post('/result-heart', data=heart_data())
    with flask_app.app_context():
        assert Prediction.query.count() == 0


@pytest.mark.slow
def test_logged_in_prediction_is_saved(client):
    register_and_login(client)
    assert client.post('/result-heart', data=heart_data()).status_code == 302

    with flask_app.app_context():
        preds = Prediction.query.all()
        assert len(preds) == 1
        pred = preds[0]
        assert pred.disease_type == 'heart'
        assert 0 <= pred.prediction_result <= 100
        assert pred.get_patient_data()['age'] == 60
        pred_id = pred.id

    assert client.get('/my-profile').status_code == 200
    assert client.get(f'/report-details/{pred_id}').status_code == 200


# --- rejestracja i logowanie ---

def test_register_creates_user_with_hashed_password(client):
    response = register(client)
    assert response.status_code == 302
    assert '/login' in response.headers['Location']
    with flask_app.app_context():
        user = User.query.filter_by(username='tester').first()
        assert user is not None
        assert user.password_hash != 'haslo123'


def test_register_password_mismatch(client):
    response = register(client, confirm='inne')
    assert response.status_code == 302
    assert '/register' in response.headers['Location']
    with flask_app.app_context():
        assert User.query.count() == 0


def test_register_duplicate_username(client):
    register(client)
    register(client)
    with flask_app.app_context():
        assert User.query.count() == 1


def test_login_success_sets_session(client):
    register(client)
    response = login(client)
    assert response.status_code == 302
    with client.session_transaction() as sess:
        assert 'user_id' in sess
        assert sess['username'] == 'tester'


def test_login_wrong_password(client):
    register(client)
    response = login(client, password='zle')
    assert response.status_code == 302
    assert '/login' in response.headers['Location']
    with client.session_transaction() as sess:
        assert 'user_id' not in sess


def test_login_unknown_user(client):
    response = login(client, username='nikt')
    assert response.status_code == 302
    with client.session_transaction() as sess:
        assert 'user_id' not in sess


def test_logout_clears_session(client):
    register_and_login(client)
    assert client.get('/logout').status_code == 302
    with client.session_transaction() as sess:
        assert 'user_id' not in sess


def test_logged_in_user_is_redirected_from_login_and_register(client):
    register_and_login(client)
    assert client.get('/login').status_code == 302
    assert client.get('/register').status_code == 302


# --- profil i szczegóły raportu ---

def test_profile_requires_login(client):
    assert client.get('/my-profile').status_code == 302


def test_profile_for_logged_in_user(client):
    register_and_login(client)
    assert client.get('/my-profile').status_code == 200


def test_report_details_requires_login(client):
    response = client.get('/report-details/1')
    assert response.status_code == 302
    assert '/login' in response.headers['Location']


@pytest.mark.parametrize('disease_type', ['heart', 'diabetes'])
def test_report_details_for_owner(client, disease_type):
    register_and_login(client)
    with flask_app.app_context():
        user = User.query.filter_by(username='tester').first()
        pred_id = add_prediction(user.id, disease_type)
    assert client.get(f'/report-details/{pred_id}').status_code == 200


def test_report_details_of_other_user_returns_404(client):
    register(client, 'anna')
    with flask_app.app_context():
        anna = User.query.filter_by(username='anna').first()
        pred_id = add_prediction(anna.id)

    register_and_login(client, 'bartek')
    assert client.get(f'/report-details/{pred_id}').status_code == 404


def test_report_details_nonexistent_returns_404(client):
    register_and_login(client)
    assert client.get('/report-details/9999').status_code == 404
