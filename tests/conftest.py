import os

os.environ['DATABASE_URL'] = 'sqlite:///:memory:'

import pytest

import xai_logic
from app import app as flask_app
from models import db

flask_app.config['TESTING'] = True


@pytest.fixture
def plots_dir(tmp_path, monkeypatch):
    """Wykresy SHAP/LIME trafiają do katalogu tymczasowego, a nie do static/plots."""
    monkeypatch.setattr(xai_logic, 'PLOTS_DIR', tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def _isolate_plots(plots_dir):
    yield


@pytest.fixture
def clean_db():
    """Czysta baza w pamięci dla każdego testu."""
    with flask_app.app_context():
        db.drop_all()
        db.create_all()
    yield
    with flask_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture
def app_ctx(clean_db):
    with flask_app.app_context():
        yield


@pytest.fixture
def client(clean_db):
    with flask_app.test_client() as c:
        yield c
