from pathlib import Path

import pandas as pd
import pytest

from scripts.prepare_data import (prepare_heart, verify_against_cleveland, validate_diabetes,
                                  RAW_PATH, DIABETES_PATH)
from xai_logic import HEART_FEATURES


@pytest.fixture(scope='module')
def raw():
    return pd.read_csv(RAW_PATH)


@pytest.fixture(scope='module')
def prepared(raw):
    return prepare_heart(raw)


def test_row_counts(prepared):
    clean, stats = prepared
    assert stats['rekordy_w_pliku'] == 1025
    assert stats['rekordy_unikalne'] == 302
    assert stats['usuniete_z_kodem_braku'] == 6
    assert len(clean) == 296
    assert not clean.duplicated().any()


def test_columns_and_order(prepared):
    clean, _ = prepared
    assert list(clean.columns) == HEART_FEATURES + ['target']


def test_no_missing_codes_left(prepared):
    clean, _ = prepared
    assert (clean['ca'] <= 3).all()
    assert clean['thal'].between(0, 2).all()


def test_value_ranges_match_form(prepared):
    clean, _ = prepared
    assert clean['cp'].between(0, 3).all()
    assert clean['restecg'].between(0, 2).all()
    assert clean['slope'].between(0, 2).all()
    assert set(clean['target'].unique()) == {0, 1}


def test_matches_original_cleveland_records(prepared):
    clean, _ = prepared
    verify_against_cleveland(clean)


def test_target_direction_is_clinically_sensible(prepared):
    clean, _ = prepared
    means = clean.groupby('target')[['oldpeak', 'ca', 'exang', 'thalach']].mean()
    assert means.loc[1, 'oldpeak'] > means.loc[0, 'oldpeak']
    assert means.loc[1, 'ca'] > means.loc[0, 'ca']
    assert means.loc[1, 'exang'] > means.loc[0, 'exang']
    assert means.loc[1, 'thalach'] < means.loc[0, 'thalach']


def test_classes_are_reasonably_balanced(prepared):
    clean, _ = prepared
    assert clean['target'].value_counts(normalize=True).min() > 0.4


def test_input_is_not_modified(raw):
    before = raw.copy()
    prepare_heart(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_unexpected_category_raises(raw):
    broken = raw.copy()
    broken.loc[0, 'cp'] = 9
    with pytest.raises(ValueError):
        prepare_heart(broken)


# --- zbiór cukrzycy ---

@pytest.fixture(scope='module')
def diabetes():
    return pd.read_csv(DIABETES_PATH)


def test_diabetes_passes_validation(diabetes):
    stats = validate_diabetes(diabetes)
    assert stats['rekordy_w_pliku'] == 253680
    assert stats['liczba_cech'] == 21
    assert stats['klasa_0_brak_cukrzycy'] + stats['klasa_1_stan_przedcukrzycowy'] + stats['klasa_2_cukrzyca'] == 253680


def test_diabetes_validation_does_not_modify_data(diabetes):
    before = diabetes.copy()
    validate_diabetes(diabetes)
    pd.testing.assert_frame_equal(diabetes, before)


def test_diabetes_out_of_range_value_raises(diabetes):
    broken = diabetes.copy()
    broken.loc[0, 'Age'] = 99
    with pytest.raises(ValueError):
        validate_diabetes(broken)


def test_diabetes_missing_value_raises(diabetes):
    broken = diabetes.copy()
    broken.loc[0, 'BMI'] = None
    with pytest.raises(ValueError):
        validate_diabetes(broken)


def test_diabetes_unexpected_class_raises(diabetes):
    broken = diabetes.copy()
    broken.loc[0, 'Diabetes_012'] = 3.0
    with pytest.raises(ValueError):
        validate_diabetes(broken)
