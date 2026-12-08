from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / 'data' / 'heart.csv'
CLEAN_PATH = BASE_DIR / 'data' / 'heart_clean.csv'

# dane heart.csv-> formularz
CP_MAP = {
    3: 0,  # typowy ból dławicowy
    1: 1,  # atypowy ból dławicowy
    2: 2,  # ból niedławicowy
    0: 3,  # bezobjawowy
}
RESTECG_MAP = {
    1: 0,  # norma
    2: 1,  # nieprawidlowosci ST-T
    0: 2,  # przerost lewej komory
}
SLOPE_MAP = {
    2: 0,  # rosnące
    1: 1,  # plaskie
    0: 2,  # opadajace
}
THAL_MAP = {
    2: 0,  # norma
    1: 1,  # ubytek staly
    3: 2,  # ubytek odwracalny 0 = brak danych
}

RECODE = {'cp': CP_MAP, 'restecg': RESTECG_MAP, 'slope': SLOPE_MAP, 'thal': THAL_MAP}

# przykladowe wiersze
CLEVELAND_FIRST_5 = [
    (63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6, 0),
    (67, 1, 4, 160, 286, 0, 2, 108, 1, 1.5, 2, 3, 3, 2),
    (67, 1, 4, 120, 229, 0, 2, 129, 1, 2.6, 2, 2, 7, 1),
    (37, 1, 3, 130, 250, 0, 0, 187, 0, 3.5, 3, 0, 3, 0),
    (41, 0, 2, 130, 204, 0, 2, 172, 0, 1.4, 1, 0, 3, 0),
]

UCI_TO_FORM = {
    'cp': {1: 0, 2: 1, 3: 2, 4: 3},
    'restecg': {0: 0, 1: 1, 2: 2},
    'slope': {1: 0, 2: 1, 3: 2},
    'thal': {3: 0, 6: 1, 7: 2},
}
COLUMNS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang',
           'oldpeak', 'slope', 'ca', 'thal']

DIABETES_PATH = BASE_DIR / 'data' / 'diabetes.csv'
DIABETES_TARGET = 'Diabetes_012'  # 0: brak, 1: prediabetes, 2: cukrzyca
BINARY = ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity',
          'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex']

# Dopuszczalne zakresy
DIABETES_RANGES = {
    **{c: (0, 1) for c in BINARY},
    'GenHlth': (1, 5),      # 1: najlepsze .. 5: najgorsze
    'MentHlth': (0, 30),    # dni zlego stanu psychicznego (0-30)
    'PhysHlth': (0, 30),    # dni zlego stanu fizycznego (0-30)
    'Age': (1, 13),         # kategorie wiekowe (1: 18-24 .. 13: 80+)
    'Education': (1, 6),    # poziom wyksztalcenia (1-6)
    'Income': (1, 8),       # przedzial dochodow (1-8)
    'BMI': (10, 100),
}


def validate_diabetes(df):
    """
    Waliduje diabetes bez zmiany w rekordach 

    :param df: ramka danych z surowym zbiorem cukrzycy
    :return: słownik ze statystykami liczności klas i cech
    :raises ValueError: gdy wykryto braki, złe klasy lub wartości spoza zakresu
    """
    features = [c for c in df.columns if c != DIABETES_TARGET]
    errors = []
    if df.isna().any().any():
        errors.append("wykryto brakujace wartosci")

    if sorted(df[DIABETES_TARGET].unique().tolist()) != [0.0, 1.0, 2.0]:
        errors.append(f"nieoczekiwane klasy: {sorted(df[DIABETES_TARGET].unique().tolist())}")
    missing_cols = [c for c in DIABETES_RANGES if c not in df.columns]

    if missing_cols:
        errors.append(f"brak kolumn: {missing_cols}")

    for column, (low, high) in DIABETES_RANGES.items():
        if column in df.columns:
            outside = int(((df[column] < low) | (df[column] > high)).sum())

            if outside:
                errors.append(f"kolumna '{column}': {outside} wartości poza zakresem {low}-{high}")

    if errors:
        raise ValueError("Walidacja zbioru cukrzycy nie powiodła się: " + "; ".join(errors))

    counts = df[DIABETES_TARGET].value_counts().sort_index()

    return {
        'rekordy_w_pliku': len(df),
        'liczba_cech': len(features),
        'rekordy_powtarzajace_sie': int(df.duplicated().sum()),
        'klasa_0_brak_cukrzycy': int(counts[0.0]),
        'klasa_1_stan_przedcukrzycowy': int(counts[1.0]),
        'klasa_2_cukrzyca': int(counts[2.0]),
    }


def prepare_heart(df):
    """
    czyszczenie heart.csv

    :param df: surowa ramka danych ze zbioru Heart Disease
    :return: krotka (df_clean, stats) z oczyszczonymi danymi i słownikiem statystyk
    :raises ValueError: gdy w rekodowanych kolumnach wystąpią nieznane wartości
    """
    stats = {
            'surowe_rekordy_w_pliku': len(df),
            'surowe_rekordy_powtarzajace_sie': int(df.duplicated().sum()),
            'surowe_klasa_0': int((df['target'] == 0).sum()),
            'surowe_klasa_1': int((df['target'] == 1).sum()),
            'surowe_braki_jawne_nan': int(df.isna().sum().sum()),
            'surowe_braki_ca_4': int((df['ca'] == 4).sum()),
            'surowe_braki_thal_0': int((df['thal'] == 0).sum()),
        }

    df = df.drop_duplicates()
    stats['rekordy_unikalne'] = len(df)

    missing = (df['ca'] == 4) | (df['thal'] == 0)
    stats['usuniete_z_kodem_braku'] = int(missing.sum())
    df = df[~missing].copy()

    for column, mapping in RECODE.items():
        recoded = df[column].map(mapping)
        if recoded.isna().any():
            bad = sorted(df.loc[recoded.isna(), column].unique().tolist())
            raise ValueError(f"Nieoczekiwane wartości w kolumnie '{column}': {bad}")
        df[column] = recoded.astype(int)

    df['target'] = 1 - df['target']  # 0 = brak choroby, 1 = choroba
    df = df.reset_index(drop=True)

    stats['rekordy_po_przygotowaniu'] = len(df)
    stats['klasa_0_brak_choroby'] = int((df['target'] == 0).sum())
    stats['klasa_1_choroba'] = int((df['target'] == 1).sum())
    return df, stats


def verify_against_cleveland(clean):
    """
    weryfikacja poprawnosci z przykladowymi wartosciami

    :param clean: oczyszczone dane Heart Disease
    :return: None
    :raises AssertionError: gdy dane roznia sie od oryginalnych
    """
    for rec in CLEVELAND_FIRST_5:
        age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, num = rec
        found = clean[(clean['age'] == age) & (clean['chol'] == chol) &
                      (clean['thalach'] == thalach) & (clean['trestbps'] == trestbps)]
        assert len(found) == 1, f"Rekord Cleveland (wiek {age}, chol {chol}) znaleziono {len(found)} razy"
        row = found.iloc[0]
        expected = {
            'sex': sex, 'fbs': fbs, 'exang': exang, 'oldpeak': oldpeak, 'ca': ca,
            'cp': UCI_TO_FORM['cp'][cp], 'restecg': UCI_TO_FORM['restecg'][restecg],
            'slope': UCI_TO_FORM['slope'][slope], 'thal': UCI_TO_FORM['thal'][thal],
            'target': 1 if num > 0 else 0,
        }
        for column, value in expected.items():
            assert row[column] == value, (
                f"Rekord (wiek {age}, chol {chol}): kolumna '{column}' = {row[column]}, oczekiwano {value}")


def main():
    if not RAW_PATH.exists():
        raise SystemExit(f"Brak pliku źródłowego: {RAW_PATH}")

    clean, stats = prepare_heart(pd.read_csv(RAW_PATH))
    verify_against_cleveland(clean)
    clean.to_csv(CLEAN_PATH, index=False)

    print("Przygotowanie danych Heart Disease")

    for name, value in stats.items():
        print(f"  {name}: {value}")
    print("Kontrola względem rekordów Cleveland: OK")
    print(f"Zapisano: {CLEAN_PATH}")

    if not DIABETES_PATH.exists():
        raise SystemExit(f"Brak pliku: {DIABETES_PATH}")
    
    print("\nWalidacja danych Diabetes Health Indicators (bez zmian w rekordach)")

    for name, value in validate_diabetes(pd.read_csv(DIABETES_PATH)).items():
        print(f"  {name}: {value}")

    print("Walidacja cukrzycy: OK")


if __name__ == '__main__':
    main()
