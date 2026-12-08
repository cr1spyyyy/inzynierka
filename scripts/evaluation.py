import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
)

# Ustawienia wykresów
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def get_models():
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=234)
    xgb = XGBClassifier(n_estimators=100, max_depth=4, eval_metric='logloss', random_state=234)
    return rf, xgb

# ==============================================================================
# TABELA 3.3: Wpływ powtórzonych rekordów (Heart Disease: surowy vs czysty)
# ==============================================================================
print("=" * 60)
print("TABELA 3.3: Wpływ powtórzonych rekordów (Heart Disease)")
print("=" * 60)

for label, path in [("Plik źródłowy (bez deduplikacji)", "data/heart.csv"),
                    ("Po deduplikacji i usunięciu braków", "data/heart_clean.csv")]:
    df = pd.read_csv(path)
    X, y = df.drop(columns=['target']), df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1234, stratify=y
    )
    rf, xgb = get_models()
    rf.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    acc_rf = accuracy_score(y_test, rf.predict(X_test)) * 100
    acc_xgb = accuracy_score(y_test, xgb.predict(X_test)) * 100
    print(f"{label} (N={len(df)}): RF = {acc_rf:.1f}% | XGBoost = {acc_xgb:.1f}%")

# ==============================================================================
# TABELA 3.7 i 3.8: Wyniki dla choroby serca (Test 20% + 5-fold CV)
# ==============================================================================
print("\n" + "=" * 60)
print("TABELA 3.7: Wyniki klasyfikacji choroby serca (zbiór testowy)")
print("=" * 60)

df_heart = pd.read_csv("data/heart_clean.csv")
Xh, yh = df_heart.drop(columns=['target']), df_heart['target']
Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    Xh, yh, test_size=0.2, random_state=1234, stratify=yh
)

rf_h, xgb_h = get_models()
rf_h.fit(Xh_train, yh_train)
xgb_h.fit(Xh_train, yh_train)

for name, model in [("Random Forest", rf_h), ("XGBoost", xgb_h)]:
    y_pred = model.predict(Xh_test)
    y_prob = model.predict_proba(Xh_test)[:, 1]
    print(
        f"{name:14s} | Acc: {accuracy_score(yh_test, y_pred)*100:.1f}% | "
        f"Prec: {precision_score(yh_test, y_pred)*100:.1f}% | "
        f"Rec: {recall_score(yh_test, y_pred)*100:.1f}% | "
        f"F1: {f1_score(yh_test, y_pred)*100:.1f}% | "
        f"AUC: {roc_auc_score(yh_test, y_prob):.3f}"
    )

print("\n" + "=" * 60)
print("TABELA 3.8: 5-krotna walidacja krzyżowa (Heart Disease, N=296)")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1234)
for name, model in [("Random Forest", get_models()[0]), ("XGBoost", get_models()[1])]:
    scores = cross_validate(model, Xh, yh, cv=cv, scoring=['accuracy', 'roc_auc'])
    acc_mean, acc_std = scores['test_accuracy'].mean() * 100, scores['test_accuracy'].std() * 100
    auc_mean, auc_std = scores['test_roc_auc'].mean(), scores['test_roc_auc'].std()
    print(f"{name:14s} | Acc: {acc_mean:.1f} ± {acc_std:.1f}% | AUC: {auc_mean:.3f} ± {auc_std:.3f}")

# ==============================================================================
# TABELA 3.9: Wyniki klasyfikacji cukrzycy (zbiór testowy)
# ==============================================================================
print("\n" + "=" * 60)
print("TABELA 3.9: Wyniki klasyfikacji cukrzycy (zbiór testowy)")
print("=" * 60)

df_diab = pd.read_csv("data/diabetes.csv")
Xd, yd = df_diab.drop(columns=['Diabetes_012']), df_diab['Diabetes_012'].astype(int)
Xd_train, Xd_test, yd_train, yd_test = train_test_split(
    Xd, yd, test_size=0.2, random_state=1234, stratify=yd
)

rf_d, xgb_d = get_models()
rf_d.fit(Xd_train, yd_train)
xgb_d.fit(Xd_train, yd_train)

# Binarny target dla klasy 2 (cukrzyca vs reszta) do wyliczenia AUC klasy 2
yd_test_c2 = (yd_test == 2).astype(int)

for name, model in [("Random Forest", rf_d), ("XGBoost", xgb_d)]:
    y_pred = model.predict(Xd_test)
    y_prob_c2 = model.predict_proba(Xd_test)[:, 2]

    acc = accuracy_score(yd_test, y_pred) * 100
    f1_mac = f1_score(yd_test, y_pred, average='macro')
    prec_c2 = precision_score(yd_test, y_pred, labels=[2], average='macro', zero_division=0) * 100
    rec_c2 = recall_score(yd_test, y_pred, labels=[2], average='macro', zero_division=0) * 100
    auc_c2 = roc_auc_score(yd_test_c2, y_prob_c2)

    print(
        f"{name:14s} | Acc: {acc:.2f}% | F1(makro): {f1_mac:.3f} | "
        f"Prec(c2): {prec_c2:.1f}% | Rec(c2): {rec_c2:.1f}% | AUC(c2): {auc_c2:.3f}"
    )

# ==============================================================================
# RYSUNEK 3.3: Macierze pomyłek (siatka 2x2)
# ==============================================================================
fig_cm, axes_cm = plt.subplots(2, 2, figsize=(10.5, 9), dpi=300)
fig_cm.patch.set_facecolor('white')

# Wiersz 0: Heart Disease
for idx, (title, model) in enumerate([("Random Forest – Choroba serca", rf_h), ("XGBoost – Choroba serca", xgb_h)]):
    cm = confusion_matrix(yh_test, model.predict(Xh_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Brak (0)', 'Choroba (1)'])
    disp.plot(ax=axes_cm[0, idx], cmap='Blues', colorbar=False, values_format='d')
    axes_cm[0, idx].set_title(title, fontsize=10.5, fontweight='bold', pad=10)
    axes_cm[0, idx].set_xlabel('Klasa przewidziana')
    axes_cm[0, idx].set_ylabel('Klasa rzeczywista')

# Wiersz 1: Diabetes
for idx, (title, model) in enumerate([("Random Forest – Cukrzyca", rf_d), ("XGBoost – Cukrzyca", xgb_d)]):
    cm = confusion_matrix(yd_test, model.predict(Xd_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Brak (0)', 'Przedcukr. (1)', 'Cukrzyca (2)'])
    disp.plot(ax=axes_cm[1, idx], cmap='Blues', colorbar=False, values_format='d')
    axes_cm[1, idx].set_title(title, fontsize=10.5, fontweight='bold', pad=10)
    axes_cm[1, idx].set_xlabel('Klasa przewidziana')
    axes_cm[1, idx].set_ylabel('Klasa rzeczywista')

plt.tight_layout(pad=2.2)
plt.savefig('rysunek_3_3.png', dpi=300, bbox_inches='tight')
print("\nZapisano wykres: rysunek_3_3.png")

# ==============================================================================
# RYSUNEK 3.4: Krzywe ROC (Heart Disease + Diabetes klasa 2)
# ==============================================================================
fig_roc, axes_roc = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
fig_roc.patch.set_facecolor('white')

# (a) Heart Disease
for name, model, color in [("Random Forest", rf_h, '#4C72B0'), ("XGBoost", xgb_h, '#C44E52')]:
    y_prob = model.predict_proba(Xh_test)[:, 1]
    fpr, tpr, _ = roc_curve(yh_test, y_prob)
    auc_val = roc_auc_score(yh_test, y_prob)
    axes_roc[0].plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})', color=color, lw=2)

axes_roc[0].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6, label='Klasyfikator losowy (AUC = 0.500)')
axes_roc[0].set_title('(a) Krzywe ROC – Choroba serca', fontsize=11, fontweight='bold', pad=10)
axes_roc[0].set_xlabel('Odsetek fałszywie pozytywnych (FPR)')
axes_roc[0].set_ylabel('Czułość / Odsetek prawdziwie pozytywnych (TPR)')
axes_roc[0].legend(loc='lower right', fontsize=9)
axes_roc[0].grid(True, linestyle='--', alpha=0.5)

# (b) Diabetes (klasa 2 vs reszta)
for name, model, color in [("Random Forest", rf_d, '#4C72B0'), ("XGBoost", xgb_d, '#C44E52')]:
    y_prob = model.predict_proba(Xd_test)[:, 2]
    fpr, tpr, _ = roc_curve(yd_test_c2, y_prob)
    auc_val = roc_auc_score(yd_test_c2, y_prob)
    axes_roc[1].plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})', color=color, lw=2)

axes_roc[1].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6, label='Klasyfikator losowy (AUC = 0.500)')
axes_roc[1].set_title('(b) Krzywe ROC – Cukrzyca (klasa 2 vs pozostałe)', fontsize=11, fontweight='bold', pad=10)
axes_roc[1].set_xlabel('Odsetek fałszywie pozytywnych (FPR)')
axes_roc[1].set_ylabel('Czułość / Odsetek prawdziwie pozytywnych (TPR)')
axes_roc[1].legend(loc='lower right', fontsize=9)
axes_roc[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout(pad=2.0)
plt.savefig('rysunek_3_4.png', dpi=300, bbox_inches='tight')
print("Zapisano wykres: rysunek_3_4.png")