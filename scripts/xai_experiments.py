"""
Eksperymenty XAI do rozdziału 4: czas, zgodność SHAP–LIME, stabilność, powtarzalność LIME,
globalna ważność cech oraz przypadki do porównania.

Wymaga: wytrenowanych modeli (models/*.pkl, python scripts/train.py) i przygotowanych danych
(data/heart_clean.csv, python scripts/prepare_data.py).

Uruchomienie (z dowolnego katalogu):
    python scripts/xai_experiments.py             # pełny przebieg (kilkadziesiąt minut)
    python scripts/xai_experiments.py --quick     # szybka próba na małych próbkach (kilka minut)
    python scripts/xai_experiments.py --only time e2e   # wybrane sekcje

Sekcje (--only): time, e2e, agreement, stability, repeat, global, cases, hypotheses
Wyniki: results/*.csv, wykresy: figures/*.png, wykresy przypadków: figures/przypadki/*.png
"""
import argparse
import sys
import tempfile
import time
import warnings
import zlib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime import lime_tabular
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state

warnings.filterwarnings('ignore')
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
import xai_logic                                            # noqa: E402
from xai_logic import HEART_FEATURES, DIABETES_FEATURES     # noqa: E402

DATA_DIR, MODELS_DIR = BASE_DIR / 'data', BASE_DIR / 'models'
RES_DIR, FIG_DIR = BASE_DIR / 'results', BASE_DIR / 'figures'
RES_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

DISEASES = {
    'heart': dict(csv='heart_clean.csv', target='target', cls=1, features=HEART_FEATURES,
                  cont=['age', 'trestbps', 'chol', 'thalach', 'oldpeak'], scatter=['oldpeak', 'thalach'],
                  title='Choroba serca'),
    'diabetes': dict(csv='diabetes.csv', target='Diabetes_012', cls=2, features=DIABETES_FEATURES,
                     cont=['BMI', 'MentHlth', 'PhysHlth'], scatter=['BMI', 'Age'], title='Cukrzyca'),
}
MODELS = {'rf': 'Random Forest', 'xgb': 'XGBoost'}
COLORS = {'shap': '#C44E52', 'lime': '#4C72B0'}

FULL = dict(n_diab=100, n_stab=30, copies=10, eps=[0.01, 0.02, 0.05, 0.10], n_rep_patients=20, n_repeats=30,
            n_global_diab=2000, n_e2e=10, init_reps=3, seed=2026)
QUICK = dict(n_diab=10, n_stab=5, copies=3, eps=[0.02, 0.10], n_rep_patients=3, n_repeats=6,
             n_global_diab=300, n_e2e=2, init_reps=1, seed=2026)
CFG = dict(FULL)


# ----------------------------------------------------------------------------- pomocnicze
def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def spearman(a, b):
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return np.nan
    return float(spearmanr(a, b)[0])


def topk(v, k):
    return set(np.argsort(-np.abs(v), kind='stable')[:k].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b)


def pwilcoxon(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    try:
        return float(wilcoxon(x[ok], y[ok])[1])
    except ValueError:                       # wszystkie różnice równe zero
        return np.nan


def fmt_p(p):
    return "n/d" if p is None or np.isnan(p) else ("<0,001" if p < 0.001 else f"{p:.3f}".replace('.', ','))


def stats(x):
    x = np.asarray(x, float)
    return dict(mediana=np.median(x), srednia=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else 0.0, min=x.min(), max=x.max())


def shap_vec(explainer, row_df, cls):
    v = explainer(row_df).values
    return (v[0, :, cls] if v.ndim == 3 else v[0]).astype(float)


def lime_vec(lexp, row, model, cls, n_features, seed):
    """Wyjaśnienie LIME ze wskazanym ziarnem; zwraca wektor wag (wszystkie cechy) i lokalne R²."""
    lexp.random_state = check_random_state(seed)
    exp = lexp.explain_instance(row, model.predict_proba, labels=(cls,), num_features=n_features)
    vec = np.zeros(n_features)
    for idx, w in exp.as_map()[cls]:
        vec[idx] = w
    sc = exp.score[cls] if isinstance(exp.score, dict) else exp.score
    return vec, float(sc)


def make_lime(X_full, model, seed=0):
    return lime_tabular.LimeTabularExplainer(
        training_data=X_full.values, feature_names=list(X_full.columns),
        class_names=[str(c) for c in model.classes_], mode='classification', random_state=seed)


class Ctx:
    """Dane i modele jednej choroby."""
    def __init__(self, disease):
        self.disease, c = disease, DISEASES[disease]
        self.cls, self.features, self.cont = c['cls'], c['features'], c['cont']
        df = pd.read_csv(DATA_DIR / c['csv'])
        self.X, self.y = df.drop(columns=[c['target']]), df[c['target']].astype(int)
        _, self.X_test, _, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=1234, stratify=self.y)
        rng = np.random.default_rng(CFG['seed'])
        if disease == 'diabetes' and len(self.X_test) > CFG['n_diab']:
            idx = np.sort(rng.choice(len(self.X_test), CFG['n_diab'], replace=False))
            self.sample = self.X_test.iloc[idx]
        else:
            self.sample = self.X_test
        self.models = {}
        for k in MODELS:
            path = MODELS_DIR / f'{k}_{disease}.pkl'
            if not path.exists():
                raise SystemExit(f"Brak modelu {path}. Najpierw: python scripts/train.py")
            m = joblib.load(path)
            assert m.n_features_in_ == self.X.shape[1], f"{path.name}: niezgodna liczba cech - przeucz modele"
            self.models[k] = m
        self.sd, self.lo, self.hi = self.X.std(), self.X.min(), self.X.max()

    def row_df(self, row):
        return row.to_frame().T.astype(float)


CTX = {}
def ctx(d):
    if d not in CTX:
        print(f"Wczytywanie danych i modeli: {d}", flush=True)
        CTX[d] = Ctx(d)
    return CTX[d]


# ----------------------------------------------------------------------------- sekcje
def run_time():
    header("TABELA 4.5: Czas generowania wyjaśnienia [s] (SHAP vs LIME)")
    rows = []
    for d in DISEASES:
        c = ctx(d)
        for k, mname in MODELS.items():
            model = c.models[k]
            lexp = make_lime(c.X, model)
            init = []
            for _ in range(CFG['init_reps']):                      # czas utworzenia explainera LIME (dane treningowe)
                t = time.perf_counter(); make_lime(c.X, model); init.append(time.perf_counter() - t)
            lime_init = float(np.median(init))
            sexp = shap.TreeExplainer(model)
            warm = c.row_df(c.sample.iloc[0])
            shap_vec(sexp, warm, c.cls); lime_vec(lexp, c.sample.iloc[0].values.astype(float), model, c.cls, len(c.features), 0)  # rozgrzewka
            for i in range(len(c.sample)):
                row = c.sample.iloc[i]; rdf = c.row_df(row)
                t = time.perf_counter(); e = shap.TreeExplainer(model); e(rdf); s_total = time.perf_counter() - t
                t = time.perf_counter(); shap_vec(sexp, rdf, c.cls); s_expl = time.perf_counter() - t
                lexp.random_state = check_random_state(i)
                t = time.perf_counter()
                lexp.explain_instance(row.values.astype(float), model.predict_proba, labels=(c.cls,))   # ustawienia domyślne jak w aplikacji
                l_expl = time.perf_counter() - t
                rows.append(dict(choroba=d, model=k, pacjent=i, shap_explain=s_expl, shap_total=s_total,
                                 lime_explain=l_expl, lime_total=lime_init + l_expl, lime_init=lime_init))
            print(f"  {d}/{k}: gotowe (init LIME ≈ {lime_init:.2f} s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES_DIR / 'czasy.csv', index=False)
    print(f"{'choroba':9s}{'model':6s}{'miara':20s}{'SHAP med [Q1-Q3]':26s}{'LIME med [Q1-Q3]':26s}{'LIME/SHAP':>10s}{'p (Wilcoxon)':>14s}")
    for (d, k), g in df.groupby(['choroba', 'model']):
        for label, a, b in [('samo wyjaśnienie', 'shap_explain', 'lime_explain'), ('z inicjalizacją', 'shap_total', 'lime_total')]:
            q = lambda s: f"{s.median():.4f} [{s.quantile(.25):.4f}-{s.quantile(.75):.4f}]"
            print(f"{d:9s}{k:6s}{label:20s}{q(g[a]):26s}{q(g[b]):26s}{g[b].median()/g[a].median():>10.1f}{fmt_p(pwilcoxon(g[a], g[b])):>14s}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300)
    for ax, d in zip(axes, DISEASES):
        g = df[df.choroba == d]
        data = [g[g.model == k][col] for k in MODELS for col in ('shap_total', 'lime_total')]
        labels = [f"{'SHAP' if 'shap' in col else 'LIME'}\n{MODELS[k]}" for k in MODELS for col in ('shap_total', 'lime_total')]
        bp = ax.boxplot(data, patch_artist=True); ax.set_xticklabels(labels)
        for patch, col in zip(bp['boxes'], ['shap', 'lime', 'shap', 'lime']):
            patch.set_facecolor(COLORS[col]); patch.set_alpha(0.55)
        ax.set_yscale('log'); ax.set_ylabel('Czas [s] (skala logarytmiczna)')
        ax.set_title(DISEASES[d]['title'], fontweight='bold'); ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout(); fig.savefig(FIG_DIR / 'rysunek_4_czasy.png', bbox_inches='tight'); plt.close(fig)
    print("Zapisano: results/czasy.csv, figures/rysunek_4_czasy.png")


def run_e2e():
    header("TABELA 4.6: Czas end-to-end (SHAP + LIME + wykresy, jak w trasie aplikacji) [s]")
    rows = []
    tmp = Path(tempfile.mkdtemp()); orig = xai_logic.PLOTS_DIR; xai_logic.PLOTS_DIR = tmp
    try:
        for d in DISEASES:
            c = ctx(d)
            for k in MODELS:
                path = MODELS_DIR / f'{k}_{d}.pkl'
                p0 = c.sample.iloc[0].to_dict()
                xai_logic.shap_explaination(path, p0, d, f'{k}_{d}'); xai_logic.lime_explanation(path, p0, c.X, d, f'{k}_{d}')  # rozgrzewka
                for i in range(min(CFG['n_e2e'], len(c.sample))):
                    p = c.sample.iloc[i].to_dict()
                    t = time.perf_counter(); xai_logic.shap_explaination(path, p, d, f'{k}_{d}'); ts = time.perf_counter() - t
                    t = time.perf_counter(); xai_logic.lime_explanation(path, p, c.X, d, f'{k}_{d}'); tl = time.perf_counter() - t
                    rows.append(dict(choroba=d, model=k, pacjent=i, shap_s=ts, lime_s=tl, razem_s=ts + tl))
                print(f"  {d}/{k}: gotowe", flush=True)
    finally:
        xai_logic.PLOTS_DIR = orig
    df = pd.DataFrame(rows); df.to_csv(RES_DIR / 'czas_end_to_end.csv', index=False)
    print(f"{'choroba':9s}{'model':6s}{'SHAP med':>10s}{'LIME med':>10s}{'razem med':>11s}{'razem max':>11s}{'> 5 s':>8s}")
    for (d, k), g in df.groupby(['choroba', 'model']):
        print(f"{d:9s}{k:6s}{g.shap_s.median():>10.2f}{g.lime_s.median():>10.2f}{g.razem_s.median():>11.2f}{g.razem_s.max():>11.2f}{(g.razem_s > 5).mean()*100:>7.0f}%")
    print("Zapisano: results/czas_end_to_end.csv (porównaj z wymaganiem 5 s)")


def collect_vectors():
    """SHAP i LIME (pełne wektory) dla próbki pacjentów; używane przez sekcje agreement, global i cases."""
    out = {}
    for d in DISEASES:
        c = ctx(d)
        for k in MODELS:
            model = c.models[k]; sexp = shap.TreeExplainer(model); lexp = make_lime(c.X, model)
            S, L, R2 = [], [], []
            for i in range(len(c.sample)):
                row = c.sample.iloc[i]
                S.append(shap_vec(sexp, c.row_df(row), c.cls))
                l, r2 = lime_vec(lexp, row.values.astype(float), model, c.cls, len(c.features), CFG['seed'] + i)
                L.append(l); R2.append(r2)
            out[(d, k)] = (np.array(S), np.array(L), np.array(R2))
            print(f"  wektory {d}/{k}: {len(S)} pacjentów", flush=True)
    return out


def run_agreement(vecs):
    header("TABELA 4.9: Zgodność wyjaśnień SHAP i LIME (ten sam pacjent i model)")
    rows, freq, cross = [], [], []
    for (d, k), (S, L, R2) in vecs.items():
        c = ctx(d); F = c.features
        for i in range(len(S)):
            s, l = S[i], L[i]
            t5 = list(topk(s, 5)); sign = float(np.mean(np.sign(s[t5]) == np.sign(l[t5])))
            t3 = list(topk(s, 3)); sign3 = float(np.mean(np.sign(s[t3]) == np.sign(l[t3])))
            rows.append(dict(choroba=d, model=k, pacjent=i, spearman=spearman(np.abs(s), np.abs(l)),
                             jaccard3=jaccard(topk(s, 3), topk(l, 3)), jaccard5=jaccard(topk(s, 5), topk(l, 5)),
                             zgodnosc_znaku_top3=sign3, zgodnosc_znaku_top5=sign, lime_r2=R2[i]))
        for name, M in (('shap', S), ('lime', L)):
            top_abs = np.zeros(len(F)); top_risk = np.zeros(len(F))
            for v in M:
                for j in topk(v, 3): top_abs[j] += 1
                for j in np.argsort(-v)[:3]:
                    if v[j] > 0: top_risk[j] += 1
            for j, f in enumerate(F):
                freq.append(dict(choroba=d, model=k, metoda=name, cecha=f, udzial_top3_abs=top_abs[j] / len(M), udzial_top3_ryzyko=top_risk[j] / len(M)))
    for d in DISEASES:                                            # zgodność RF vs XGBoost (ta sama metoda)
        for name, idx in (('shap', 0), ('lime', 1)):
            a, b = vecs[(d, 'rf')][idx], vecs[(d, 'xgb')][idx]
            cross.append(dict(choroba=d, metoda=name, spearman_rf_xgb=np.nanmean([spearman(np.abs(x), np.abs(y)) for x, y in zip(a, b)]),
                              jaccard3_rf_xgb=np.mean([jaccard(topk(x, 3), topk(y, 3)) for x, y in zip(a, b)])))
    df = pd.DataFrame(rows); df.to_csv(RES_DIR / 'zgodnosc.csv', index=False)
    pd.DataFrame(freq).to_csv(RES_DIR / 'czestosc_top3.csv', index=False); pd.DataFrame(cross).to_csv(RES_DIR / 'zgodnosc_modeli.csv', index=False)
    print(f"{'choroba':9s}{'model':6s}{'Spearman':>16s}{'Jaccard top-3':>16s}{'Jaccard top-5':>16s}{'znak top-3':>16s}{'znak top-5':>16s}{'R² LIME':>12s}")
    for (d, k), g in df.groupby(['choroba', 'model']):
        ms = lambda col: f"{g[col].mean():.2f} ± {g[col].std():.2f}"
        print(f"{d:9s}{k:6s}{ms('spearman'):>16s}{ms('jaccard3'):>16s}{ms('jaccard5'):>16s}{ms('zgodnosc_znaku_top3'):>16s}{ms('zgodnosc_znaku_top5'):>16s}{g.lime_r2.mean():>12.2f}")
    print("\nZgodność RF vs XGBoost (ta sama metoda):"); print(pd.DataFrame(cross).round(2).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=300)
    for ax, col, ttl in zip(axes, ['spearman', 'jaccard3'], ['Korelacja rang Spearmana', 'Zgodność top-3 (Jaccard)']):
        data = [df[(df.choroba == d) & (df.model == k)][col].dropna() for d in DISEASES for k in MODELS]
        labels = [f"{DISEASES[d]['title']}\n{MODELS[k]}" for d in DISEASES for k in MODELS]
        ax.boxplot(data, patch_artist=True, boxprops=dict(facecolor='#8DA0CB', alpha=0.6)); ax.set_xticklabels(labels)
        ax.set_title(ttl, fontweight='bold'); ax.set_ylim(-0.1, 1.05); ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        ax.tick_params(axis='x', labelsize=8)
    plt.tight_layout(); fig.savefig(FIG_DIR / 'rysunek_4_zgodnosc.png', bbox_inches='tight'); plt.close(fig)
    print("Zapisano: results/zgodnosc.csv, czestosc_top3.csv, zgodnosc_modeli.csv, figures/rysunek_4_zgodnosc.png")


def run_stability():
    header("TABELA 4.10: Stabilność wyjaśnień przy zaburzeniu danych wejściowych")
    raw = []
    for d in DISEASES:
        c = ctx(d); n = min(CFG['n_stab'], len(c.sample))
        for k in MODELS:
            model = c.models[k]; sexp = shap.TreeExplainer(model); lexp = make_lime(c.X, model)
            rng = np.random.default_rng(CFG['seed'] + zlib.crc32(f'{d}{k}'.encode()) % 1000)
            skipped = 0
            for i in range(n):
                row = c.sample.iloc[i]; rdf = c.row_df(row); base_cls = model.predict(rdf)[0]
                s0 = shap_vec(sexp, rdf, c.cls)
                l0, _ = lime_vec(lexp, row.values.astype(float), model, c.cls, len(c.features), CFG['seed'] + 10_000 + i)
                for eps in CFG['eps']:
                    for j in range(CFG['copies']):
                        pr = row.astype(float).copy()
                        for col in c.cont:
                            pr[col] = float(np.clip(pr[col] + rng.normal(0, eps * c.sd[col]), c.lo[col], c.hi[col]))
                        pdf = c.row_df(pr)
                        if model.predict(pdf)[0] != base_cls:                    # pomijamy zmianę klasy predykcji
                            skipped += 1; continue
                        s1 = shap_vec(sexp, pdf, c.cls)
                        l1, _ = lime_vec(lexp, pr.values.astype(float), model, c.cls, len(c.features), int(rng.integers(1, 2**31 - 1)))
                        for name, a, b in (('shap', s0, s1), ('lime', l0, l1)):
                            raw.append(dict(choroba=d, model=k, eps=eps, pacjent=i, kopia=j, metoda=name,
                                            spearman=spearman(np.abs(a), np.abs(b)), jaccard3=jaccard(topk(a, 3), topk(b, 3)),
                                            top1_ta_sama=float(np.argmax(np.abs(a)) == np.argmax(np.abs(b)))))
                if (i + 1) % 5 == 0: print(f"  stabilność {d}/{k}: {i+1}/{n}", flush=True)
            print(f"  {d}/{k}: pominięto {skipped} kopii (zmiana klasy predykcji)", flush=True)
    df = pd.DataFrame(raw); df.to_csv(RES_DIR / 'stabilnosc_surowe.csv', index=False)
    per = df.groupby(['choroba', 'model', 'eps', 'metoda', 'pacjent'])[['spearman', 'jaccard3', 'top1_ta_sama']].mean().reset_index()
    agg = []
    for (d, k, e), g in per.groupby(['choroba', 'model', 'eps']):
        a, b = g[g.metoda == 'shap'].set_index('pacjent'), g[g.metoda == 'lime'].set_index('pacjent')
        common = a.index.intersection(b.index)
        row = dict(choroba=d, model=k, eps=e, n_pacjentow=len(common))
        for col in ('spearman', 'jaccard3', 'top1_ta_sama'):
            row[f'{col}_shap'], row[f'{col}_lime'] = a.loc[common, col].mean(), b.loc[common, col].mean()
            row[f'{col}_sd_shap'], row[f'{col}_sd_lime'] = a.loc[common, col].std(), b.loc[common, col].std()
            row[f'{col}_p'] = pwilcoxon(a.loc[common, col], b.loc[common, col])
        agg.append(row)
    A = pd.DataFrame(agg); A.to_csv(RES_DIR / 'stabilnosc.csv', index=False)
    print(f"{'choroba':9s}{'model':6s}{'ε':>6s}{'n':>4s}{'Spearman SHAP':>15s}{'Spearman LIME':>15s}{'p':>8s}{'Jacc3 SHAP':>12s}{'Jacc3 LIME':>12s}{'p':>8s}")
    for r in A.itertuples():
        print(f"{r.choroba:9s}{r.model:6s}{r.eps:>6.2f}{r.n_pacjentow:>4d}{r.spearman_shap:>15.3f}{r.spearman_lime:>15.3f}{fmt_p(r.spearman_p):>8s}"
              f"{r.jaccard3_shap:>12.3f}{r.jaccard3_lime:>12.3f}{fmt_p(r.jaccard3_p):>8s}")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), dpi=300, sharex=True)
    for r_i, (col, ylabel) in enumerate([('spearman', 'Korelacja rang Spearmana'), ('jaccard3', 'Zgodność top-3 (Jaccard)')]):
        for c_i, d in enumerate(DISEASES):
            ax = axes[r_i, c_i]
            for k, ls in (('rf', '-'), ('xgb', '--')):
                g = A[(A.choroba == d) & (A.model == k)]
                for name in ('shap', 'lime'):
                    ax.errorbar(g.eps * 100, g[f'{col}_{name}'], yerr=g[f'{col}_sd_{name}'], color=COLORS[name], ls=ls, marker='o',
                                capsize=3, label=f"{name.upper()} – {MODELS[k]}")
            ax.set_ylim(0, 1.05); ax.grid(True, linestyle='--', alpha=0.5)
            if r_i == 0: ax.set_title(DISEASES[d]['title'], fontweight='bold')
            if r_i == 1: ax.set_xlabel('Poziom zaburzenia ε [% odchylenia standardowego cechy]')
            if c_i == 0: ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8, loc='lower left')
    plt.tight_layout(); fig.savefig(FIG_DIR / 'rysunek_4_stabilnosc.png', bbox_inches='tight'); plt.close(fig)
    print("Zapisano: results/stabilnosc.csv, stabilnosc_surowe.csv, figures/rysunek_4_stabilnosc.png")


def run_repeat():
    header("TABELA 4.11: Powtarzalność wyjaśnień przy identycznych danych wejściowych (różne ziarna LIME)")
    rows = []
    for d in DISEASES:
        c = ctx(d); n = min(CFG['n_rep_patients'], len(c.sample))
        for k in MODELS:
            model = c.models[k]; sexp = shap.TreeExplainer(model); lexp = make_lime(c.X, model)
            for i in range(n):
                row = c.sample.iloc[i]; rdf = c.row_df(row)
                deterministic = bool(np.allclose(shap_vec(sexp, rdf, c.cls), shap_vec(sexp, rdf, c.cls)))
                Lm = np.array([lime_vec(lexp, row.values.astype(float), model, c.cls, len(c.features), 500 + r)[0] for r in range(CFG['n_repeats'])])
                tops = [frozenset(topk(v, 3)) for v in Lm]
                modal = max(set(tops), key=tops.count)
                pairs = [(a, b) for a in range(len(Lm)) for b in range(a + 1, len(Lm))]
                rows.append(dict(choroba=d, model=k, pacjent=i, shap_deterministyczny=deterministic,
                                 lime_udzial_modalnego_top3=tops.count(modal) / len(tops),
                                 lime_sr_jaccard3=np.mean([jaccard(topk(Lm[a], 3), topk(Lm[b], 3)) for a, b in pairs]),
                                 lime_sr_spearman=np.nanmean([spearman(np.abs(Lm[a]), np.abs(Lm[b])) for a, b in pairs])))
            print(f"  {d}/{k}: gotowe", flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES_DIR / 'lime_powtarzalnosc.csv', index=False)
    print(f"{'choroba':9s}{'model':6s}{'SHAP determ.':>14s}{'LIME: te same top-3':>22s}{'LIME: Jaccard3':>16s}{'LIME: Spearman':>16s}")
    for (d, k), g in df.groupby(['choroba', 'model']):
        print(f"{d:9s}{k:6s}{g.shap_deterministyczny.mean()*100:>13.0f}%{g.lime_udzial_modalnego_top3.mean()*100:>21.0f}%"
              f"{g.lime_sr_jaccard3.mean():>16.2f}{g.lime_sr_spearman.mean():>16.2f}")
    print("Zapisano: results/lime_powtarzalnosc.csv")


def run_global():
    header("Globalna ważność cech (średnia |SHAP|) i wykresy podsumowujące")
    imp_rows = []
    fig_bar, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=300)
    for r_i, d in enumerate(DISEASES):
        c = ctx(d); rng = np.random.default_rng(CFG['seed'])
        Xg = c.X if d == 'heart' else c.X_test.iloc[np.sort(rng.choice(len(c.X_test), min(CFG['n_global_diab'], len(c.X_test)), replace=False))]
        for c_i, k in enumerate(MODELS):
            model = c.models[k]; expl = shap.TreeExplainer(model)(Xg)
            ec = expl[..., c.cls] if expl.values.ndim == 3 else expl
            imp = pd.Series(np.abs(ec.values).mean(axis=0), index=c.features).sort_values(ascending=False)
            for f, v in imp.items(): imp_rows.append(dict(choroba=d, model=k, cecha=f, srednie_abs_shap=v, n_rekordow=len(Xg)))
            top = imp.head(10)[::-1]; ax = axes[r_i, c_i]
            ax.barh(top.index, top.values, color=COLORS['shap'], alpha=0.8)
            ax.set_title(f"{DISEASES[d]['title']} – {MODELS[k]}", fontweight='bold', fontsize=10); ax.set_xlabel('Średnia |wartość SHAP|')
            ax.grid(True, axis='x', linestyle='--', alpha=0.5)
            plt.figure(figsize=(8, 5.5), dpi=300)
            shap.plots.beeswarm(ec, max_display=10, show=False)
            plt.title(f"{DISEASES[d]['title']} – {MODELS[k]}", fontsize=11, fontweight='bold')
            plt.savefig(FIG_DIR / f'rysunek_4_beeswarm_{d}_{k}.png', bbox_inches='tight'); plt.close(plt.gcf())
            if k == 'rf':
                for f in DISEASES[d]['scatter']:
                    plt.figure(figsize=(6, 4.2), dpi=300)
                    shap.plots.scatter(ec[:, f], show=False)
                    plt.title(f"{DISEASES[d]['title']} – zależność SHAP od cechy {f} (Random Forest)", fontsize=9)
                    plt.savefig(FIG_DIR / f'rysunek_4_zaleznosc_{d}_{f}.png', bbox_inches='tight'); plt.close(plt.gcf())
            print(f"  {d}/{k}: top-5 → " + ", ".join(imp.head(5).index), flush=True)
    plt.figure(fig_bar.number); plt.tight_layout(); fig_bar.savefig(FIG_DIR / 'rysunek_4_waznosc_globalna.png', bbox_inches='tight'); plt.close(fig_bar)
    pd.DataFrame(imp_rows).to_csv(RES_DIR / 'waznosc_globalna.csv', index=False)
    print("Zapisano: results/waznosc_globalna.csv, figures/rysunek_4_waznosc_globalna.png, rysunek_4_beeswarm_*.png, rysunek_4_zaleznosc_*.png")


def run_cases():
    header("TABELE 4.3 i 4.4: Przypadki pacjentów (wysokie / pośrednie / niskie prawdopodobieństwo)")
    case_dir = FIG_DIR / 'przypadki'; case_dir.mkdir(exist_ok=True)
    orig = xai_logic.PLOTS_DIR; xai_logic.PLOTS_DIR = case_dir
    pat_rows, top_rows, app_rows = [], [], []
    try:
        for d in DISEASES:
            c = ctx(d); p_rf = c.models['rf'].predict_proba(c.X_test)[:, c.cls]
            mid_target = (p_rf.max() + p_rf.min()) / 2
            picks = {'wysokie': int(np.argmax(p_rf)), 'posrednie': int(np.argmin(np.abs(p_rf - mid_target))), 'niskie': int(np.argmin(p_rf))}
            for case, pos in picks.items():
                row = c.X_test.iloc[pos]; rdf = c.row_df(row)
                pat = dict(choroba=d, przypadek=case, indeks_w_zbiorze=int(c.X_test.index[pos]), **row.to_dict())
                for k in MODELS: pat[f'P_{k}'] = float(c.models[k].predict_proba(rdf)[0][c.cls])
                pat['etykieta_rzeczywista'] = int(c.y_test.iloc[pos]); pat_rows.append(pat)
                for k in MODELS:
                    model = c.models[k]; path = MODELS_DIR / f'{k}_{d}.pkl'
                    s = shap_vec(shap.TreeExplainer(model), rdf, c.cls)
                    l, _ = lime_vec(make_lime(c.X, model), row.values.astype(float), model, c.cls, len(c.features), CFG['seed'])
                    for rank in range(5):
                        js, jl = np.argsort(-np.abs(s))[rank], np.argsort(-np.abs(l))[rank]
                        top_rows.append(dict(choroba=d, przypadek=case, model=k, miejsce=rank + 1, shap_cecha=c.features[js], shap_wartosc=s[js],
                                             lime_cecha=c.features[jl], lime_waga=l[jl]))
                    pd_ = row.to_dict()
                    r1 = xai_logic.shap_explaination(path, pd_, d, f'{k}_{d}'); r2 = xai_logic.lime_explanation(path, pd_, c.X, d, f'{k}_{d}')
                    for metoda, r in (('shap', r1), ('lime', r2)):
                        app_rows.append(dict(choroba=d, przypadek=case, model=k, metoda=metoda, predykcja_proc=r[4],
                                             czynniki_zwiekszajace=' | '.join(r[1]), czynniki_zmniejszajace=' | '.join(r[2]), wykres=r[3]))
                    print(f"  {d}/{case}/{k}: wykresy {r1[3]}, {r2[3]}", flush=True)
    finally:
        xai_logic.PLOTS_DIR = orig
    pd.DataFrame(pat_rows).to_csv(RES_DIR / 'przypadki_pacjenci.csv', index=False)
    pd.DataFrame(top_rows).to_csv(RES_DIR / 'przypadki_top5.csv', index=False)
    pd.DataFrame(app_rows).to_csv(RES_DIR / 'przypadki_aplikacja.csv', index=False)
    print(pd.DataFrame(pat_rows)[['choroba', 'przypadek', 'indeks_w_zbiorze', 'P_rf', 'P_xgb', 'etykieta_rzeczywista']].round(3).to_string(index=False))
    print("Zapisano: results/przypadki_pacjenci.csv, przypadki_top5.csv, przypadki_aplikacja.csv, figures/przypadki/*.png")


def run_hypotheses():
    header("TABELA 4.12: Weryfikacja hipotez")
    try:
        t, s = pd.read_csv(RES_DIR / 'czasy.csv'), pd.read_csv(RES_DIR / 'stabilnosc.csv')
    except FileNotFoundError as e:
        print("Brak wyników (uruchom najpierw sekcje time i stability):", e); return
    print("H2: LIME ma krótszy czas obliczeń niż SHAP  (porównanie czasu z inicjalizacją explainera, jak w aplikacji)")
    out = []
    for (d, k), g in t.groupby(['choroba', 'model']):
        lime_faster = bool(g.lime_total.median() < g.shap_total.median()); p = pwilcoxon(g.shap_total, g.lime_total)
        out.append(dict(hipoteza='H2', choroba=d, model=k, mediana_shap=g.shap_total.median(), mediana_lime=g.lime_total.median(),
                        p=p, hipoteza_potwierdzona=bool(lime_faster and (not np.isnan(p)) and p < 0.05)))
        print(f"  {d}/{k}: SHAP {g.shap_total.median():.4f} s, LIME {g.lime_total.median():.4f} s, p={fmt_p(p)} → "
              f"{'potwierdzona' if out[-1]['hipoteza_potwierdzona'] else 'odrzucona'}")
    print("H1: SHAP ma wyższą stabilność niż LIME  (Spearman i Jaccard top-3; liczba poziomów ε z istotną przewagą SHAP)")
    for (d, k), g in s.groupby(['choroba', 'model']):
        wins = int(((g.spearman_shap > g.spearman_lime) & (g.spearman_p < 0.05)).sum()); wins_j = int(((g.jaccard3_shap > g.jaccard3_lime) & (g.jaccard3_p < 0.05)).sum())
        out.append(dict(hipoteza='H1', choroba=d, model=k, poziomow_eps=len(g), przewaga_spearman=wins, przewaga_jaccard3=wins_j,
                        hipoteza_potwierdzona=bool(wins == len(g) and wins_j == len(g))))
        print(f"  {d}/{k}: istotna przewaga SHAP – Spearman {wins}/{len(g)}, Jaccard {wins_j}/{len(g)} poziomów ε → "
              f"{'potwierdzona' if out[-1]['hipoteza_potwierdzona'] else 'niepotwierdzona w pełni'}")
    pd.DataFrame(out).to_csv(RES_DIR / 'weryfikacja_hipotez.csv', index=False)
    print("Zapisano: results/weryfikacja_hipotez.csv")


SECTIONS = ['time', 'e2e', 'agreement', 'stability', 'repeat', 'global', 'cases', 'hypotheses']

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--quick', action='store_true', help='mała próbka (szybka próba)')
    ap.add_argument('--only', nargs='+', choices=SECTIONS, help='uruchom tylko wybrane sekcje')
    args = ap.parse_args()
    if args.quick:
        CFG.update(QUICK); print("TRYB SZYBKI: małe próbki, wyniki tylko poglądowe", flush=True)
    todo = args.only or SECTIONS
    print(f"Konfiguracja: {CFG}", flush=True)
    if 'time' in todo: run_time()
    if 'e2e' in todo: run_e2e()
    vecs = collect_vectors() if ('agreement' in todo) else None
    if 'agreement' in todo: run_agreement(vecs)
    if 'stability' in todo: run_stability()
    if 'repeat' in todo: run_repeat()
    if 'global' in todo: run_global()
    if 'cases' in todo: run_cases()
    if 'hypotheses' in todo: run_hypotheses()
    print("\nGotowe. Tabele: results/*.csv, wykresy: figures/*.png")


if __name__ == '__main__':
    main()
