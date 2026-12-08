import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RES, FIG = BASE_DIR / 'results', BASE_DIR / 'figures'
FIG.mkdir(exist_ok=True)

D_NAME = {'heart': 'Choroba serca', 'diabetes': 'Cukrzyca'}
M_NAME = {'rf': 'Random Forest', 'xgb': 'XGBoost'}
OUT = []


def pl(x, nd=2):
    return f"{x:.{nd}f}".replace('.', ',')


def comma(text):
    return re.sub(r'(\d)\.(\d)', r'\1,\2', str(text))


def load(name):
    path = RES / name
    if not path.exists():
        print(f"[pominięto] brak pliku {path.name} - uruchom odpowiednią sekcję xai_experiments.py")
        return None
    return pd.read_csv(path)


def emit(title, headers, rows, note=None):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "| " + " | ".join(str(c).ljust(w) for c, w in zip(r, widths)) + " |"
    block = [f"\n### {title}", line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + [line(r) for r in rows]
    if note:
        block.append(f"\n_{note}_")
    text = "\n".join(block)
    print(text)
    OUT.append(text)


# ----------------------------------------------------------------------------- Tab. 4.1
def table_4_1():
    df = load('przypadki_aplikacja.csv')
    if df is None:
        return
    df = df[(df.przypadek == 'wysokie') & (df.model == 'rf')]
    rows = []
    for d in ('heart', 'diabetes'):
        g = df[df.choroba == d]
        if g.empty:
            continue
        s, l = g[g.metoda == 'shap'].iloc[0], g[g.metoda == 'lime'].iloc[0]
        num = lambda txt: "\n".join(f"{i}. {comma(x)}" for i, x in enumerate(str(txt).split(' | '), 1))
        rows.append([f"{D_NAME[d]} (P = {pl(s.predykcja_proc, 1)}%)", "Zwiększające ryzyko", num(s.czynniki_zwiekszajace), num(l.czynniki_zwiekszajace)])
        rows.append(["", "Zmniejszające ryzyko", num(s.czynniki_zmniejszajace), num(l.czynniki_zmniejszajace)])
    emit("Tab. 4.1. Porównanie najważniejszych czynników według SHAP i LIME (pacjent o najwyższym P, Random Forest)",
         ["Choroba (predykcja)", "Kierunek wpływu", "SHAP (cecha, wartość, wpływ)", "LIME (warunek, wpływ)"],
         [[c.replace("\n", " ; ") for c in r] for r in rows],
         "Lista pochodzi z funkcji aplikacji (xai_logic); w tabeli w pracy rozdziel pozycje na osobne wiersze.")


# ----------------------------------------------------------------------------- Tab. 4.2
def table_4_2():
    df = load('waznosc_globalna.csv')
    if df is None:
        return
    rows = []
    for d in ('heart', 'diabetes'):
        tops = {}
        for k in ('rf', 'xgb'):
            g = df[(df.choroba == d) & (df.model == k)].sort_values('srednie_abs_shap', ascending=False).head(5)
            tops[k] = list(g.cecha)
            rows.append([D_NAME[d], M_NAME[k], ", ".join(f"{c} ({pl(v, 3)})" for c, v in zip(g.cecha, g.srednie_abs_shap)), ""])
        common = sorted(set(tops['rf']) & set(tops['xgb']))
        rows[-1][3] = f"{len(common)} z 5: " + (", ".join(common) if common else "brak wspólnych")
    emit("Tab. 4.2 (pomocnicza). Pięć najważniejszych cech wg średniej |SHAP| i ich zbieżność między modelami",
         ["Choroba", "Model", "Top-5 cech (średnia |SHAP|)", "Wspólne w top-5 RF i XGBoost"], rows)


# ----------------------------------------------------------------------------- Tab. 4.3
def table_4_3():
    df = load('zgodnosc.csv')
    if df is None:
        return
    rows = []
    for (d, k), g in df.groupby(['choroba', 'model'], sort=False):
        rows.append([D_NAME[d], M_NAME[k], f"{pl(g.jaccard3.mean())} ± {pl(g.jaccard3.std())}",
                     f"{pl(g.zgodnosc_znaku_top3.mean() * 100, 1)}%"])
    emit("Tab. 4.3. Zgodność wyjaśnień SHAP i LIME (średnia ± odchylenie standardowe po pacjentach)",
         ["Choroba", "Model", "Jaccard (top-3 cechy)", "Zgodność kierunku wpływu (top-3)"], rows)


# ----------------------------------------------------------------------------- Tab. 4.4 + Rys. 4.3
def table_4_4_and_fig():
    st, rp = load('stabilnosc.csv'), load('lime_powtarzalnosc.csv')
    if st is None:
        return
    rows, fig_data = [], []
    for d in ('heart', 'diabetes'):
        for k in ('rf', 'xgb'):
            row = [D_NAME[d], M_NAME[k]]
            if rp is not None:
                g = rp[(rp.choroba == d) & (rp.model == k)]
                row.append(f"{pl(g.shap_deterministyczny.mean())} / {pl(g.lime_sr_jaccard3.mean())}")
            else:
                row.append("brak danych")
            for eps in (0.01, 0.05):
                r = st[(st.choroba == d) & (st.model == k) & (np.isclose(st.eps, eps))]
                if r.empty:
                    row.append("brak"); continue
                r = r.iloc[0]
                row.append(f"{pl(r.jaccard3_shap)} / {pl(r.jaccard3_lime)}  (p = {'<0,001' if r.jaccard3_p < 0.001 else pl(r.jaccard3_p, 3)})")
                fig_data.append((f"{D_NAME[d]}\n{M_NAME[k]}", eps, r))
            rows.append(row)
    emit("Tab. 4.4. Stabilność zbioru 3 najważniejszych cech (Jaccard) – SHAP / LIME",
         ["Choroba", "Model", "Powtarzalność (brak szumu)", "Szum ε = 1%", "Szum ε = 5%"], rows)
    if not fig_data:
        return
    labels = list(dict.fromkeys(x[0] for x in fig_data))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300, sharey=True)
    colors = {'shap': '#C44E52', 'lime': '#4C72B0'}
    for ax, eps in zip(axes, (0.01, 0.05)):
        x = np.arange(len(labels)); w = 0.36
        for j, name in enumerate(('shap', 'lime')):
            vals, errs = [], []
            for lab in labels:
                r = [t[2] for t in fig_data if t[0] == lab and np.isclose(t[1], eps)]
                vals.append(r[0][f'jaccard3_{name}'] if r else np.nan)
                errs.append(r[0][f'jaccard3_sd_{name}'] if r else 0)
            ax.bar(x + (j - 0.5) * w, vals, w, yerr=errs, capsize=3, color=colors[name], alpha=0.85, label=name.upper())
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.1)
        ax.set_title(f"Szum ε = {int(eps * 100)}%", fontweight='bold'); ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    axes[0].set_ylabel("Średni współczynnik Jaccarda (top-3)"); axes[0].legend(loc='lower left')
    plt.tight_layout(); fig.savefig(FIG / 'rysunek_4_3_stabilnosc_slupkowy.png', bbox_inches='tight'); plt.close(fig)
    print("\nZapisano: figures/rysunek_4_3_stabilnosc_slupkowy.png (słupki = średnia, wąsy = odchylenie standardowe po pacjentach)")


# ----------------------------------------------------------------------------- Tab. 4.5
def table_4_5():
    t, e = load('czasy.csv'), load('czas_end_to_end.csv')
    if t is None:
        return
    rows = []
    for d in ('heart', 'diabetes'):
        for k in ('rf', 'xgb'):
            g = t[(t.choroba == d) & (t.model == k)]
            row = [D_NAME[d], M_NAME[k], pl(g.shap_total.median(), 3), pl(g.lime_total.median(), 3)]
            if e is not None:
                h = e[(e.choroba == d) & (e.model == k)]
                row.append(f"{pl(h.razem_s.median())} (maks. {pl(h.razem_s.max())}; > 5 s: {pl((h.razem_s > 5).mean() * 100, 0)}%)")
            else:
                row.append("brak danych")
            rows.append(row)
    emit("Tab. 4.5. Mediana czasu wyjaśnienia (z utworzeniem obiektu, jak w aplikacji) i łączny czas raportu [s]",
         ["Choroba", "Model", "Czas SHAP [s]", "Czas LIME [s]", "Łączny czas raportu (SHAP + LIME + wykresy) [s]"], rows)


# ----------------------------------------------------------------------------- Tab. 4.6 (pomocnicza)
def table_4_6():
    h = load('weryfikacja_hipotez.csv')
    if h is None:
        return
    rows = []
    for r in h.itertuples():
        if r.hipoteza == 'H1':
            rows.append(["H1", D_NAME[r.choroba], M_NAME[r.model],
                         f"istotna przewaga SHAP: Spearman {int(r.przewaga_spearman)}/{int(r.poziomow_eps)}, Jaccard {int(r.przewaga_jaccard3)}/{int(r.poziomow_eps)} poziomów ε",
                         "potwierdzona" if r.hipoteza_potwierdzona else "niepotwierdzona w pełni"])
        else:
            rows.append(["H2", D_NAME[r.choroba], M_NAME[r.model],
                         f"mediana SHAP {pl(r.mediana_shap, 3)} s, LIME {pl(r.mediana_lime, 3)} s, p = {'<0,001' if r.p < 0.001 else pl(r.p, 3)}",
                         "potwierdzona" if r.hipoteza_potwierdzona else "odrzucona"])
    emit("Tab. 4.6 (pomocnicza). Wynik weryfikacji hipotez według reguł z xai_experiments.py", ["Hipoteza", "Choroba", "Model", "Wynik", "Wniosek"], rows)


if __name__ == '__main__':
    for fn in (table_4_1, table_4_2, table_4_3, table_4_4_and_fig, table_4_5, table_4_6):
        fn()
    if OUT:
        (RES / 'tabele_do_pracy.md').write_text("\n".join(OUT) + "\n", encoding='utf-8')
        print("\nZapisano: results/tabele_do_pracy.md")
