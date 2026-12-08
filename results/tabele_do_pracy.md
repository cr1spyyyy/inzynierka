
### Tab. 4.1. Porównanie najważniejszych czynników według SHAP i LIME (pacjent o najwyższym P, Random Forest)
| Choroba (predykcja)       | Kierunek wpływu      | SHAP (cecha, wartość, wpływ)                                                                                                                                                                                            | LIME (warunek, wpływ)                                                                                                                                                                                                                   |
|---------------------------|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Choroba serca (P = 94,0%) | Zwiększające ryzyko  | 1. Liczba głównych naczyń zablokowanych we fluroskopii (ca) - 1,0 - (wpływ: +0,15) ; 2. Wynik scyntygrafii serca (thal) - 2,0 - (wpływ: +0,12) ; 3. Typ bólu w klatce piersiowej (cp) - 3,0 - (wpływ: +0,11)            | 1. 0,00 < Liczba głównych naczyń zablokowanych we fluroskopii (ca) <= 1,00 - (wpływ: +0,18) ; 2. 0,00 < Wynik scyntygrafii serca (thal) <= 2,00 - (wpływ: +0,18) ; 3. 2,00 < Typ bólu w klatce piersiowej (cp) <= 3,00 - (wpływ: +0,16) |
|                           | Zmniejszające ryzyko | 1. Cholesterol całkowity (chol) - 188,0 - (wpływ: -0,03) ; 2. Dławica piersiowa wywołana wysiłkiem (exang) - 0,0 - (wpływ: -0,03) ; 3. Wynik elektrokardiografii spoczynkowej (restecg) - 0,0 - (wpływ: -0,01)          | 1. Dławica piersiowa wywołana wysiłkiem (exang) <= 0,00 - (wpływ: -0,06) ; 2. Cholesterol całkowity (chol) <= 211,00 - (wpływ: -0,05) ; 3. Spoczynkowe ciśnienie krwi (trestbps) <= 120,00 - (wpływ: -0,03)                             |
| Cukrzyca (P = 64,9%)      | Zwiększające ryzyko  | 1. Wskaźnik masy ciała (BMI) - 46,0 - (wpływ: +0,11) ; 2. Ogólna ocena stanu zdrowia pacjenta (GenHlth) - 5,0 - (wpływ: +0,08) ; 3. Choroba wieńcowa lub zawał serca (HeartDiseaseorAttack) - 1,0 - (wpływ: +0,07)      | 1. Ogólna ocena stanu zdrowia pacjenta (GenHlth) > 3,00 - (wpływ: +0,08) ; 2. 0,00 < Wysokie ciśnienie krwi (HighBP) <= 1,00 - (wpływ: +0,08) ; 3. Wskaźnik masy ciała (BMI) > 31,00 - (wpływ: +0,07)                                   |
|                           | Zmniejszające ryzyko | 1. Posiadanie ubezpieczenia zdrowotnego (AnyHealthcare) - 0,0 - (wpływ: -0,01) ; 2. Płeć biologiczna (Sex) - 0,0 - (wpływ: -0,00) ; 3. Liczba dni złego stanu psychicznego w miesiącu (MentHlth) - 0,0 - (wpływ: -0,00) | 1. nan                                                                                                                                                                                                                                  |


### Tab. 4.2 (pomocnicza). Pięć najważniejszych cech wg średniej |SHAP| i ich zbieżność między modelami
| Choroba       | Model         | Top-5 cech (średnia |SHAP|)                                                 | Wspólne w top-5 RF i XGBoost               |
|---------------|---------------|-----------------------------------------------------------------------------|--------------------------------------------|
| Choroba serca | Random Forest | ca (0,123), thal (0,110), cp (0,097), oldpeak (0,053), slope (0,040)        |                                            |
| Choroba serca | XGBoost       | ca (1,701), cp (1,338), thal (0,994), sex (0,738), oldpeak (0,686)          | 4 z 5: ca, cp, oldpeak, thal               |
| Cukrzyca      | Random Forest | HighBP (0,043), GenHlth (0,041), BMI (0,030), HighChol (0,027), Age (0,018) |                                            |
| Cukrzyca      | XGBoost       | GenHlth (0,331), HighBP (0,252), Age (0,201), BMI (0,198), HighChol (0,122) | 5 z 5: Age, BMI, GenHlth, HighBP, HighChol |

### Tab. 4.3. Zgodność wyjaśnień SHAP i LIME (średnia ± odchylenie standardowe po pacjentach)
| Choroba       | Model         | Jaccard (top-3 cechy) | Zgodność kierunku wpływu (top-3) |
|---------------|---------------|-----------------------|----------------------------------|
| Choroba serca | Random Forest | 0,88 ± 0,21           | 99,4%                            |
| Choroba serca | XGBoost       | 0,51 ± 0,26           | 98,3%                            |
| Cukrzyca      | Random Forest | 0,57 ± 0,24           | 99,7%                            |
| Cukrzyca      | XGBoost       | 0,40 ± 0,17           | 97,3%                            |

### Tab. 4.4. Stabilność zbioru 3 najważniejszych cech (Jaccard) – SHAP / LIME
| Choroba       | Model         | Powtarzalność (brak szumu) | Szum ε = 1%              | Szum ε = 5%              |
|---------------|---------------|----------------------------|--------------------------|--------------------------|
| Choroba serca | Random Forest | 1,00 / 1,00                | 1,00 / 1,00  (p = nan)   | 0,99 / 1,00  (p = 0,157) |
| Choroba serca | XGBoost       | 1,00 / 0,99                | 0,93 / 1,00  (p = 0,009) | 0,91 / 0,99  (p = 0,005) |
| Cukrzyca      | Random Forest | 1,00 / 1,00                | 1,00 / 0,99  (p = 0,317) | 0,98 / 0,99  (p = 0,246) |
| Cukrzyca      | XGBoost       | 1,00 / 0,92                | 0,93 / 0,89  (p = 0,242) | 0,93 / 0,91  (p = 0,627) |


### Tab. 4.5. Mediana czasu wyjaśnienia (z utworzeniem obiektu, jak w aplikacji) i łączny czas raportu [s]
| Choroba       | Model         | Czas SHAP [s] | Czas LIME [s] | Łączny czas raportu (SHAP + LIME + wykresy) [s] |
|---------------|---------------|---------------|---------------|-------------------------------------------------|
| Choroba serca | Random Forest | 0,002         | 0,033         | 0,26 (maks. 0,33; > 5 s: 0%)                    |
| Choroba serca | XGBoost       | 0,010         | 0,022         | 0,30 (maks. 0,38; > 5 s: 0%)                    |
| Cukrzyca      | Random Forest | 0,007         | 0,615         | 0,82 (maks. 0,89; > 5 s: 0%)                    |
| Cukrzyca      | XGBoost       | 0,030         | 0,534         | 0,89 (maks. 0,96; > 5 s: 0%)                    |

### Tab. 4.6 (pomocnicza). Wynik weryfikacji hipotez według reguł z xai_experiments.py
| Hipoteza | Choroba       | Model         | Wynik                                                       | Wniosek                 |
|----------|---------------|---------------|-------------------------------------------------------------|-------------------------|
| H2       | Cukrzyca      | Random Forest | mediana SHAP 0,007 s, LIME 0,615 s, p = <0,001              | odrzucona               |
| H2       | Cukrzyca      | XGBoost       | mediana SHAP 0,030 s, LIME 0,534 s, p = <0,001              | odrzucona               |
| H2       | Choroba serca | Random Forest | mediana SHAP 0,002 s, LIME 0,033 s, p = <0,001              | odrzucona               |
| H2       | Choroba serca | XGBoost       | mediana SHAP 0,010 s, LIME 0,022 s, p = <0,001              | odrzucona               |
| H1       | Cukrzyca      | Random Forest | istotna przewaga SHAP: Spearman 4/4, Jaccard 0/4 poziomów ε | niepotwierdzona w pełni |
| H1       | Cukrzyca      | XGBoost       | istotna przewaga SHAP: Spearman 4/4, Jaccard 0/4 poziomów ε | niepotwierdzona w pełni |
| H1       | Choroba serca | Random Forest | istotna przewaga SHAP: Spearman 3/4, Jaccard 0/4 poziomów ε | niepotwierdzona w pełni |
| H1       | Choroba serca | XGBoost       | istotna przewaga SHAP: Spearman 0/4, Jaccard 0/4 poziomów ε | niepotwierdzona w pełni |

