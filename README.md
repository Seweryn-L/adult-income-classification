# Klasyfikacja dochodu: Adult Census Income

Projekt z przedmiotu **Metody Uczenia Maszynowego** (WAT, WCY). Predykcja, czy roczny dochód osoby przekracza 50 tys. USD, na podstawie danych ze spisu ludności USA. Projekt bada, jak wybór metryki optymalizacji hiperparametrów (`f1` vs `precision`) wpływa na kompromis precision–recall.

## Dane

[Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) (UCI / Kaggle), plik `data/adult.csv`.

- ok. 32,5 tys. rekordów, klasy ~76% / ~24%
- braki oznaczone `?` (workclass, occupation, native.country)

## Metodyka

- 3 modele drzewiaste: `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`
- 4 warianty preprocessingu: `baseline`, `missing_cat`, `target_enc`, `full`
- `GridSearchCV` uruchamiany osobno dla metryk `f1` i `precision` (12 kombinacji wariant × model w każdym eksperymencie)
- wyniki przeszukiwania są zapisywane w `data/gridsearch_results*.json`, więc kolejne uruchomienia wczytują gotowe kombinacje

## Najważniejsze wnioski

1. Kompromis precision–recall wynika bezpośrednio z wyboru metryki optymalizacji: `precision` zmniejsza liczbę fałszywych alarmów kosztem przeoczeń.
2. Przy optymalizacji pod `f1` najlepszy jest XGBoost, pod `precision` RandomForest.
3. Wariant preprocessingu ma drugorzędne znaczenie; niewielką korzyść daje `target_enc` (TargetEncoder dla `native.country`).
4. ROC-AUC jest stabilne między eksperymentami, różnice pojawiają się dopiero przy progowaniu.

## Uruchomienie

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook MUMa_projekt.ipynb
```

Flaga `QUICK_MODE=True` w pierwszej sekcji notebooka włącza okrojone siatki hiperparametrów do szybkiego przebiegu.

## Pliki

- `MUMa_projekt.ipynb` – notebook z całym projektem
- `data/` – dane i zapisane wyniki GridSearchCV
- `docs/Sprawozdanie_MUMa_Projekt.pdf` – sprawozdanie
- `docs/Prezentacja_MUMa_Projekt.pptx` – prezentacja

## Autor

Seweryn Lipski
