# Income Classification: Adult Census Income

**Machine Learning Methods** course project (Military University of Technology, Faculty of Cybernetics). Predicting whether a person's annual income exceeds $50K based on US census data. The project examines how the choice of the hyperparameter optimization metric (`f1` vs `precision`) affects the precision–recall trade-off.

## Data

[Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) (UCI / Kaggle), file `data/adult.csv`.

- ~32.5k records, class balance ~76% / ~24%
- missing values marked as `?` (workclass, occupation, native.country)

## Methodology

- 3 tree-based models: `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`
- 4 preprocessing variants: `baseline`, `missing_cat`, `target_enc`, `full`
- `GridSearchCV` run separately for the `f1` and `precision` metrics (12 variant × model combinations per experiment)
- search results are saved to `data/gridsearch_results*.json`, so subsequent runs load completed combinations

## Key findings

1. The precision–recall trade-off follows directly from the optimization metric: optimizing for `precision` reduces false alarms at the cost of more missed positives.
2. XGBoost performs best when optimizing for `f1`, RandomForest when optimizing for `precision`.
3. The preprocessing variant matters less than the model and metric; `target_enc` (TargetEncoder for `native.country`) gives a small gain.
4. ROC-AUC is stable across experiments; differences only appear once probabilities are thresholded.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook MUMa_projekt.ipynb
```

Setting `QUICK_MODE=True` in the first section of the notebook uses reduced hyperparameter grids for a quick run.

## Files

- `MUMa_projekt.ipynb` – notebook with the whole project (in Polish)
- `data/` – data and saved GridSearchCV results
- `docs/Sprawozdanie_MUMa_Projekt.pdf` – project report (in Polish)
- `docs/Prezentacja_MUMa_Projekt.pptx` – presentation (in Polish)

## Author

Seweryn Lipski
