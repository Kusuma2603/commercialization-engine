# AI/ML Commercialization Decision Engine

Prototype that analyzes mock customer demo, sandbox usage, and commercial signals
for early-stage AI product concepts, and recommends a commercialization outcome
(Archive / Incubate / Customer Pilot / MVP Build / Reusable Asset) for each, with
model-grounded, plain-English explanations.

## Pipeline
`Customer signals -> ML pattern detection & scoring -> AI explanation -> Commercial decision`

## Run order
```bash
pip install pandas numpy scikit-learn shap matplotlib streamlit
python data_generation.py      # generates data/*.csv (5 linked tables)
python feature_engineering.py  # builds data/concept_features.csv
python model.py                # clustering + regression + classification -> data/concept_scores.csv
python explain.py              # SHAP narratives -> data/concept_scores_explained.csv
python visuals.py              # charts -> outputs/*.png
streamlit run app/dashboard.py # interactive dashboard
```

Or open `notebooks/commercialization_engine.ipynb` for the full walkthrough end-to-end.

## Structure
- `data_generation.py` — simulates 5 linked, deliberately noisy data tables
- `feature_engineering.py` — 8 business-meaningful engineered features per concept
- `model.py` — KMeans clustering + weak-supervision labeling + RandomForest regression/classification
- `explain.py` — SHAP-based, model-grounded narrative generation
- `visuals.py` — signal strength, feature importance, cluster, distribution, funnel charts
- `app/dashboard.py` — Streamlit dashboard
- `notebooks/commercialization_engine.ipynb` — fully executed end-to-end notebook
