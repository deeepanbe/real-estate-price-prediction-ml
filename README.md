# Real Estate Price Prediction — ML Demo

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GradientBoosting-orange)

Predicts property prices with a Gradient Boosting Regressor, using engineered features (property age, room density, new-construction/premium-location flags) on top of the raw property attributes.

**This is a self-contained demo, not a deployed web app.** It generates 1,000 synthetic properties (sqft, bedrooms, bathrooms, year built, location score, renovation status → price via a realistic linear-plus-noise formula) if no `property_data.csv` is present, so it's runnable without a private dataset.

## Run it yourself

```bash
pip install -r requirements.txt
python predict_prices.py
```

## What it does

1. Loads (or generates) property records
2. Engineers 5 additional features: property age, total rooms, room-per-sqft density, new-construction flag (≤5 years), premium-location flag
3. Trains a Gradient Boosting Regressor (200 estimators)
4. Reports RMSE, MAE, R², and feature importance

## Actual output (reproducible — run it and you'll get this)

**R² = 0.983, RMSE = $40,407, MAE = $32,992** on 1,000 synthetic properties.

Square footage dominates the model (93% of feature importance) — expected, since it's the largest driver in the underlying price formula, with property age and location score as secondary factors.

**Context that matters:** this R² is high because the synthetic price formula is a clean, mostly-linear function of the same features the model trains on, with moderate noise layered in — real property data has far more unmodeled variation (neighborhood effects, market timing, condition, comparable sales) and a well-built model on real data more typically lands in the 0.75-0.90 R² range. The feature engineering and evaluation methodology here (age/density derived features, train/test split, RMSE+MAE+R² reported together) is the transferable part.

## Stack

Python, pandas, NumPy, scikit-learn (GradientBoostingRegressor), joblib.

## Author

[Deepanraj Arumugam](https://deeepanbe.github.io) — Data Analyst / BI Developer
