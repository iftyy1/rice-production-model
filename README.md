# Rice Production Prediction Model 🌾

Predicting **Aus (Aush) season rice yield and total production** across the districts of Bangladesh from satellite-derived vegetation indices and climate data, using an ensemble of tree-based regressors.

## Overview

Aus is one of Bangladesh's three rice seasons. This notebook asks a simple question: *can remote-sensing and weather signals for a district explain how much Aus rice it produces?*

It predicts two targets at once (multi-output regression):

| Target | Meaning |
|---|---|
| `Hectare (M.Ton)` | Yield: metric tons per hectare |
| `(M.Ton)` | Total production in metric tons |

## Data

`Indices and Production - Aush.csv`: 1,600 rows (district × year, starting in 2000) with 18 columns.

**Vegetation and crop indices**
- **NDVI**: Normalized Difference Vegetation Index
- **EVI**: Enhanced Vegetation Index
- **RGVI**
- **SAVI**: Soil-Adjusted Vegetation Index
- **LAI**: Leaf Area Index
- **FPAR**: Fraction of Photosynthetically Active Radiation
- **GPP**: Gross Primary Productivity
- **SMI**: Soil Moisture Index
- **CRCI**

**Climate**
- **LST**: Land Surface Temperature
- **Precipitation**
- **Evapotranspiration**
- **Radiation**

> The CSV isn't included in this repo. The notebook was built in Google Colab and reads it from `/content/`.

## Pipeline

1. **Cleaning**: normalise column names, convert `Radiation` from text to numbers, fill missing values (LST and production) with a distance-weighted KNN imputer, and drop outliers with the 1.5 × IQR rule. 1,093 rows remain.
2. **EDA**: feature distributions, a correlation heatmap, target distributions and pair plots.
3. **Feature engineering**: 11 new features, for 24 in total:
   - ratios: NDVI/EVI, Precipitation/LST, GPP/LAI
   - products: LAI × FPAR, Radiation × SMI
   - squares: NDVI², LAI², GPP²
   - log transforms: LAI, GPP, Precipitation
4. **Modelling**: an 80/20 train/test split with `RobustScaler`. Four models are trained with 5-fold cross-validation:
   - Random Forest
   - Extra Trees
   - Gradient Boosting
   - XGBoost
5. **Ensemble**: a `VotingRegressor` of all four models, wrapped in `MultiOutputRegressor`.
6. **Diagnostics**: model comparison plots, actual-vs-predicted plots, 95% bootstrap prediction intervals and learning curves.

## Results

Test-set scores for yield (`Hectare (M.Ton)`):

| Model | R² | RMSE | MAE | CV score |
|---|---|---|---|---|
| **Voting ensemble** | **0.249** | **0.316** | **0.235** | **0.303** |
| Extra Trees | 0.227 | 0.321 | 0.243 | 0.262 |
| XGBoost | 0.226 | 0.321 | 0.240 | 0.270 |
| Random Forest | 0.225 | 0.321 | 0.239 | 0.255 |
| Gradient Boosting | 0.173 | 0.332 | 0.243 | 0.241 |

On the test set, the ensemble predicts yield with about 11% MAPE. For total production its R² is about 0.25.

## Limitations and next steps

The indices alone explain only about a quarter of the variance, so the models are a baseline rather than a forecasting tool. Ideas to improve them:

- **Use cultivated area.** The `Hectares` column is in the data but not used as a feature. It should explain most of the variation in total production.
- **Add district and year effects.** Encode the district, or split the data by year rather than at random, so the model learns place-specific patterns and is tested on years it hasn't seen.
- **Use growing-season time series.** Seasonal series of the indices would carry more signal than one value per year.
- **Impute only the inputs.** Fill missing feature values, and drop rows with missing targets instead of imputing them.
- **Fix the prediction intervals.** The bootstrap 95% intervals only covered about 27% of test points, so they are too narrow and need recalibrating.

## Running it

Open `Rice_Production_Prediction_model.ipynb` in Google Colab or Jupyter, then upload the CSV to `/content/` (or change the path in the second cell) and run all cells.

The first cell installs the dependencies:

```
pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn plotly
```
