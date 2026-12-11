# AgroRain

**Province-wise rainfall forecasting and agricultural guidance for Nepal**

AgroRain aims to turn historical rainfall and climate data into practical, province-level forecasts and agricultural guidance—for example, whether to apply fertilizer, transplant rice, or delay harvesting. The first implemented model is a research baseline for Koshi Province only; it does not yet generate agricultural guidance.

> AgroRain is a student group project in its research and model-development stage. District-level data is not sufficiently available for reliable district-wise forecasting, so the project will focus on Nepal's provinces.

## Project Members

- [Alex Adhikari](https://github.com/owikwoik)
- [Trishna Maharjan](https://github.com/Coolcasca)
- [Saksham](https://github.com/ironSakxam)

## Objective

Rainfall amount and timing both affect agricultural decisions. The long-term goal is to forecast rainfall at province level and compare forecasts with reviewed crop-specific advisory thresholds. V1 is restricted to Koshi and makes no advisory recommendation.

## Model V1: Koshi Monthly Rainfall

V1 is a supervised **regression** model: it predicts the next calendar month's continuous rainfall amount in millimetres for Koshi. It is not a rain/no-rain classifier. The model uses only one month's prior observations and the forecast month's season:

- Previous-month rainfall (`rainfall_mm`)
- Previous-month temperature, humidity, pressure, and 10 m wind speed
- Sine and cosine encodings of the forecast month

The source is `docs/curated Datasets/province_monthly_climate_curated.csv`. Its `province` field is created by `scripts/curate_csvs.py` using the project's district-to-province mapping; the Koshi subset has 468 consecutive monthly rows from January 1981 through December 2019, with a valid rainfall label in every row. `rainfall_mm` is the mean of available mapped district-level `PRECTOT` observations, not a district forecast or a spatially uniform provincial measurement. The model filters the explicit `province == "Koshi"` value and does not infer geography from names at training time.

### Pipeline

1. **Input data:** read the curated monthly climate CSV, requiring province, date, rainfall, temperature, humidity, pressure, and wind columns.
2. **Koshi filtering and validation:** keep only the exact Koshi province value; reject invalid dates and duplicate months; discard rows without a rainfall label; reject negative rainfall. Months with no adjacent next-month observation are not used as training examples.
3. **Preprocessing:** for each example, use the previous month's five climate values and encode the target month with sine/cosine. Missing predictor values are imputed using medians computed from training data only. Metadata, province names, and target-month climate values are not model features.
4. **Training:** train an XGBoost regressor with fixed, recorded parameters. Keep time order: 70% training, 15% validation, and 15% final test. The validation period is reported separately; the final model is refit on train plus validation. The final test period is not used for fitting or parameter selection.
5. **Evaluation:** report mean absolute error (MAE) and root mean squared error (RMSE), in millimetres, alongside a seasonal-naive baseline (rainfall from the same month one year earlier).
6. **Saved model:** training writes `outputs/koshi_monthly_rainfall_model/model.json`, `metadata.json` (including preprocessing medians and model parameters), and `metrics.json`. The XGBoost JSON model is reloaded for inference.
7. **Prediction:** supply exactly one latest observed Koshi month using the same input columns. The model returns the following month's predicted rainfall in millimetres; negative predictions are clipped to zero.

### V1 evaluation

Measured by running the training command on the repository's curated data:

| Period | Method | Samples | MAE (mm) | RMSE (mm) |
|---|---|---:|---:|---:|
| Validation (2008-04 to 2014-01) | XGBoost | 70 | 39.90 | 62.67 |
| Validation (2008-04 to 2014-01) | Seasonal naive | 70 | 38.52 | 61.23 |
| Final test (2014-02 to 2019-12) | XGBoost | 71 | 47.38 | 72.58 |
| Final test (2014-02 to 2019-12) | Seasonal naive | 71 | 45.41 | 82.11 |

XGBoost has worse validation MAE and RMSE than the baseline. On the final test it has worse MAE but better RMSE. These results do not establish that it is consistently better or accurate; the test set is small and the final-period behavior varies by metric.

### Setup, training, and prediction

From the repository root:

```powershell
python -m pip install -r requirements.txt
python scripts\koshi_rainfall_model.py train
python scripts\koshi_rainfall_model.py predict --input latest_koshi_month.csv
python -m unittest discover -s tests -v
```

`latest_koshi_month.csv` must contain one row with `province,date,rainfall_mm,temperature_c,humidity_percent,pressure_kpa,wind_speed_10m`. `province` must be exactly `Koshi`; `date` identifies the observed month. For example, the last available repository row is December 2019, so using it would forecast January 2020—not a current forecast. Input values for predictors may be missing and are imputed from the saved training medians.

### Limitations

- The curated source ends in December 2019. There is no recent monthly observation in this dataset, so it cannot produce a current forecast without updated data in the same schema.
- The target is an average of available mapped district observations. District coverage and averaging may not capture all parts of Koshi or local microclimates.
- This is a one-month-ahead estimate, not daily or district-level rainfall. It does not predict rain probabilities, extreme events reliably, crop outcomes, or fertilizer/harvest recommendations.
- Only one chronological holdout is reported; there are no calibrated uncertainty intervals or multi-year rolling backtests. The results are research evaluation, not evidence of operational accuracy.

## Data

The repository contains national and subnational rainfall data, district-level source files with limited coverage, historical legacy-zone records, and climate data. Since district-level coverage is insufficient for the planned predictions, the modeling target is province-level rainfall.

Available sources include:

- Province-level subnational rainfall records
- National rainfall records
- District rainfall records, used only where appropriate for data exploration or aggregation
- District and province monthly climate records
- Historical 14-zone rainfall records, which require careful administrative-boundary mapping
- Supporting rainfall-forecasting research papers

Nepal's administrative boundaries have changed over time. Do not assign a historical district or legacy zone to a modern province unless the mapping is unambiguous. Document aggregation and mapping decisions, and exclude unresolved records rather than silently forcing a match.

## Agricultural Interpretation

The following examples illustrate how rainfall forecasts may inform guidance:

| Forecast rainfall | Example interpretation |
|---|---|
| Below 5 mm | Lower wash-off risk |
| 5–14 mm | Consider delaying fertilizer application |
| 15 mm or more | High wash-off risk |
| Below 2 mm | Potentially suitable for harvesting or drying |
| 2–9 mm | Protect harvested crops |
| 10 mm or more | Consider delaying harvest or drying |

These are demonstration thresholds, not official agronomic recommendations. Final thresholds require validation with agricultural experts and should account for crop, soil, season, and local conditions. Province-level forecasts cannot represent every local microclimate.

## Dataset Preparation

Source CSV files are stored in [`docs/Raw Datasets/`](docs/Raw%20Datasets/). The curation script standardizes district names, adds province mappings, creates province-level datasets, and writes generated CSV files to [`docs/curated Datasets/`](docs/curated%20Datasets/).

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts\curate_csvs.py
```

The script reports districts and legacy zones that need manual administrative-boundary review in `docs/curated Datasets/curation_manifest.csv`.

## Research References

Research on rainfall prediction, machine learning, zero-inflated precipitation, XGBoost, and Nepal-specific weather forecasting informs the modeling roadmap. Supporting papers are available in [`docs/research papers/`](docs/research%20papers/).

## Responsible Use

- Forecasts are estimates, not a replacement for local observation or expert advice.
- Clearly show uncertainty, the forecast date, and the latest available data date.
- Describe results as province-level; do not imply district-level precision.
- Review advisory thresholds with agricultural experts before presenting them as recommendations.
- Monitor errors across provinces, seasons, and extreme rainfall events.

## License

No license is currently included. 
