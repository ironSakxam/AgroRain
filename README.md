# AgroRain

**District-wise rainfall prediction and agricultural guidance for Nepal**

AgroRain uses rainfall data and machine-learning models to predict rainfall for individual districts in Nepal. The goal is to translate rainfall forecasts into practical agricultural advice, such as whether to apply fertilizer, transplant rice, or delay harvesting.

> AgroRain is a student group project in its research and model-development stage.

## Project Members

- [Alex Adhikari](https://github.com/Coolcasca)
- [Trishna Maharjan](https://github.com/owikwoik)
- [Saksham](https://github.com/ironSakxam)

## Objective

Agricultural decisions depend on rainfall amount and timing, not only on whether rain is likely. AgroRain will estimate the rainfall amount for each district and compare the result with crop-specific advisory thresholds.

## District-wise Prediction

The prediction target is organized by district:

```text
district + recent rainfall + climate features + season
    -> predicted rainfall for the district
    -> district-specific agricultural advice
```

Each district will have its own forecast based on historical rainfall patterns and relevant climatic features. The system will present:

- Predicted rainfall in millimetres
- District name and forecast date
- No-rain or rainfall indication
- Agricultural advice based on the predicted amount
- Prediction confidence, uncertainty, and data freshness where available

## Proposed Model

AgroRain will use a **hurdle model** because many days have zero rainfall, while normal regression models can produce small, misleading rain values on dry days.

### Stage 1: Rain / No-Rain Classification

An XGBoost classifier will predict whether rainfall will occur in a district on a given day.

- **Output:** Rain or no rain
- **If no rain:** the final prediction is 0.0 mm
- **If rain:** the rainfall amount model continues to the next stage

### Stage 2: Rainfall Amount Regression

An XGBoost regressor will estimate how much rain will fall.

- The regressor will be trained only with days that experienced rainfall.
- It will learn rainfall amounts instead of mixing dry and wet days.
- It will use recent rainfall, seasonal, and climate features.

### Stage 3: Agricultural Advisory Rules

A transparent rule engine will convert rainfall predictions into suggestions:

- Fertilizer application
- Paddy transplanting
- Harvesting and crop drying
- Crop protection

The rules will be verified for the relevant crops, soils, seasons, and districts before being presented as recommendations.

## Model Input Features

The model may use:

- Rainfall on previous days
- 3-day, 7-day, and longer-period rainfall averages
- District location
- Month and season
- Temperature
- Humidity
- Pressure
- Wind speed
- Other climate variables that improve validation performance

## Data

The project data includes national, province, district, and legacy-zone rainfall information for Nepal.

The main available data sources are:

- Daily district rainfall records
- National rainfall records
- Province-level subnational rainfall
- District monthly climate records
- Historical 14-zone rainfall records
- Supporting rainfall forecasting research papers

Some district names and legacy administrative zones require review because Nepal's administrative boundaries have changed. Records that cannot be assigned unambiguously will not be forced into a modern province or district.

## Research References

The project is supported by research on rainfall prediction, machine-learning methods, zero-inflated precipitation, XGBoost, Random Forest, regression models, and Nepal-specific weather forecasting.

The supporting papers are available in [docs/research papers](docs/research%20papers/). They help inform the proposed hurdle model, feature selection, model evaluation, and rainfall-specific challenges.

The papers are included as supporting research and may be cited in the project report and future academic documentation.

## Model Evaluation

Model performance will be measured using time-based validation, ensuring that earlier observations are used to predict later observations rather than randomly mixing future and past data.

Possible evaluation measures include:

- Classification accuracy and F1-score for rain/no-rain prediction
- ROC-AUC and precision-recall metrics
- Mean absolute error for rainfall amount
- Root mean squared error
- District-wise performance comparison
- Performance across seasons and extreme rainfall events

## Agricultural Interpretation

The following examples illustrate how rainfall predictions may be used:

| Predicted rainfall | Example interpretation |
|---|---|
| Below 5 mm | Lower wash-off risk |
| 5-14 mm | Consider delaying fertilizer application |
| 15 mm or more | High wash-off risk |
| Below 2 mm | Potentially suitable for harvesting or drying |
| 2-9 mm | Protect harvested crops |
| 10 mm or more | Consider delaying harvest or drying |

These values are demonstration thresholds, not official agronomic recommendations. Final thresholds require validation with agricultural experts.

## Dataset Preparation

Source CSV files are stored in `docs/Raw Datasets/`. The curation script standardizes district names, adds province mappings, creates province-level aggregates, and writes generated CSV files to `docs/curated Datasets/`.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts\curate_csvs.py
```

The script reports districts and legacy zones that require manual administrative-boundary review in `docs/curated Datasets/curation_manifest.csv`.

## Responsible Use

- Predictions are probabilistic and should not replace local observation or expert advice.
- The system should clearly identify uncertainty and the date of the latest available data.
- District-wise results must be interpreted in the context of local geography and microclimates.
- Advisory thresholds should be crop-, soil-, season-, and district-specific.

## License

No license is currently included. A license should be added before public distribution or deployment.
