# AgroRain

**Province-wise rainfall forecasting and agricultural guidance for Nepal**

AgroRain aims to turn historical rainfall and climate data into practical, province-level forecasts and agricultural guidance—for example, whether to apply fertilizer, transplant rice, or delay harvesting.

> AgroRain is a student group project in its research and model-development stage. District-level data is not sufficiently available for reliable district-wise forecasting, so the project will focus on Nepal's provinces.

## Project Members

- [Alex Adhikari](https://github.com/Coolcasca)
- [Trishna Maharjan](https://github.com/owikwoik)
- [Saksham](https://github.com/ironSakxam)

## Objective

Rainfall amount and timing both affect agricultural decisions. AgroRain will forecast rainfall for each province from its historical time series, then compare the forecast with crop-specific advisory thresholds. It will not present these results as district-level forecasts.

## Forecasting Scope

The prediction unit is a **province and forecast date**:

```text
province rainfall history + time and climate features
    -> forecast rainfall for that province
    -> province-level agricultural guidance
```

The intended output includes:

- Forecast rainfall in millimetres
- Province and forecast date
- A clear rain/no-rain indication
- Agricultural guidance based on the forecast amount
- Uncertainty and the latest data date, where available

The forecast horizon and time granularity will be selected after checking data coverage and the intended use case.

## Modeling Roadmap: Time-Series XGBoost

XGBoost is a supervised learning algorithm, not a time-series model by itself. AgroRain will represent each province's time series using features calculated only from information available before the forecast date.

```mermaid
flowchart LR
    A[Inspect and curate province data] --> B[Build time-ordered province series]
    B --> C[Create lag and rolling-window features]
    C --> D[Train XGBoost and baseline models]
    D --> E[Evaluate with chronological backtests]
    E --> F[Select model and forecast horizon]
    F --> G[Generate province forecasts]
    G --> H[Apply reviewed advisory rules]
    E -. iterate .-> C
```

### Planned stages

1. **Validate the data** — Confirm province mappings, date coverage, duplicate handling, missing values, units, and how subnational records represent rainfall. Keep the provenance of each curated series.
2. **Establish baselines** — Evaluate simple persistence and seasonal-naive forecasts before using a more complex model.
3. **Engineer time-series features** — For each province, create past-rainfall lags, rolling sums or averages, calendar and seasonal features, and only climate variables that are available at prediction time. Never use future observations to construct a feature.
4. **Train XGBoost** — Start with a rainfall-amount regressor. Because rainfall contains many zero-rain observations, compare it with a two-stage alternative: an XGBoost rain/no-rain classifier followed by an amount regressor for rainy observations. Keep the simpler approach unless the comparison supports the extra complexity.
5. **Backtest chronologically** — Train on earlier dates and validate on later dates using rolling-origin evaluation. Reserve the latest period for a final holdout where data length permits; do not randomly shuffle time-series rows.
6. **Compare and select** — Compare XGBoost against the baselines across provinces, seasons, and heavy-rain events. Tune using validation periods only and document the selected features, horizon, and limitations.
7. **Prepare forecasts and guidance** — Produce province-level outputs with data-freshness and uncertainty context, then connect them to transparent agricultural rules reviewed for relevant crops and seasons.

### Evaluation

Report metrics that reflect both ordinary and extreme rainfall, such as:

- **MAE** and **RMSE** for rainfall amounts
- Rain/no-rain **precision, recall, and F1-score** when evaluating a two-stage model
- Performance by province, season, and heavy-rain event
- Comparison with persistence and seasonal-naive baselines

Avoid relying on a single overall score: results should make it clear where the model performs well or poorly.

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

No license is currently included. A license should be added before public distribution or deployment.
