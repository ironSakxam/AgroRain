import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "docs" / "curated Datasets" / "province_monthly_climate_curated.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "koshi_monthly_rainfall_model"
PROVINCE = "Koshi"
TARGET = "rainfall_mm"
CLIMATE_FEATURES = (
    "rainfall_mm",
    "temperature_c",
    "humidity_percent",
    "pressure_kpa",
    "wind_speed_10m",
)
FEATURES = tuple(f"{name}_lag_1" for name in CLIMATE_FEATURES) + (
    "target_month_sin",
    "target_month_cos",
)
MODEL_PARAMETERS = {
    "objective": "reg:squarederror",
    "n_estimators": 300,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 0.9,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 42,
}


def load_koshi_data(path=DEFAULT_DATA):
    """Load and validate the curated monthly climate table for Koshi only."""
    data = pd.read_csv(path)
    required = {"province", "date", *CLIMATE_FEATURES}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Data is missing required columns: {sorted(missing_columns)}")

    data = data.loc[data["province"].eq(PROVINCE)].copy()
    if data.empty:
        raise ValueError(f"No rows found for province {PROVINCE!r}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Koshi data contains invalid dates")
    data["_month"] = data["date"].dt.to_period("M")
    if data["_month"].duplicated().any():
        raise ValueError("Koshi data must have exactly one row per month")

    for column in CLIMATE_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)

    if (data[TARGET].dropna() < 0).any():
        raise ValueError("Rainfall labels cannot be negative")
    if not data["temperature_c"].dropna().ge(-273.15).all():
        raise ValueError("Temperature values cannot be below absolute zero")
    if not data["humidity_percent"].dropna().between(0, 100).all():
        raise ValueError("Humidity values must be between 0 and 100 percent")
    if not data["pressure_kpa"].dropna().gt(0).all():
        raise ValueError("Pressure values must be positive")
    if not data["wind_speed_10m"].dropna().ge(0).all():
        raise ValueError("Wind speed values cannot be negative")
    data = data.dropna(subset=[TARGET]).sort_values("_month").reset_index(drop=True)
    if data.empty:
        raise ValueError("Koshi data contains no valid rainfall labels")
    return data


def build_supervised_frame(data):
    """Pair each month's observations with rainfall in the following month."""
    records = []
    indexed = data.set_index("_month")
    months = list(indexed.index)
    rainfall_by_month = indexed[TARGET]

    for current_month, target_month in zip(months, months[1:]):
        if target_month != current_month + 1:
            continue
        current = indexed.loc[current_month]
        target = indexed.loc[target_month]
        month_number = target_month.month
        row = {
            f"{column}_lag_1": current[column]
            for column in CLIMATE_FEATURES
        }
        row["target_month_sin"] = math.sin(2 * math.pi * month_number / 12)
        row["target_month_cos"] = math.cos(2 * math.pi * month_number / 12)
        row["forecast_month"] = str(target_month)
        row["target"] = float(target[TARGET])

        seasonal_reference = target_month - 12
        row["seasonal_naive"] = (
            float(rainfall_by_month.loc[seasonal_reference])
            if seasonal_reference in rainfall_by_month.index
            else np.nan
        )
        records.append(row)

    if len(records) < 60:
        raise ValueError(
            f"Only {len(records)} usable next-month labels; at least 60 are required"
        )
    return pd.DataFrame.from_records(records)


def chronological_split(frame):
    """Split in date order: 70% train, 15% validation, and 15% final test."""
    frame = frame.sort_values("forecast_month").reset_index(drop=True)
    train_end = int(len(frame) * 0.70)
    validation_end = train_end + int(len(frame) * 0.15)
    if train_end < 24 or validation_end <= train_end or validation_end >= len(frame):
        raise ValueError("Not enough samples for chronological train/validation/test splits")
    return (
        frame.iloc[:train_end].copy(),
        frame.iloc[train_end:validation_end].copy(),
        frame.iloc[validation_end:].copy(),
    )


def _fit_model(training_frame):
    features = training_frame.loc[:, FEATURES].astype(float)
    medians = features.median()
    if medians.isna().any():
        missing = medians[medians.isna()].index.tolist()
        raise ValueError(f"Cannot impute features with no training values: {missing}")
    model = XGBRegressor(**MODEL_PARAMETERS)
    model.fit(features.fillna(medians), training_frame["target"].astype(float))
    return model, {name: float(value) for name, value in medians.items()}


def _predict(model, medians, frame):
    features = frame.loc[:, FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    return model.predict(features.fillna(pd.Series(medians)))


def _regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if not len(actual):
        raise ValueError("Cannot calculate regression metrics for an empty split")
    errors = predicted - actual
    return {
        "samples": int(len(actual)),
        "mae_mm": float(np.mean(np.abs(errors))),
        "rmse_mm": float(np.sqrt(np.mean(np.square(errors)))),
    }


def _baseline_metrics(frame):
    usable = frame.loc[frame["seasonal_naive"].notna()]
    if usable.empty:
        return {"samples": 0, "mae_mm": None, "rmse_mm": None}
    return _regression_metrics(usable["target"], usable["seasonal_naive"])


def train(data_path=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT):
    data = load_koshi_data(data_path)
    supervised = build_supervised_frame(data)
    training, validation, test = chronological_split(supervised)

    validation_model, validation_medians = _fit_model(training)
    validation_metrics = {
        "xgboost": _regression_metrics(
            validation["target"], _predict(validation_model, validation_medians, validation)
        ),
        "seasonal_naive": _baseline_metrics(validation),
    }

    development = pd.concat([training, validation], ignore_index=True)
    model, medians = _fit_model(development)
    test_metrics = {
        "xgboost": _regression_metrics(
            test["target"], _predict(model, medians, test)
        ),
        "seasonal_naive": _baseline_metrics(test),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(output_dir / "model.json")
    metrics = {
        "province": PROVINCE,
        "target": "rainfall_mm for the following calendar month",
        "data_rows": int(len(data)),
        "supervised_samples": int(len(supervised)),
        "data_start": str(data["_month"].min()),
        "data_end": str(data["_month"].max()),
        "split_ranges": {
            "train": [training["forecast_month"].iloc[0], training["forecast_month"].iloc[-1]],
            "validation": [
                validation["forecast_month"].iloc[0],
                validation["forecast_month"].iloc[-1],
            ],
            "test": [test["forecast_month"].iloc[0], test["forecast_month"].iloc[-1]],
        },
        "validation": validation_metrics,
        "test": test_metrics,
    }
    metadata = {
        "format_version": 1,
        "province": PROVINCE,
        "target": "next_month_rainfall_mm",
        "features": list(FEATURES),
        "feature_medians": medians,
        "model_parameters": MODEL_PARAMETERS,
        "xgboost_version": xgboost.__version__,
        "data_file": Path(data_path).name,
        "training_target_end": development["forecast_month"].iloc[-1],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def predict_next_month(input_path, model_dir=DEFAULT_OUTPUT):
    """Predict next-month rainfall from one latest observed Koshi month."""
    input_data = pd.read_csv(input_path)
    required = {"province", "date", *CLIMATE_FEATURES}
    missing_columns = required.difference(input_data.columns)
    if missing_columns:
        raise ValueError(f"Prediction input is missing columns: {sorted(missing_columns)}")
    if len(input_data) != 1:
        raise ValueError("Prediction input must contain exactly one latest monthly row")
    if input_data.iloc[0]["province"] != PROVINCE:
        raise ValueError(f"Prediction input province must be exactly {PROVINCE!r}")

    date = pd.to_datetime(input_data.iloc[0]["date"], errors="coerce")
    if pd.isna(date):
        raise ValueError("Prediction input contains an invalid date")
    row = input_data.iloc[0]
    feature_values = {}
    for column in CLIMATE_FEATURES:
        value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
        feature_values[f"{column}_lag_1"] = value
    rainfall = feature_values["rainfall_mm_lag_1"]
    if pd.notna(rainfall) and rainfall < 0:
        raise ValueError("Prediction input rainfall cannot be negative")
    temperature = feature_values["temperature_c_lag_1"]
    if pd.notna(temperature) and temperature < -273.15:
        raise ValueError("Prediction input temperature cannot be below absolute zero")
    humidity = feature_values["humidity_percent_lag_1"]
    if pd.notna(humidity) and not 0 <= humidity <= 100:
        raise ValueError("Prediction input humidity must be between 0 and 100 percent")
    pressure = feature_values["pressure_kpa_lag_1"]
    if pd.notna(pressure) and pressure <= 0:
        raise ValueError("Prediction input pressure must be positive")
    wind_speed = feature_values["wind_speed_10m_lag_1"]
    if pd.notna(wind_speed) and wind_speed < 0:
        raise ValueError("Prediction input wind speed cannot be negative")

    forecast_month = date.to_period("M") + 1
    month_number = forecast_month.month
    feature_values["target_month_sin"] = math.sin(2 * math.pi * month_number / 12)
    feature_values["target_month_cos"] = math.cos(2 * math.pi * month_number / 12)

    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("province") != PROVINCE or metadata.get("features") != list(FEATURES):
        raise ValueError("Saved model metadata is incompatible with this prediction workflow")
    model = XGBRegressor()
    model.load_model(model_dir / "model.json")
    feature_frame = pd.DataFrame([feature_values], columns=FEATURES)
    prediction = float(_predict(model, metadata["feature_medians"], feature_frame)[0])
    return {
        "province": PROVINCE,
        "forecast_month": str(forecast_month),
        "predicted_rainfall_mm": max(0.0, prediction),
    }


def main():
    parser = argparse.ArgumentParser(description="Koshi next-month rainfall model")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train, evaluate, and save the model")
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)

    predict_parser = subparsers.add_parser("predict", help="predict from one latest month")
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT)

    arguments = parser.parse_args()
    if arguments.command == "train":
        print(json.dumps(train(arguments.data, arguments.output_dir), indent=2))
    else:
        print(json.dumps(predict_next_month(arguments.input, arguments.model_dir), indent=2))


if __name__ == "__main__":
    main()
