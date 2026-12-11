import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.koshi_rainfall_model import (
    DEFAULT_DATA,
    FEATURES,
    build_supervised_frame,
    load_koshi_data,
    predict_next_month,
    train,
)


class KoshiRainfallModelTests(unittest.TestCase):
    def test_training_data_is_koshi_only_and_complete_monthly(self):
        data = load_koshi_data(DEFAULT_DATA)

        self.assertEqual(set(data["province"]), {"Koshi"})
        self.assertEqual(len(data), 468)
        self.assertFalse(data["_month"].duplicated().any())
        self.assertTrue(data["rainfall_mm"].notna().all())

    def test_target_uses_next_month_and_features_use_only_previous_month(self):
        data = load_koshi_data(DEFAULT_DATA)
        supervised = build_supervised_frame(data)

        first = supervised.iloc[0]
        self.assertEqual(first["forecast_month"], "1981-02")
        self.assertAlmostEqual(
            first["rainfall_mm_lag_1"],
            data.loc[data["_month"].eq(pd.Period("1981-01")), "rainfall_mm"].iloc[0],
        )
        self.assertAlmostEqual(
            first["target"],
            data.loc[data["_month"].eq(pd.Period("1981-02")), "rainfall_mm"].iloc[0],
        )
        self.assertEqual(tuple(column for column in supervised if column in FEATURES), FEATURES)

    def test_saved_model_reloads_and_rejects_non_koshi_input(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "model"
            train(DEFAULT_DATA, output_dir)
            source = load_koshi_data(DEFAULT_DATA).iloc[-1]
            input_path = Path(temporary_directory) / "latest_month.csv"
            pd.DataFrame(
                [
                    {
                        "province": "Koshi",
                        "date": source["date"],
                        "rainfall_mm": source["rainfall_mm"],
                        "temperature_c": source["temperature_c"],
                        "humidity_percent": source["humidity_percent"],
                        "pressure_kpa": source["pressure_kpa"],
                        "wind_speed_10m": source["wind_speed_10m"],
                    }
                ]
            ).to_csv(input_path, index=False)
            prediction = predict_next_month(input_path, output_dir)
            repeated_prediction = predict_next_month(input_path, output_dir)

            self.assertEqual(prediction["forecast_month"], "2020-01")
            self.assertGreaterEqual(prediction["predicted_rainfall_mm"], 0)
            self.assertAlmostEqual(
                prediction["predicted_rainfall_mm"],
                repeated_prediction["predicted_rainfall_mm"],
            )

            input_frame = pd.read_csv(input_path)
            input_frame["humidity_percent"] = ""
            input_frame.to_csv(input_path, index=False)
            imputed_prediction = predict_next_month(input_path, output_dir)
            self.assertGreaterEqual(imputed_prediction["predicted_rainfall_mm"], 0)

            input_frame = pd.read_csv(input_path)
            input_frame["rainfall_mm"] = -1
            input_frame.to_csv(input_path, index=False)
            with self.assertRaisesRegex(ValueError, "rainfall cannot be negative"):
                predict_next_month(input_path, output_dir)

            input_frame = pd.read_csv(input_path)
            input_frame["province"] = "Bagmati"
            input_frame.to_csv(input_path, index=False)
            with self.assertRaisesRegex(ValueError, "province must be exactly"):
                predict_next_month(input_path, output_dir)


if __name__ == "__main__":
    unittest.main()
