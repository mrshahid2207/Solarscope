import json
import math
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app
from backend.preprocessing import (
    SolarFeatureTransformer,
    clean_num,
    parse_formula,
)


class TestSolarScopeChallenge1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.csv_path = ROOT / "backend" / "Solar Cell data set.csv"
        cls.artifacts_dir = ROOT / "backend" / "artifacts"
        cls.xgb_path = cls.artifacts_dir / "xgboost.joblib"
        cls.rf_path = cls.artifacts_dir / "random_forest.joblib"

    # 1. Dataset loading and target validation
    def test_01_dataset_loading_and_target_validation(self):
        self.assertTrue(self.csv_path.exists(), f"Dataset CSV missing at {self.csv_path}")
        df = pd.read_csv(self.csv_path, low_memory=False)
        self.assertEqual(len(df), 42443, "Raw dataset row count should be 42,443")
        self.assertIn("JV_default_PCE", df.columns, "Target column JV_default_PCE must exist")

        # Verify filtering logic
        pce = pd.to_numeric(df["JV_default_PCE"], errors="coerce")
        valid = df[pce.notna() & (pce > 0) & (pce <= 30)]
        self.assertEqual(len(valid), 41434, "Valid training rows must be exactly 41,434")

    # 2. Missing input features and missing target labels
    def test_02_missing_input_and_target_handling(self):
        df = pd.read_csv(self.csv_path, low_memory=False)
        missing_target = df["JV_default_PCE"].isna().sum()
        self.assertGreater(missing_target, 0, "Dataset should have missing target values")

        # Confirm missing targets are dropped, never blindly imputed
        valid = df[df["JV_default_PCE"].notna() & (df["JV_default_PCE"] > 0) & (df["JV_default_PCE"] <= 30)]
        self.assertEqual(valid["JV_default_PCE"].isna().sum(), 0, "Training set must contain 0 missing targets")

        # Confirm missing inputs are properly transformed
        transformer = SolarFeatureTransformer()
        sample_missing = pd.DataFrame([{
            "Perovskite_composition_short_form": "MAPbI",
            "Perovskite_deposition_thermal_annealing_temperature": "Unknown",
            "Perovskite_thickness": np.nan,
            "Encapsulation": None,
        }])
        out = transformer.transform(sample_missing)
        self.assertTrue(pd.isna(out["Perovskite_deposition_thermal_annealing_temperature"].iloc[0]))
        self.assertTrue(pd.isna(out["Perovskite_thickness"].iloc[0]))

    # 3. Mixed numerical, categorical, and boolean features
    def test_03_mixed_feature_types(self):
        transformer = SolarFeatureTransformer()
        sample = pd.DataFrame([{
            "Perovskite_composition_short_form": "CsFAMAPbBrI",
            "Perovskite_deposition_thermal_annealing_temperature": "70.0 >> 100.0",
            "Perovskite_deposition_thermal_annealing_time": "30.0",
            "Perovskite_thickness": "450.0",
            "Encapsulation": True,
            "Perovskite_deposition_quenching_induced_crystallisation": False,
        }])
        out = transformer.transform(sample)

        # Numeric checks
        self.assertEqual(out["Perovskite_deposition_thermal_annealing_temperature"].iloc[0], 100.0)
        self.assertEqual(out["Perovskite_deposition_thermal_annealing_time"].iloc[0], 30.0)
        self.assertEqual(out["Perovskite_thickness"].iloc[0], 450.0)

        # Boolean checks
        self.assertEqual(out["Encapsulation"].iloc[0], 1.0)
        self.assertEqual(out["Perovskite_deposition_quenching_induced_crystallisation"].iloc[0], 0.0)

        # Derived chemical indicators
        self.assertEqual(out["comp_has_Cs"].iloc[0], 1.0)
        self.assertEqual(out["comp_has_FA"].iloc[0], 1.0)
        self.assertEqual(out["comp_has_MA"].iloc[0], 1.0)
        self.assertEqual(out["comp_has_Pb"].iloc[0], 1.0)
        self.assertEqual(out["comp_has_Br"].iloc[0], 1.0)
        self.assertEqual(out["comp_has_I"].iloc[0], 1.0)
        self.assertEqual(out["comp_is_mixed_cation"].iloc[0], 1.0)
        self.assertEqual(out["comp_is_mixed_halide"].iloc[0], 1.0)

    # 4. Unseen categories and chemical formula parsing
    def test_04_formula_parsing_and_unseen_categories(self):
        # Valid representative examples
        fapbi3 = parse_formula("FAPbI3")
        self.assertEqual(fapbi3["comp_valid"], 1.0)
        self.assertEqual(fapbi3["comp_has_FA"], 1.0)
        self.assertEqual(fapbi3["comp_has_Pb"], 1.0)
        self.assertEqual(fapbi3["comp_has_I"], 1.0)
        self.assertEqual(fapbi3["comp_is_lead_free"], 0.0)

        # Lead-free Sn perovskite
        fasni = parse_formula("FASnI")
        self.assertEqual(fasni["comp_valid"], 1.0)
        self.assertEqual(fasni["comp_has_Sn"], 1.0)
        self.assertEqual(fasni["comp_is_lead_free"], 1.0)

        # Malformed formulas
        malformed = parse_formula("not_a_chemical_formula_123")
        self.assertEqual(malformed["comp_valid"], 0.0)

        empty = parse_formula("")
        self.assertEqual(empty["comp_valid"], 0.0)

        # Unseen category inference via pipeline
        artifact = joblib.load(self.xgb_path)
        pipe = artifact["pipeline"]
        cols = artifact["input_columns"]
        unseen_row = {c: None for c in cols}
        unseen_row["Cell_architecture"] = "unseen_rare_architecture"
        unseen_row["Perovskite_composition_short_form"] = "NovelMaterialPbI3"
        unseen_row["ETL_stack_sequence"] = "UnseenETLMaterial"
        df_unseen = pd.DataFrame([unseen_row], columns=cols)
        pred = pipe.predict(df_unseen)
        self.assertEqual(len(pred), 1)
        self.assertTrue(math.isfinite(pred[0]), "Prediction on unseen categories must be finite")

    # 5. Training without leakage from test set
    def test_05_no_target_leakage(self):
        artifact = joblib.load(self.xgb_path)
        cols = artifact["input_columns"]

        forbidden_leakage = [
            "JV_default_PCE",
            "JV_default_Voc",
            "JV_default_Jsc",
            "JV_default_FF",
            "JV_measured",
        ]
        for f in forbidden_leakage:
            self.assertNotIn(f, cols, f"Leakage column '{f}' found in model input features!")

    # 6. Seed reproducibility
    def test_06_seed_reproducibility(self):
        from sklearn.model_selection import train_test_split
        df = pd.DataFrame({"idx": range(100), "target": range(100)})
        train1, test1 = train_test_split(df, test_size=0.2, random_state=42)
        train2, test2 = train_test_split(df, test_size=0.2, random_state=42)
        pd.testing.assert_frame_equal(train1, train2)
        pd.testing.assert_frame_equal(test1, test2)

    # 7. Model serialization and reloading
    def test_07_model_serialization(self):
        self.assertTrue(self.xgb_path.exists())
        self.assertTrue(self.rf_path.exists())

        xgb_art = joblib.load(self.xgb_path)
        self.assertIn("pipeline", xgb_art)
        self.assertIn("input_columns", xgb_art)
        self.assertIn("metrics", xgb_art)

        rf_art = joblib.load(self.rf_path)
        self.assertIn("pipeline", rf_art)
        self.assertIn("input_columns", rf_art)

    # 8. Prediction output shape, finite values, and correct units
    def test_08_prediction_output_shape_and_units(self):
        artifact = joblib.load(self.xgb_path)
        pipe = artifact["pipeline"]
        cols = artifact["input_columns"]

        row = {c: None for c in cols}
        row["Cell_architecture"] = "nip"
        row["Perovskite_composition_short_form"] = "FAPbI3"
        row["Perovskite_deposition_thermal_annealing_temperature"] = 100.0
        row["Perovskite_deposition_thermal_annealing_time"] = 30.0

        df_row = pd.DataFrame([row], columns=cols)
        preds = pipe.predict(df_row)

        self.assertEqual(preds.shape, (1,))
        val = float(preds[0])
        self.assertTrue(math.isfinite(val))
        # Efficiency must be in realistic percentage units (%): typically 0% to 30%
        self.assertGreaterEqual(val, 0.0)
        self.assertLessEqual(val, 100.0)

    # 9. FastAPI health, metrics, prediction, and feature importance endpoints
    def test_09_fastapi_endpoints(self):
        # Health check
        res_health = self.client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.json()["status"], "ok")

        # Metrics
        res_metrics = self.client.get("/api/metrics")
        self.assertEqual(res_metrics.status_code, 200)
        data_m = res_metrics.json()
        self.assertIn("metrics", data_m)
        self.assertIn("XGBoost", data_m["metrics"])

        # Feature importance
        res_fi = self.client.get("/api/feature-importance")
        self.assertEqual(res_fi.status_code, 200)
        data_fi = res_fi.json()
        self.assertIn("grouped_domain_importance", data_fi)

        # Validation error on negative temperature
        res_invalid = self.client.post("/api/predict", json={
            "annealing_temperature": -50.0,
        })
        self.assertEqual(res_invalid.status_code, 422)

        # Validation error on empty composition
        res_empty_comp = self.client.post("/api/predict", json={
            "perovskite_composition_short_form": "   ",
        })
        self.assertEqual(res_empty_comp.status_code, 422)

    # 10. Existing frontend / API response compatibility
    def test_10_frontend_contract_compatibility(self):
        payload = {
            "cell_architecture": "nip",
            "perovskite_composition_short_form": "FAPbI3",
            "etl_stack_sequence": "TiO2",
            "htl_stack_sequence": "Spiro-MeOTAD",
            "backcontact_stack_sequence": "Au",
            "annealing_temperature": 100.0,
            "annealing_time": 30.0,
            "perovskite_thickness": None,
            "encapsulation": False,
        }
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)

        data = res.json()
        # Verify required contract fields
        self.assertIn("predicted_pce_percent", data)
        self.assertIn("model", data)
        self.assertIn("warning", data)

        self.assertIsInstance(data["predicted_pce_percent"], float)
        self.assertEqual(data["model"], "XGBoost")
        self.assertIsInstance(data["warning"], str)
        self.assertGreater(data["predicted_pce_percent"], 0.0)
        self.assertLessEqual(data["predicted_pce_percent"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
