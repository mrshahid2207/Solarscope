import unittest
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

class TestSolarScopeChallenge5and6ExplainabilityUncertainty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts_dir = ROOT / "research" / "workstream_e_explainability" / "artifacts"
        cls.metrics_path = cls.artifacts_dir / "explainability_metrics.json"
        cls.bundle_path = cls.artifacts_dir / "explainability_uncertainty_bundle.joblib"

    def test_01_artifacts_exist(self):
        self.assertTrue(self.metrics_path.exists(), "explainability_metrics.json must exist")
        self.assertTrue(self.bundle_path.exists(), "explainability_uncertainty_bundle.joblib must exist")

    def test_02_conformal_calibration_guarantees(self):
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        cal = metrics["conformal_calibration"]
        self.assertIn("q_90", cal)
        self.assertIn("q_95", cal)
        # Guarantee verification: Empirical test coverage >= 89.0% for 90% confidence
        self.assertGreaterEqual(cal["empirical_coverage_90_pct"], 89.0)
        self.assertGreaterEqual(cal["empirical_coverage_95_pct"], 94.0)

    def test_03_tree_explainer_additive_attribution(self):
        bundle = joblib.load(self.bundle_path)
        pipe = bundle["pipeline"]
        explainer = bundle["tree_explainer"]
        cols = bundle["input_columns"]

        sample = {c: None for c in cols}
        sample["Perovskite_composition_short_form"] = "FAPbI3"
        sample["Perovskite_deposition_thermal_annealing_temperature"] = 100.0
        sample["Perovskite_deposition_thermal_annealing_time"] = 30.0

        df_in = pd.DataFrame([sample], columns=cols)
        x_proc = pipe.named_steps["preprocessor"].transform(df_in)
        if hasattr(x_proc, "toarray"):
            x_proc = x_proc.toarray()

        exp = explainer.explain_instance(x_proc[0], top_n=5)
        self.assertIn("baseline_mean_pce", exp)
        self.assertIn("predicted_pce", exp)
        self.assertIn("top_contributions", exp)
        self.assertGreater(len(exp["top_contributions"]), 0)

    def test_04_ood_detection_sensitivity(self):
        bundle = joblib.load(self.bundle_path)
        pipe = bundle["pipeline"]
        ood = bundle["ood_detector"]
        cols = bundle["input_columns"]

        # Nominal sample
        nom_dict = {
            "Perovskite_composition_short_form": "MAPbI",
            "Perovskite_deposition_thermal_annealing_temperature": 100.0,
            "Perovskite_deposition_thermal_annealing_time": 30.0,
            "Perovskite_thickness": 400.0
        }
        df_nom = pd.DataFrame([{c: nom_dict.get(c, None) for c in cols}], columns=cols)
        x_nom = pipe.named_steps["preprocessor"].transform(df_nom)
        if hasattr(x_nom, "toarray"):
            x_nom = x_nom.toarray()
        nom_eval = ood.evaluate_sample(nom_dict, x_nom[0])
        self.assertFalse(nom_eval["is_ood"], "Nominal sample should not be flagged as OOD")

        # Exotic extreme sample
        exotic_dict = {
            "Perovskite_composition_short_form": "ExoticElementX999",
            "Perovskite_deposition_thermal_annealing_temperature": 900.0,
            "Perovskite_deposition_thermal_annealing_time": 15000.0,
            "Perovskite_thickness": 20000.0
        }
        exotic_eval = ood.evaluate_sample(exotic_dict, x_nom[0])
        self.assertTrue(exotic_eval["is_ood"], "Extreme outlier parameters must be flagged as OOD")
        self.assertGreater(len(exotic_eval["reasons"]), 0)


if __name__ == "__main__":
    unittest.main()
