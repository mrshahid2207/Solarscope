import unittest
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

class TestSolarScopeChallenge4MultiOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts_dir = ROOT / "research" / "workstream_d_multioutput" / "artifacts"
        cls.metrics_path = cls.artifacts_dir / "multioutput_metrics.json"
        cls.model_path = cls.artifacts_dir / "multioutput_rf.joblib"

    def test_01_artifacts_exist(self):
        self.assertTrue(self.metrics_path.exists(), "multioutput_metrics.json must exist")
        self.assertTrue(self.model_path.exists(), "multioutput_rf.joblib must exist")

    def test_02_targets_and_sample_support(self):
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        targets = metrics["targets"]
        self.assertEqual(len(targets), 4)
        self.assertIn("JV_default_PCE", targets)
        self.assertIn("JV_default_Voc", targets)
        self.assertIn("JV_default_Jsc", targets)
        self.assertIn("JV_default_FF", targets)
        self.assertGreater(metrics["n_samples"], 35000, "Should have >35,000 samples with all 4 JV targets")

    def test_03_architecture_comparison(self):
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        evals = metrics["evaluations"]
        self.assertIn("Multi-Output Random Forest", evals)
        self.assertIn("Independent Random Forests", evals)
        self.assertIn("Multi-Output XGBoost", evals)

        mo_rf = evals["Multi-Output Random Forest"]
        self.assertGreater(mo_rf["JV_default_PCE"]["R2"], 0.60)
        self.assertGreater(mo_rf["JV_default_Voc"]["R2"], 0.65)
        self.assertGreater(mo_rf["JV_default_Jsc"]["R2"], 0.60)
        self.assertGreater(mo_rf["JV_default_FF"]["R2"], 0.45)
        # Verify high physical consistency
        self.assertGreater(mo_rf["physics_consistency"]["pct_within_0_5_pce"], 75.0)

    def test_04_multioutput_pipeline_predict(self):
        bundle = joblib.load(self.model_path)
        pipe = bundle["pipeline"]
        cols = bundle["input_columns"]

        sample = {c: None for c in cols}
        sample["Perovskite_composition_short_form"] = "FAPbI3"
        sample["Cell_architecture"] = "nip"
        sample["Perovskite_deposition_thermal_annealing_temperature"] = 100.0
        sample["Perovskite_deposition_thermal_annealing_time"] = 30.0

        df_in = pd.DataFrame([sample], columns=cols)
        preds = pipe.predict(df_in)[0]

        self.assertEqual(len(preds), 4)
        pred_pce, pred_voc, pred_jsc, pred_ff = preds
        self.assertGreater(pred_pce, 0.0)
        self.assertGreater(pred_voc, 0.0)
        self.assertGreater(pred_jsc, 0.0)
        self.assertGreater(pred_ff, 0.0)


if __name__ == "__main__":
    unittest.main()
