import unittest
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

class TestSolarScopeChallenge2Anomaly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts_dir = ROOT / "research" / "workstream_b_anomaly" / "artifacts"
        cls.metrics_path = cls.artifacts_dir / "anomaly_metrics.json"
        cls.champions_path = cls.artifacts_dir / "champion_cells.csv"
        cls.errors_path = cls.artifacts_dir / "data_errors.csv"
        cls.detector_path = cls.artifacts_dir / "anomaly_detector.joblib"

    def test_01_artifacts_exist(self):
        self.assertTrue(self.metrics_path.exists(), "anomaly_metrics.json must exist")
        self.assertTrue(self.champions_path.exists(), "champion_cells.csv must exist")
        self.assertTrue(self.errors_path.exists(), "data_errors.csv must exist")
        self.assertTrue(self.detector_path.exists(), "anomaly_detector.joblib must exist")

    def test_02_physics_ground_truth_and_taxonomy(self):
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(metrics["total_records_audited"], 42443)
        self.assertGreater(metrics["champion_count"], 500, "Should identify verified champion devices")
        self.assertGreater(metrics["error_count"], 1000, "Should catch physical data corruptions")
        self.assertIn("NOMINAL", metrics["taxonomy_breakdown"])
        self.assertIn("RARE_NOVEL_FORMULATION", metrics["taxonomy_breakdown"])

    def test_03_detectors_evaluated(self):
        metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        dets = metrics["detector_comparisons"]
        self.assertIn("Isolation Forest", dets)
        self.assertIn("Local Outlier Factor", dets)
        self.assertIn("One-Class SVM", dets)
        self.assertIn("Autoencoder Reconstruction", dets)

        for name, d in dets.items():
            self.assertGreater(d["total_anomalies_flagged"], 0)
            self.assertGreater(d["data_errors_caught"], 0)

    def test_04_champions_data_integrity(self):
        df_champ = pd.read_csv(self.champions_path)
        self.assertGreater(len(df_champ), 0)
        # All champions must have PCE >= 20.0% and physically consistent JV
        self.assertTrue((df_champ["JV_default_PCE"] >= 20.0).all())
        self.assertTrue((df_champ["physics_mismatch"] <= 0.5).all())

    def test_05_detector_joblib_inference(self):
        artifact = joblib.load(self.detector_path)
        self.assertIn("isolation_forest", artifact)
        self.assertIn("pca", artifact)
        self.assertIn("autoencoder", artifact)
        self.assertIn("recon_threshold", artifact)


if __name__ == "__main__":
    unittest.main()
