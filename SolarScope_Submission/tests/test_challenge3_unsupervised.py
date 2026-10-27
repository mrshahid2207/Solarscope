import unittest
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

class TestSolarScopeChallenge3Unsupervised(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts_dir = ROOT / "research" / "workstream_c_unsupervised" / "artifacts"
        cls.summary_path = cls.artifacts_dir / "clustering_summary.json"
        cls.models_path = cls.artifacts_dir / "unsupervised_models.joblib"

    def test_01_artifacts_exist(self):
        self.assertTrue(self.summary_path.exists(), "clustering_summary.json must exist")
        self.assertTrue(self.models_path.exists(), "unsupervised_models.joblib must exist")

    def test_02_pca_variance_and_clusters(self):
        summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        self.assertGreater(summary["pca_explained_variance_10_components"], 0.70)
        clusters = summary["clusters"]
        self.assertEqual(len(clusters), 5, "Must identify exactly 5 chemical archetypes")

        # Verify cluster statistics
        for c_key, c_info in clusters.items():
            self.assertIn("archetype_name", c_info)
            self.assertIn("sample_count", c_info)
            self.assertGreater(c_info["sample_count"], 100)
            self.assertIn("pce_statistics", c_info)
            pce_stats = c_info["pce_statistics"]
            self.assertGreater(pce_stats["mean"], 0.0)

    def test_03_chemical_feature_engineering(self):
        from research.workstream_c_unsupervised.composition_clustering import engineer_composition_features
        df_sample = pd.DataFrame([{
            "Perovskite_composition_a_ions": "Cs; FA; MA",
            "Perovskite_composition_b_ions": "Pb",
            "Perovskite_composition_c_ions": "I; Br",
            "Perovskite_composition_short_form": "CsFAMAPbIBr",
            "Perovskite_additives_compounds": "none",
            "Perovskite_deposition_thermal_annealing_temperature": 100.0,
            "Perovskite_deposition_thermal_annealing_time": 30.0,
            "Perovskite_thickness": 450.0,
            "Cell_architecture": "nip"
        }])
        feats = engineer_composition_features(df_sample)
        self.assertEqual(feats["has_cs"].iloc[0], 1)
        self.assertEqual(feats["has_fa"].iloc[0], 1)
        self.assertEqual(feats["has_ma"].iloc[0], 1)
        self.assertEqual(feats["has_pb"].iloc[0], 1)
        self.assertEqual(feats["is_lead_free"].iloc[0], 0)
        self.assertEqual(feats["is_mixed_halide"].iloc[0], 1)

    def test_04_clustering_pipeline_inference(self):
        bundle = joblib.load(self.models_path)
        self.assertIn("scaler", bundle)
        self.assertIn("pca", bundle)
        self.assertIn("kmeans", bundle)
        self.assertIn("archetype_names", bundle)


if __name__ == "__main__":
    unittest.main()
