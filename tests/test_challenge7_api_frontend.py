import unittest
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent

from backend.main import app

class TestSolarScopeChallenge7API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_health_and_docs(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        r_docs = self.client.get("/docs")
        self.assertEqual(r_docs.status_code, 200)

    def test_02_predict_enrichment_contract(self):
        payload = {
            "cell_architecture": "nip",
            "perovskite_composition_short_form": "CsFAMAPbIBr",
            "etl_stack_sequence": "SnO2",
            "htl_stack_sequence": "Spiro-MeOTAD",
            "backcontact_stack_sequence": "Au",
            "annealing_temperature": 105.0,
            "annealing_time": 45.0,
            "perovskite_thickness": 450.0,
            "encapsulation": True
        }
        r = self.client.post("/api/predict", json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()

        # Contract fields
        self.assertIn("predicted_pce_percent", data)
        self.assertIn("model", data)
        self.assertIn("warning", data)
        self.assertGreater(data["predicted_pce_percent"], 0.0)

        # Enriched research fields
        self.assertIn("electrical_parameters", data)
        jv = data["electrical_parameters"]
        self.assertIn("predicted_voc_volts", jv)
        self.assertIn("predicted_jsc_ma_cm2", jv)
        self.assertIn("predicted_ff", jv)

        self.assertIn("uncertainty_interval_90", data)
        unc = data["uncertainty_interval_90"]
        self.assertIn("lower_bound_pce", unc)
        self.assertIn("upper_bound_pce", unc)
        self.assertLessEqual(unc["lower_bound_pce"], unc["upper_bound_pce"])

        self.assertIn("ood_analysis", data)
        self.assertIn("material_archetype", data)

    def test_03_research_endpoints(self):
        # Overview
        r_over = self.client.get("/api/research/overview")
        self.assertEqual(r_over.status_code, 200)
        over_data = r_over.json()
        self.assertIn("challenge_1_performance", over_data)
        self.assertIn("challenge_2_anomaly", over_data)
        self.assertIn("challenge_3_unsupervised", over_data)
        self.assertIn("challenge_4_multioutput", over_data)

        # Clusters
        r_clust = self.client.get("/api/research/clusters")
        self.assertEqual(r_clust.status_code, 200)
        self.assertIn("clusters", r_clust.json())

        # Champions
        r_champ = self.client.get("/api/research/champions")
        self.assertEqual(r_champ.status_code, 200)
        self.assertIsInstance(r_champ.json(), list)

        # Explain
        r_exp = self.client.post("/api/research/explain", json={
            "perovskite_composition_short_form": "MAPbI",
            "annealing_temperature": 100.0,
            "annealing_time": 30.0
        })
        self.assertEqual(r_exp.status_code, 200)
        self.assertIn("attribution_decomposition", r_exp.json())

        # Anomaly check
        r_anom = self.client.post("/api/research/anomaly-check", json={
            "annealing_temperature": 850.0,  # extreme temp
            "annealing_time": 30.0
        })
        self.assertEqual(r_anom.status_code, 200)
        self.assertTrue(r_anom.json()["is_physical_error"])


if __name__ == "__main__":
    unittest.main()
