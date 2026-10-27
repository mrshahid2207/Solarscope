import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from fastapi import HTTPException

import backend.main as app_module
from backend.main import (
    app,
    load_artifact,
    resolve_artifact_file,
    find_dataset_file,
    get_candidate_artifact_dirs,
    PredictionRequest,
)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_artifact_path_resolution():
    """Verify that candidate artifact directories are found and env var override works."""
    dirs = get_candidate_artifact_dirs()
    assert len(dirs) > 0

    # Test environment variable override
    old_env = os.environ.get("SOLARSCOPE_ARTIFACTS_DIR")
    try:
        custom_dir = Path("D:/SolarScope_Submission/backend/artifacts").resolve()
        os.environ["SOLARSCOPE_ARTIFACTS_DIR"] = str(custom_dir)
        new_dirs = get_candidate_artifact_dirs()
        assert custom_dir in new_dirs
    finally:
        if old_env is not None:
            os.environ["SOLARSCOPE_ARTIFACTS_DIR"] = old_env
        else:
            os.environ.pop("SOLARSCOPE_ARTIFACTS_DIR", None)


def test_dataset_resolution():
    """Verify that dataset file is located across candidates."""
    dataset_path = find_dataset_file()
    assert dataset_path is not None
    assert dataset_path.is_file()
    assert "Solar Cell data set.csv" in dataset_path.name or dataset_path.name.endswith(".csv")


def test_xgboost_artifact_loads_correctly():
    """Verify that xgboost model artifact exists, loads, and contains required keys."""
    artifact_path = resolve_artifact_file("xgboost.joblib")
    assert artifact_path is not None, "xgboost.joblib must be found by resolve_artifact_file"
    assert artifact_path.is_file()

    model_data = load_artifact("xgboost")
    assert isinstance(model_data, dict)
    assert "pipeline" in model_data
    assert "input_columns" in model_data
    assert "model_name" in model_data
    assert len(model_data["input_columns"]) > 0
    assert hasattr(model_data["pipeline"], "predict")


def test_missing_artifact_raises_informative_503():
    """Verify that a non-existent artifact raises 503 with searched directory details."""
    with pytest.raises(HTTPException) as exc_info:
        load_artifact("completely_nonexistent_model_12345")
    assert exc_info.value.status_code == 503
    assert "Trained model artifact 'completely_nonexistent_model_12345' not found" in exc_info.value.detail
    assert "Searched candidate locations" in exc_info.value.detail


def test_real_api_predict_success(client):
    """Verify that POST /api/predict produces a valid 200 response with real model prediction."""
    payload = {
        "cell_architecture": "nip",
        "perovskite_composition_short_form": "Cs0.05FA0.85MA0.10PbI2.55Br0.45",
        "etl_stack_sequence": "TiO2",
        "htl_stack_sequence": "Spiro-MeOTAD",
        "backcontact_stack_sequence": "Au",
        "annealing_temperature": 100.0,
        "annealing_time": 30.0,
        "perovskite_thickness": 450.0,
        "encapsulation": True,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200, f"Predict failed: {response.text}"
    data = response.json()

    assert "predicted_pce_percent" in data
    assert isinstance(data["predicted_pce_percent"], (int, float))
    assert 0.0 < data["predicted_pce_percent"] < 35.0
    assert data["model"] == "XGBoost"
    assert "warning" in data


def test_metrics_and_feature_importance_endpoints(client):
    """Verify that metrics and feature-importance endpoints resolve and return 200."""
    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics_data = metrics_resp.json()
    assert "selected_model" in metrics_data
    assert "metrics" in metrics_data

    fi_resp = client.get("/api/feature-importance")
    assert fi_resp.status_code == 200
    fi_data = fi_resp.json()
    assert "grouped_domain_importance" in fi_data
    assert "native_importances_top" in fi_data
