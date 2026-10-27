import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.preprocessing import SolarFeatureTransformer

ARTIFACTS = ROOT / "artifacts"
FRONTEND = PROJECT_ROOT / "frontend"
RESEARCH_DIR = PROJECT_ROOT / "research"

app = FastAPI(
    title="SolarScope — Perovskite Solar Cell Intelligence",
    version="2.0.0",
    description="Research-grade ML API for Perovskite Solar Cell Power Conversion Efficiency (PCE), Multi-Output Prediction, Anomaly Detection, Explainability, and Uncertainty Quantification.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    cell_architecture: str = Field(
        default="nip",
        description="Device layer architecture (e.g. 'nip' or 'pin').",
    )
    perovskite_composition_short_form: str = Field(
        default="FAPbI3",
        max_length=120,
        description="Perovskite chemical formulation or short form (e.g. FAPbI3, CsFAMAPbBrI, MAPbI).",
    )
    etl_stack_sequence: str = Field(
        default="TiO2",
        description="Electron transport layer (ETL) material stack (e.g. TiO2, SnO2).",
    )
    htl_stack_sequence: str = Field(
        default="Spiro-MeOTAD",
        description="Hole transport layer (HTL) material stack (e.g. Spiro-MeOTAD, PTAA).",
    )
    backcontact_stack_sequence: str = Field(
        default="Au",
        description="Back contact electrode material (e.g. Au, Ag, Al, Carbon).",
    )
    annealing_temperature: float = Field(
        default=100.0,
        ge=0.0,
        le=1200.0,
        description="Thermal annealing temperature in °C (valid range: 0 to 1200 °C).",
    )
    annealing_time: float = Field(
        default=30.0,
        ge=0.0,
        le=20000.0,
        description="Thermal annealing duration in minutes (valid range: 0 to 20,000 min).",
    )
    perovskite_thickness: Optional[float] = Field(
        default=None,
        description="Perovskite absorber layer thickness in nanometers (optional).",
    )
    encapsulation: bool = Field(
        default=False,
        description="Device encapsulation flag (True if device is hermetically sealed).",
    )

    @field_validator("cell_architecture")
    @classmethod
    def validate_architecture(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Cell architecture cannot be empty.")
        return s

    @field_validator("perovskite_composition_short_form")
    @classmethod
    def validate_composition(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Perovskite composition short form cannot be empty.")
        return s

    @field_validator("perovskite_thickness")
    @classmethod
    def validate_thickness(cls, v: Optional[float]) -> Optional[float]:
        if v is not None:
            if not math.isfinite(v):
                raise ValueError("Perovskite thickness must be a finite number.")
            if v <= 0.0 or v > 50000.0:
                raise ValueError("Perovskite thickness must be greater than 0 and at most 50,000 nm.")
        return v


# --- ARTIFACT RESOLUTION, CACHING & LOADERS ---
_LOADED_MODELS: Dict[str, Any] = {}
_TRAIN_LOCK = threading.Lock()


def get_candidate_artifact_dirs() -> List[Path]:
    """Returns an ordered list of candidate directories where model artifacts may reside."""
    candidates = []
    for var in ["SOLARSCOPE_ARTIFACTS_DIR", "ARTIFACTS_DIR"]:
        val = os.environ.get(var)
        if val:
            candidates.append(Path(val).resolve())

    candidates.extend([
        ARTIFACTS,
        ROOT / "artifacts",
        PROJECT_ROOT / "backend" / "artifacts",
        PROJECT_ROOT / "artifacts",
        Path.cwd() / "backend" / "artifacts",
        Path.cwd() / "artifacts",
        Path("D:/SolarScope_Submission/backend/artifacts"),
        Path("D:/SolarScope_Submission/artifacts"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/backend/artifacts"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/SolarScope_Submission/backend/artifacts"),
    ])

    seen = set()
    unique = []
    for c in candidates:
        s = str(c.resolve()) if c.exists() else str(c)
        if s not in seen:
            seen.add(s)
            unique.append(c)
    return unique


def resolve_artifact_file(filename: str) -> Optional[Path]:
    """Finds an existing artifact file across candidate artifact directories."""
    for d in get_candidate_artifact_dirs():
        p = d / filename
        if p.is_file():
            return p.resolve()
    return None


def find_dataset_file() -> Optional[Path]:
    """Finds the dataset file across env vars and project candidate locations."""
    for var in ["SOLARSCOPE_DATASET_PATH", "DATASET_PATH"]:
        val = os.environ.get(var)
        if val and Path(val).is_file():
            return Path(val).resolve()

    candidates = [
        ROOT / "Solar Cell data set.csv",
        PROJECT_ROOT / "backend" / "Solar Cell data set.csv",
        PROJECT_ROOT / "Solar Cell data set.csv",
        Path.cwd() / "backend" / "Solar Cell data set.csv",
        Path.cwd() / "Solar Cell data set.csv",
        Path("D:/SolarScope_Submission/backend/Solar Cell data set.csv"),
        Path("D:/SolarScope_Submission/Solar Cell data set.csv"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/backend/Solar Cell data set.csv"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/SolarScope_Submission/backend/Solar Cell data set.csv"),
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def ensure_xgboost_artifact() -> Optional[Path]:
    """If xgboost.joblib is missing, attempt to train it on-the-fly from the dataset."""
    existing = resolve_artifact_file("xgboost.joblib")
    if existing and existing.is_file():
        return existing

    csv_file = find_dataset_file()
    if not csv_file:
        return None

    with _TRAIN_LOCK:
        existing = resolve_artifact_file("xgboost.joblib")
        if existing and existing.is_file():
            return existing

        target_dir = ROOT / "artifacts"
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            from backend.train_model import train_xgboost_pipeline
            print(f"[SolarScope] 'xgboost.joblib' missing. Auto-training on {csv_file}...", flush=True)
            out_path = train_xgboost_pipeline(csv_path=csv_file, output_dir=target_dir)
            if out_path and out_path.is_file():
                return out_path
        except Exception as exc:
            print(f"[SolarScope] Fallback auto-training encountered error: {exc}", flush=True)
            return None
    return resolve_artifact_file("xgboost.joblib")


def resolve_research_file(rel_path: str) -> Optional[Path]:
    """Resolves research artifact file across candidate research directories."""
    candidates = [
        RESEARCH_DIR / rel_path,
        PROJECT_ROOT / "research" / rel_path,
        Path.cwd() / "research" / rel_path,
        Path("D:/SolarScope_Submission/research") / rel_path,
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/research") / rel_path,
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/SolarScope_Submission/research") / rel_path,
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def load_artifact(name: str):
    if name in _LOADED_MODELS:
        return _LOADED_MODELS[name]

    path = resolve_artifact_file(f"{name}.joblib")
    if path is None and name == "xgboost":
        path = ensure_xgboost_artifact()

    if path is None or not path.exists():
        dirs_searched = [str(d) for d in get_candidate_artifact_dirs() if d.exists()]
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Trained model artifact '{name}' not found. "
                f"Searched candidate locations: {dirs_searched}. "
                "Please run 'python backend/train_model.py' to generate artifacts."
            ),
        )
    try:
        loaded = joblib.load(path)
        _LOADED_MODELS[name] = loaded
        return loaded
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not load model artifact '{name}' from {path}: {exc}",
        )


def get_multioutput_artifact():
    if "multioutput_rf" in _LOADED_MODELS:
        return _LOADED_MODELS["multioutput_rf"]
    path = resolve_research_file("workstream_d_multioutput/artifacts/multioutput_rf.joblib")
    if not path or not path.exists():
        return None
    try:
        _LOADED_MODELS["multioutput_rf"] = joblib.load(path)
        return _LOADED_MODELS["multioutput_rf"]
    except Exception:
        return None


def get_explainability_artifact():
    if "explainability_bundle" in _LOADED_MODELS:
        return _LOADED_MODELS["explainability_bundle"]
    path = resolve_research_file("workstream_e_explainability/artifacts/explainability_uncertainty_bundle.joblib")
    if not path or not path.exists():
        return None
    try:
        _LOADED_MODELS["explainability_bundle"] = joblib.load(path)
        return _LOADED_MODELS["explainability_bundle"]
    except Exception:
        return None


def get_clustering_artifact():
    if "clustering_models" in _LOADED_MODELS:
        return _LOADED_MODELS["clustering_models"]
    path = resolve_research_file("workstream_c_unsupervised/artifacts/unsupervised_models.joblib")
    if not path or not path.exists():
        return None
    try:
        _LOADED_MODELS["clustering_models"] = joblib.load(path)
        return _LOADED_MODELS["clustering_models"]
    except Exception:
        return None


# --- CORE BASELINE ENDPOINTS ---

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "research_suite_enabled": True
    }


@app.get("/api/metrics")
def metrics():
    path = resolve_artifact_file("metrics.json")
    if not path or not path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation metrics not found. Train models first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/feature-importance")
def feature_importance():
    path = resolve_artifact_file("feature_importance.json")
    if not path or not path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Feature importance data not found. Run backend/train_model.py first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _build_model_row(request: PredictionRequest, cols: List[str]) -> pd.DataFrame:
    row = {col: None for col in cols}
    mapping = {
        "Cell_architecture": request.cell_architecture,
        "Perovskite_composition_short_form": request.perovskite_composition_short_form,
        "ETL_stack_sequence": request.etl_stack_sequence,
        "HTL_stack_sequence": request.htl_stack_sequence,
        "Backcontact_stack_sequence": request.backcontact_stack_sequence,
        "Perovskite_deposition_thermal_annealing_temperature": request.annealing_temperature,
        "Perovskite_deposition_thermal_annealing_time": request.annealing_time,
        "Perovskite_thickness": request.perovskite_thickness,
        "Encapsulation": request.encapsulation,
    }
    for col, value in mapping.items():
        if col in row:
            row[col] = value
    return pd.DataFrame([row], columns=cols)


@app.post("/api/predict")
def predict(request: PredictionRequest):
    artifact = load_artifact("xgboost")
    pipeline = artifact["pipeline"]
    cols = artifact["input_columns"]

    df_row = _build_model_row(request, cols)

    try:
        predicted = float(pipeline.predict(df_row)[0])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prediction failed during feature processing: {exc}",
        )

    if not math.isfinite(predicted):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model returned a non-finite prediction value.",
        )

    clamped_pce = max(0.0, min(100.0, predicted))
    warning_text = "Prototype estimate based on dataset patterns; not a lab-validated measurement."
    if clamped_pce > 33.7:
        warning_text += " Note: Estimate exceeds the single-junction Shockley-Queisser thermodynamic limit (~33.7%)."

    # Base response strictly preserving existing contract
    response_payload = {
        "predicted_pce_percent": round(clamped_pce, 3),
        "model": artifact.get("model_name", "XGBoost"),
        "warning": warning_text,
    }

    # Optional Research Suite Enrichments
    # 1. Multi-Output Electrical Breakdown
    mo_bundle = get_multioutput_artifact()
    if mo_bundle is not None:
        try:
            mo_pipe = mo_bundle["pipeline"]
            mo_cols = mo_bundle["input_columns"]
            df_mo = _build_model_row(request, mo_cols)
            mo_preds = mo_pipe.predict(df_mo)[0]
            # targets: ['JV_default_PCE', 'JV_default_Voc', 'JV_default_Jsc', 'JV_default_FF']
            pred_pce_mo = float(mo_preds[0])
            pred_voc = max(0.0, float(mo_preds[1]))
            pred_jsc = max(0.0, float(mo_preds[2]))
            pred_ff = max(0.0, min(1.0, float(mo_preds[3])))
            calc_pce = pred_voc * pred_jsc * pred_ff

            response_payload["electrical_parameters"] = {
                "predicted_voc_volts": round(pred_voc, 3),
                "predicted_jsc_ma_cm2": round(pred_jsc, 2),
                "predicted_ff": round(pred_ff, 3),
                "calculated_pce_from_jv": round(calc_pce, 2),
                "model": "Multi-Output Random Forest"
            }
        except Exception:
            pass

    # 2. Conformal Uncertainty & OOD Analysis
    xai_bundle = get_explainability_artifact()
    if xai_bundle is not None:
        try:
            xai_pipe = xai_bundle["pipeline"]
            conformal = xai_bundle["conformal_predictor"]
            ood = xai_bundle["ood_detector"]
            explainer = xai_bundle["tree_explainer"]
            xai_cols = xai_bundle["input_columns"]

            df_xai = _build_model_row(request, xai_cols)
            _, lower_90, upper_90 = conformal.predict_interval(df_xai, conf=0.90)
            
            # OOD and Local Attribution
            proc_x = xai_pipe.named_steps["preprocessor"].transform(df_xai)
            if hasattr(proc_x, "toarray"):
                proc_x = proc_x.toarray()

            raw_dict = {
                "Perovskite_deposition_thermal_annealing_temperature": request.annealing_temperature,
                "Perovskite_deposition_thermal_annealing_time": request.annealing_time,
                "Perovskite_thickness": request.perovskite_thickness
            }
            ood_eval = ood.evaluate_sample(raw_dict, proc_x[0])
            local_exp = explainer.explain_instance(proc_x[0], top_n=5)

            margin = round((upper_90[0] - lower_90[0]) / 2.0, 3)
            response_payload["uncertainty_interval_90"] = {
                "confidence": "90%",
                "lower_bound_pce": round(float(lower_90[0]), 3),
                "upper_bound_pce": round(float(upper_90[0]), 3),
                "margin": margin,
                "guarantee": "Distribution-free inductive split conformal prediction"
            }
            response_payload["ood_analysis"] = ood_eval
            response_payload["local_explanation"] = local_exp
        except Exception:
            pass

    # 3. Chemical Archetype Classification
    clust_bundle = get_clustering_artifact()
    if clust_bundle is not None:
        try:
            from research.workstream_c_unsupervised.composition_clustering import engineer_composition_features
            df_comp = pd.DataFrame([{
                "Cell_architecture": request.cell_architecture,
                "Perovskite_composition_short_form": request.perovskite_composition_short_form,
                "Perovskite_composition_a_ions": request.perovskite_composition_short_form,
                "Perovskite_composition_b_ions": request.perovskite_composition_short_form,
                "Perovskite_composition_c_ions": request.perovskite_composition_short_form,
                "Perovskite_additives_compounds": "none",
                "Perovskite_deposition_thermal_annealing_temperature": request.annealing_temperature,
                "Perovskite_deposition_thermal_annealing_time": request.annealing_time,
                "Perovskite_thickness": request.perovskite_thickness
            }])
            comp_feats = engineer_composition_features(df_comp)
            scaled = clust_bundle["scaler"].transform(comp_feats)
            cluster_id = int(clust_bundle["kmeans"].predict(scaled)[0])
            archetype_name = clust_bundle["archetype_names"].get(cluster_id, f"Archetype {cluster_id}")
            response_payload["material_archetype"] = {
                "cluster_id": cluster_id,
                "name": archetype_name
            }
        except Exception:
            pass

    return response_payload


# --- RESEARCH SUITE ENDPOINTS ---

@app.get("/api/research/overview")
def research_overview():
    """Returns aggregated results across all 6 research challenges."""
    overview = {}

    # Challenge 1: Performance
    p1 = resolve_research_file("workstream_a_performance/artifacts/model_comparison_metrics.json")
    if p1 and p1.exists():
        overview["challenge_1_performance"] = json.loads(p1.read_text(encoding="utf-8"))

    # Challenge 2: Anomaly
    p2 = resolve_research_file("workstream_b_anomaly/artifacts/anomaly_metrics.json")
    if p2 and p2.exists():
        overview["challenge_2_anomaly"] = json.loads(p2.read_text(encoding="utf-8"))

    # Challenge 3: Unsupervised
    p3 = resolve_research_file("workstream_c_unsupervised/artifacts/clustering_summary.json")
    if p3 and p3.exists():
        overview["challenge_3_unsupervised"] = json.loads(p3.read_text(encoding="utf-8"))

    # Challenge 4: Multi-Output
    p4 = resolve_research_file("workstream_d_multioutput/artifacts/multioutput_metrics.json")
    if p4 and p4.exists():
        overview["challenge_4_multioutput"] = json.loads(p4.read_text(encoding="utf-8"))

    # Challenge 5 & 6: Explainability & Uncertainty
    p5 = resolve_research_file("workstream_e_explainability/artifacts/explainability_metrics.json")
    if p5 and p5.exists():
        overview["challenge_5_6_explainability_uncertainty"] = json.loads(p5.read_text(encoding="utf-8"))

    return overview


@app.get("/api/research/clusters")
def research_clusters():
    """Returns material archetypes and PCE statistics."""
    p = resolve_research_file("workstream_c_unsupervised/artifacts/clustering_summary.json")
    if not p or not p.exists():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Clustering summary not generated.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/research/champions")
def research_champions():
    """Returns top verified champion devices from the dataset."""
    p = resolve_research_file("workstream_b_anomaly/artifacts/champion_cells.csv")
    if not p or not p.exists():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Champion cells artifact not generated.")
    df_champ = pd.read_csv(p, nrows=25)
    return df_champ.to_dict(orient="records")


@app.post("/api/research/explain")
def research_explain(request: PredictionRequest):
    """Computes exact local tree path feature attribution for the input device."""
    xai_bundle = get_explainability_artifact()
    if xai_bundle is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Explainability model bundle not found.")
    
    xai_pipe = xai_bundle["pipeline"]
    explainer = xai_bundle["tree_explainer"]
    cols = xai_bundle["input_columns"]

    df_row = _build_model_row(request, cols)
    proc_x = xai_pipe.named_steps["preprocessor"].transform(df_row)
    if hasattr(proc_x, "toarray"):
        proc_x = proc_x.toarray()

    explanation = explainer.explain_instance(proc_x[0], top_n=10)
    return {
        "device_configuration": request.model_dump(),
        "attribution_decomposition": explanation
    }


@app.post("/api/research/anomaly-check")
def research_anomaly_check(request: PredictionRequest):
    """Audits input cell against physical conservation laws and training distribution."""
    reasons = []
    is_physical_error = False

    # Check physical constraints
    if request.annealing_temperature > 600.0 or request.annealing_temperature < 0.0:
        reasons.append(f"Thermal annealing temperature ({request.annealing_temperature}°C) violates physical bounds [0, 600°C].")
        is_physical_error = True

    if request.perovskite_thickness is not None and (request.perovskite_thickness < 10.0 or request.perovskite_thickness > 5000.0):
        reasons.append(f"Perovskite thickness ({request.perovskite_thickness} nm) outside plausible thin-film physical limits [10, 5000 nm].")
        is_physical_error = True

    xai_bundle = get_explainability_artifact()
    ood_data = None
    if xai_bundle is not None:
        try:
            xai_pipe = xai_bundle["pipeline"]
            ood = xai_bundle["ood_detector"]
            cols = xai_bundle["input_columns"]
            df_row = _build_model_row(request, cols)
            proc_x = xai_pipe.named_steps["preprocessor"].transform(df_row)
            if hasattr(proc_x, "toarray"):
                proc_x = proc_x.toarray()
            raw_dict = {
                "Perovskite_deposition_thermal_annealing_temperature": request.annealing_temperature,
                "Perovskite_deposition_thermal_annealing_time": request.annealing_time,
                "Perovskite_thickness": request.perovskite_thickness
            }
            ood_data = ood.evaluate_sample(raw_dict, proc_x[0])
        except Exception:
            pass

    return {
        "is_physical_error": is_physical_error,
        "physical_violations": reasons,
        "distribution_check": ood_data or {"is_ood": False, "ood_risk_score": 0.0}
    }


def resolve_frontend_dir() -> Optional[Path]:
    candidates = [
        FRONTEND,
        PROJECT_ROOT / "frontend",
        Path.cwd() / "frontend",
        Path("D:/SolarScope_Submission/frontend"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/frontend"),
        Path("C:/Users/Rehan/Downloads/solar_cell_ml_website_starter/SolarScope_Submission/frontend"),
    ]
    for d in candidates:
        if d.is_dir() and (d / "index.html").exists():
            return d.resolve()
    return None


frontend_dir = resolve_frontend_dir()
if frontend_dir:
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
