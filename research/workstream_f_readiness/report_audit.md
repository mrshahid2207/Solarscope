# Workstream F — Product Readiness Audit & Integration Architecture

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FULLY FEASIBLE**
- **Objective**: Audit existing FastAPI backend and HTML/JS frontend, design non-breaking modular improvements, define regression test suites, and outline deployment prerequisites.
- **Constraints**: No production backend/frontend files may be broken or prematurely edited during the parallel research phases. All enhancements must preserve $100\%$ backward compatibility with existing API contracts.

---

## 2. Current Architecture & Contract Audit

### A. FastAPI Backend (`backend/main.py`)
- Endpoints:
  1. `GET /api/health` -> returns `{"status": "ok"}`
  2. `GET /api/metrics` -> returns metrics JSON payload (with `metrics: {"Random Forest": {...}, "XGBoost": {...}}`)
  3. `POST /api/predict` -> takes `PredictionRequest`, returns `{"predicted_pce_percent": float, "model": str, "warning": str}`
- Vulnerabilities & Limitations Identified:
  - `allow_origins=["*"]` is broad (appropriate for local prototype, needs environment config for production).
  - No automated test suite existed (`tests/` was absent; `starlette.testclient` lacked `httpx`).
  - Prediction endpoint only runs XGBoost, without uncertainty intervals, OOD warning, or multi-target outputs.
  - Hardcoded model loading from disk on each request in `predict()` without startup cache.

### B. Frontend (`frontend/index.html`, `script.js`)
- Dynamic JavaScript client:
  - Fetches `/api/health` and `/api/metrics` on page load.
  - Posts form inputs to `/api/predict`.
  - Expects exact response structure: `predicted_pce_percent`, `model`, `warning`.
  - UI sections: 01 Estimator, 02 Evaluation, 03 Research Workflow.

---

## 3. Integration Blueprint (Phase 3 Controlled Integration)
To maintain complete backward compatibility while exposing the research workstreams:
1. **Preserve Existing Contract**:
   - `GET /api/health` unchanged.
   - `GET /api/metrics` maintains existing keys (`Random Forest`, `XGBoost`), while cleanly appending new benchmark models (Ridge, HistGradientBoosting, Multi-Output).
   - `POST /api/predict` returns existing fields (`predicted_pce_percent`, `model`, `warning`), while optionally returning enhanced metadata (`uncertainty_interval_90`, `ood_risk_score`, `is_ood`, `predicted_voc`, `predicted_jsc`, `predicted_ff`, `cluster_id`).
2. **Dedicated Research Endpoints**:
   - `GET /api/research/overview` -> summary of all 6 research workstream findings and metrics.
   - `POST /api/research/explain` -> local feature contribution attributions for user input.
   - `GET /api/research/clusters` -> chemical cluster profiles and PCE distributions.
   - `POST /api/research/anomaly-check` -> anomaly and data-quality inspection for an arbitrary cell formulation.
3. **Frontend Integration**:
   - Add tabbed or collapsible research cards for Prediction Interval (Uncertainty), Material Cluster, and Multi-Output Electrical Breakdown.
   - Existing prediction and metrics display remain untouched.

---

## 4. Acceptance Criteria
1. Full test suite passing with `pytest` covering:
   - Baseline endpoints (`/api/health`, `/api/metrics`, `/api/predict`).
   - Backward compatibility of prediction responses.
   - Research endpoints and edge-case inputs (missing values, extreme numbers).
2. Zero breaking changes to existing UI or API schemas.
3. Documentation and deployment checklist recorded in `research/workstream_f_readiness/deployment_guide.md`.
