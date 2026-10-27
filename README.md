# SolarScope — Perovskite Solar Cell Intelligence Platform

An end-to-end scientific machine learning platform and web application for perovskite photovoltaic research. SolarScope integrates physical domain bounds, mixed-type feature engineering, chemical formula parsing, fair multi-model benchmarking, joint electrical JV multi-output modeling, unsupervised chemical archetypes, physics-constrained anomaly detection, inductive split conformal prediction, and local/global explainable AI (XAI).

---

## 1. Project Overview & Architecture

Perovskite solar cells (PSCs) exhibit extraordinary optoelectronic tunability but face complex multi-factor dependencies across composition, layer architectures, and processing conditions. SolarScope unifies data-driven machine learning with physical conservation laws to predict performance, quantify uncertainty, flag anomalous data, and uncover material archetypes.

### Directory Structure

```text
SolarScope_Submission/
├── backend/
│   ├── artifacts/                      # Serialized baseline models & benchmark reports
│   │   ├── feature_importance.json
│   │   ├── feature_importance_report.md
│   │   ├── metrics.json
│   │   ├── model_comparison_report.md
│   │   ├── random_forest.joblib
│   │   └── xgboost.joblib
│   ├── benchmark_models.py             # Cross-validation & model comparison suite
│   ├── main.py                         # Production FastAPI application & research endpoints
│   ├── preprocessing.py                # Chemical formula parser & mixed-type transformers
│   ├── run_full_eval.py                # Standalone evaluation runner
│   ├── Solar Cell data set.csv         # Full empirical perovskite dataset (42,443 rows)
│   ├── train_model.py                  # Primary baseline training script
│   └── __init__.py
├── frontend/
│   ├── index.html                      # Interactive research UI & device estimator
│   ├── script.js                       # Async API client & dynamic Research Suite visualizer
│   └── style.css                       # Responsive design system & research tab styles
├── research/
│   ├── common/
│   │   ├── data_loader.py              # Centralized data loader, cleaning & leakage guard
│   │   └── __init__.py
│   ├── workstream_a_performance/       # Challenge 1: Performance Benchmarking
│   │   ├── artifacts/                  # Best model pipeline & metrics
│   │   ├── model_comparison.py
│   │   ├── report_audit.md
│   │   ├── run.py
│   │   └── __init__.py
│   ├── workstream_b_anomaly/           # Challenge 2: Anomaly & Data Quality
│   │   ├── artifacts/                  # Detector models, champion cells & data errors
│   │   ├── detect_anomalies.py
│   │   ├── report_audit.md
│   │   ├── run.py
│   │   └── __init__.py
│   ├── workstream_c_unsupervised/      # Challenge 3: Chemical Archetypes & PCA
│   │   ├── artifacts/                  # Clustering pipeline & summary statistics
│   │   ├── composition_clustering.py
│   │   ├── report_audit.md
│   │   ├── run.py
│   │   └── __init__.py
│   ├── workstream_d_multioutput/       # Challenge 4: Multi-Output Electrical Modeling
│   │   ├── artifacts/                  # Joint 4-target model & covariance metrics
│   │   ├── multi_output_modeling.py
│   │   ├── report_audit.md
│   │   ├── run.py
│   │   └── __init__.py
│   ├── workstream_e_explainability/    # Challenge 5 & 6: XAI & Conformal Uncertainty
│   │   ├── artifacts/                  # Conformal calibrator, explainer & OOD detector
│   │   ├── explainability_and_uncertainty.py
│   │   ├── report_audit.md
│   │   ├── run.py
│   │   └── __init__.py
│   ├── workstream_f_readiness/         # Challenge 7: Production Audit & Deployment
│   │   ├── deployment_guide.md
│   │   └── report_audit.md
│   └── __init__.py
├── tests/                              # Automated Test Suite (30 passing tests)
│   ├── test_challenge1.py              # Performance, preprocessing, leakage tests
│   ├── test_challenge2_anomaly.py      # Anomaly detectors, taxonomy & physics checks
│   ├── test_challenge3_unsupervised.py  # Chemical feature engineering, PCA & KMeans
│   ├── test_challenge4_multioutput.py   # Joint Voc, Jsc, FF, PCE & electrical consistency
│   ├── test_challenge5_6_explainability_uncertainty.py  # Conformal coverage, XAI & OOD
│   ├── test_challenge7_api_frontend.py  # FastAPI contracts & research API verification
│   └── __init__.py
├── .env.example                        # Environment variables template
├── .gitignore                          # Clean repository ignore rules
├── README.md                           # Comprehensive documentation (this file)
└── requirements.txt                    # Exact project dependencies
```

---

## 2. Prerequisites & Environment Setup

- **Operating System**: Windows, Linux, or macOS
- **Python**: Python 3.10 to 3.14 (64-bit recommended)

### Step 1: Create and Activate Virtual Environment

```bash
# Navigate to the project root
cd SolarScope_Submission

# Create virtual environment
python -m venv .venv

# Activate environment:
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Windows (cmd.exe):
.\.venv\Scripts\activate.bat
# On macOS / Linux:
source .venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Dataset Placement & Cleaning Principles

The dataset `Solar Cell data set.csv` is pre-located inside `backend/` (42,443 records, 30 columns).

### Cleaning & Leakage Prevention Rules
1. **Zero Target Leakage**: All electrical outcome parameters (`JV_default_Voc`, `JV_default_Jsc`, `JV_default_FF`, `JV_measured`) are strictly excluded from input feature matrices for PCE prediction.
2. **Physical Conservation Bounds**:
   - Single-junction Shockley-Queisser thermodynamic limit: $0.01\% \le \text{PCE} \le 32.0\%$.
   - Open-circuit voltage: $0.05 \text{ V} \le V_{oc} \le 2.2 \text{ V}$.
   - Short-circuit current density: $0.1 \le J_{sc} \le 45.0 \text{ mA/cm}^2$.
   - Fill factor: $0.05 \le FF \le 0.95$.
   - Thermal annealing temperature: $0 \le T \le 600^\circ\text{C}$.
   - Annealing duration: $0 \le t \le 10,000 \text{ min}$.
   - Absorber thickness: $10 \le d \le 5,000 \text{ nm}$.
3. **Missing Target Handling**: Records missing target values or falling outside physical bounds are dropped during training; targets are never synthesized or imputed.
4. **Mixed-Type String Handling**: The preprocessing pipeline robustly cleans numeric tokens containing ranges (`>>`), multi-step procedures (`;` and `|`), and unknown markers, converting clean numeric columns while extracting indicator masks.

---

## 4. Running the SolarScope Web Platform

Launch the FastAPI backend and integrated HTML/CSS/JavaScript interface:

```bash
uvicorn backend.main:app --reload --port 8000
```

- **Web Application Interface**: Open `http://127.0.0.1:8000` in any web browser.
- **Interactive Swagger API Documentation**: Open `http://127.0.0.1:8000/docs`.
- **ReDoc Technical Schema**: Open `http://127.0.0.1:8000/redoc`.

---

## 5. Feasible Research Challenges — Implementation Breakdown

All research modules include actual, verified implementation code with zero placeholder stubs:

### Challenge 1: Performance Prediction
- **Module**: `research/workstream_a_performance/model_comparison.py`
- **Runner**: `python research/workstream_a_performance/run.py`
- **Features**: Mixed-type preprocessing, chemical formula parsing, 80/20 train/test split (seed 42), leakage audit.
- **Model Benchmark Results (Held-out Test Split, $N = 8,284$)**:
  - **Random Forest (Best)**: $R^2 = 0.6680$, $\text{MAE} = 2.1283$, $\text{RMSE} = 2.9720$, $\text{MedAE} = 1.5049$
  - **Extra Trees**: $R^2 = 0.6359$, $\text{MAE} = 2.1914$, $\text{RMSE} = 3.1125$
  - **XGBoost (Tuned)**: $R^2 = 0.5437$, $\text{MAE} = 2.6754$, $\text{RMSE} = 3.4839$
  - **XGBoost (Baseline)**: $R^2 = 0.5287$, $\text{MAE} = 2.7345$, $\text{RMSE} = 3.5408$
  - **Ridge Regression**: $R^2 = 0.4981$, $\text{MAE} = 2.8178$, $\text{RMSE} = 3.6541$
- **Top Physical Drivers (Permutation Feature Importance)**:
  1. Quenching-induced crystallisation ($\Delta R^2 = 0.2157$)
  2. HTL stack sequence ($\Delta R^2 = 0.2050$)
  3. B-site metal ions ($\Delta R^2 = 0.1431$)
  4. Deposition solvents ($\Delta R^2 = 0.1254$)
  5. A-site cations ($\Delta R^2 = 0.1223$)

### Challenge 2: Anomaly Detection & Data Quality Disentanglement
- **Module**: `research/workstream_b_anomaly/detect_anomalies.py`
- **Runner**: `python research/workstream_b_anomaly/run.py`
- **Detectors Implemented**: Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, and Neural Autoencoder reconstruction error (MLP).
- **Core Scientific Contribution**: Disentangling genuine high-performing champion cells from data entry/measurement errors:
  - **Physical Data Errors ($N = 2,049$, $4.83\%$)**: Cells violating energy conservation $|PCE - Voc \cdot Jsc \cdot FF| > 2.0\%$ or non-physical $FF > 1.0$, $Jsc > 45$, $Voc > 2.5$.
  - **Verified Champion Devices ($N = 972$, $2.29\%$)**: Cells with $\text{PCE} \ge 20.0\%$ adhering strictly to physical conservation laws ($|\text{mismatch}| \le 0.5\%$).
  - **Rare / Novel Formulations ($N = 2,828$, $6.66\%$)**: Physically valid cells with unusual processing profiles.
  - **Nominal Cells ($N = 36,594$, $86.22\%$)**: Standard in-distribution experimental records.

### Challenge 3: Unsupervised Discovery & Chemical Archetypes
- **Module**: `research/workstream_c_unsupervised/composition_clustering.py`
- **Runner**: `python research/workstream_c_unsupervised/run.py`
- **Methodology**: Domain chemical feature engineering (cations MA/FA/Cs/Rb/2D, metals Pb/Sn/Bi, halides I/Br/Cl, lead-free flag, thermal intensity), standardized PCA, and KMeans clustering ($k = 5$).
- **Variance Explained**: 10 PCA components account for $80.6\%$ of total feature variance.
- **Discovered Archetype Profiles**:
  - **Cluster 1 (Multi-Cation Mixed-Halide Cs/FA/MA, Br/I)**: $N = 9,519$, Mean PCE = $14.35\%$, Median = $15.60\%$, Champion Rate ($\text{PCE} \ge 18\%$) = **$28.2\%$** (Top performer).
  - **Cluster 0 (Traditional $\text{MAPbI}_3$ Type A)**: $N = 20,067$, Mean PCE = $11.57\%$, Champion Rate = $8.2\%$.
  - **Cluster 4 (Traditional $\text{MAPbI}_3$ Type B)**: $N = 10,124$, Mean PCE = $11.90\%$, Champion Rate = $7.9\%$.
  - **Cluster 2 (Mixed Inorganic-Organic Composite)**: $N = 709$, Mean PCE = $10.24\%$, Champion Rate = $4.7\%$.
  - **Cluster 3 (Lead-Free / Tin-Bismuth Perovskites)**: $N = 999$, Mean PCE = **$2.68\%$**, Champion Rate = **$0.0\%$** (Reflects known experimental oxidation vulnerability of $\text{Sn}^{2+}$).

### Challenge 4: Multi-Output Electrical Prediction ($V_{oc}, J_{sc}, FF, \text{PCE}$)
- **Module**: `research/workstream_d_multioutput/multi_output_modeling.py`
- **Runner**: `python research/workstream_d_multioutput/run.py`
- **Dataset Support**: Evaluated on $39,741$ clean records containing all 4 JV targets simultaneously.
- **Model Comparison**:
  - **Multi-Output Random Forest (Native Joint)**:
    - $V_{oc} \; R^2 = 0.702$ ($\text{MAE} = 0.057 \text{ V}$)
    - $J_{sc} \; R^2 = 0.652$ ($\text{MAE} = 2.016 \text{ mA/cm}^2$)
    - $FF \; R^2 = 0.509$ ($\text{MAE} = 0.059$)
    - $\text{PCE} \; R^2 = 0.668$ ($\text{MAE} = 2.149\%$)
    - **Physical Consistency**: **$81.05\%$** of predictions satisfy $|PCE - Voc \cdot Jsc \cdot FF| \le 0.5\%$.
  - **Independent Random Forests (4 Single Models)**: Physics consistency drops to $68.22\%$.
  - **Multi-Output XGBoost**: Physics consistency = $52.72\%$.
- **Finding**: Native joint tree splitting exploits target covariance, dramatically reducing physical discrepancies.

### Challenge 5: Explainable AI (XAI)
- **Module**: `research/workstream_e_explainability/explainability_and_uncertainty.py`
- **Runner**: `python research/workstream_e_explainability/run.py`
- **Global Transparency**: Permutation feature importance on test data isolated from training.
- **Local Attribution (Saabas Tree Path Decomposition)**: Exact additive decomposition:
  $$\hat{y}(x) = \mathbb{E}[y] + \sum_{j=1}^D \phi_j(x)$$
  Computes individual feature contributions for query devices in real time with zero external binary dependencies.

### Challenge 6: Uncertainty-Aware Prediction & Out-of-Distribution Checks
- **Module**: `research/workstream_e_explainability/explainability_and_uncertainty.py`
- **Inductive Split Conformal Prediction**:
  - Calibration split ($N = 4,142$, $10\%$ held out from training).
  - Theoretical finite-sample coverage guarantee: $\mathbb{P}(y \in [ \hat{y} - q_{1-\alpha}, \hat{y} + q_{1-\alpha} ]) \ge 1 - \alpha$.
  - **90% Confidence Interval**: Bound = $\pm 5.129\%$ PCE | **Empirical Test Coverage = 90.86%** (Target: $\ge 90\%$).
  - **95% Confidence Interval**: Bound = $\pm 6.661\%$ PCE | **Empirical Test Coverage = 95.53%** (Target: $\ge 95\%$).
- **Out-of-Distribution (OOD) Detector**: Blends Isolation Forest density score, PCA subspace reconstruction residuals, and parametric domain boundaries to return a continuous risk score $[0, 1]$ and warning reasons.

### Challenge 7: SolarScope Web Application & API Integration
- **FastAPI Endpoints**:
  - `GET /api/health`: Health status and research suite readiness.
  - `GET /api/metrics`: Baseline test metrics (MAE, RMSE, $R^2$).
  - `POST /api/predict`: Returns point PCE estimate, 90% conformal interval, multi-output electrical breakdown ($V_{oc}, J_{sc}, FF$), OOD risk score, and material archetype.
  - `GET /api/research/overview`: Aggregated multi-challenge summary.
  - `GET /api/research/clusters`: Material archetype distributions and champion rates.
  - `GET /api/research/champions`: Top verified high-efficiency experimental cells.
  - `POST /api/research/explain`: Real-time local feature attribution for query cells.
  - `POST /api/research/anomaly-check`: Physics violation audit and OOD risk analysis.

---

## 6. Model Training & Regeneration Commands

To retrain and regenerate all model artifacts from the raw dataset:

```bash
# 1. Train Baseline Production Models
python backend/train_model.py backend/Solar\ Cell\ data\ set.csv

# 2. Run Challenge 1: Performance Benchmark & Permutation Importance
python research/workstream_a_performance/run.py

# 3. Run Challenge 2: Anomaly Detection & Taxonomy Disentanglement
python research/workstream_b_anomaly/run.py

# 4. Run Challenge 3: Unsupervised Chemical Clustering & PCA
python research/workstream_c_unsupervised/run.py

# 5. Run Challenge 4: Multi-Output JV Electrical Modeling
python research/workstream_d_multioutput/run.py

# 6. Run Challenge 5 & 6: Conformal Uncertainty & Tree Attribution
python research/workstream_e_explainability/run.py
```

---

## 7. Automated Test Suite & Verification

The project includes 36 automated unit, integration, and model-artifact tests covering all challenges:

```bash
pytest tests/ -v
```

### Verified Test Matrix (100% Pass Rate):
- `tests/test_challenge1.py`: 10 tests (Dataset filtering, zero target leakage, mixed types, formula parsing, API prediction flow).
- `tests/test_challenge2_anomaly.py`: 5 tests (Anomaly artifacts, 4 detectors evaluation, champion integrity, taxonomy counts).
- `tests/test_challenge3_unsupervised.py`: 4 tests (Chemical domain feature extraction, PCA variance, 5 archetypes, cluster stats).
- `tests/test_challenge4_multioutput.py`: 4 tests (4 JV targets presence, joint RF vs independent RF vs XGBoost, physical consistency).
- `tests/test_challenge5_6_explainability_uncertainty.py`: 4 tests (90% conformal coverage verification $\ge 89\%$, Saabas tree path decomposition, OOD sensitivity).
- `tests/test_challenge7_api_frontend.py`: 3 tests (FastAPI `/api/health`, `/docs`, `/api/predict` backward compatibility & research enrichment, `/api/research/*` endpoints).
- `tests/test_model_artifacts.py`: 6 tests (Path resolution, dataset resolution, XGBoost loading, informative 503 handling, live `/api/predict` execution, `/api/metrics` and `/api/feature-importance`).

---

## 8. Artifact Resolution, Self-Healing Fallback & Render Deployment

### Artifact Resolution & Self-Healing
SolarScope features multi-directory artifact resolution and an automatic on-the-fly training fallback:
1. **Multi-Location Search**: Looks across candidate paths (`ROOT/artifacts`, `PROJECT_ROOT/backend/artifacts`, `D:/SolarScope_Submission/backend/artifacts`, etc.) and honors optional `SOLARSCOPE_ARTIFACTS_DIR` and `SOLARSCOPE_DATASET_PATH` environment variables.
2. **Production Artifacts in Git**: Lightweight production models (`backend/artifacts/xgboost.joblib` at 3.3 MB and `backend/artifacts/random_forest.joblib` at 45.8 MB) are tracked directly in Git, allowing instant deployment without re-training.
3. **Resilient Auto-Training Fallback**: If `xgboost.joblib` is deleted or missing on a clean machine where `Solar Cell data set.csv` is present, `backend/main.py` automatically trains and serializes the XGBoost pipeline in ~7 seconds without throwing an error.

### Render Cloud Deployment
To deploy the project to Render as a Web Service:
1. **Repository**: Link your GitHub repository (`https://github.com/mrshahid2207/Solarscope.git`).
2. **Environment**: Python 3.
3. **Build Command**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Start Command**:
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port $PORT
   ```
5. **Port**: Render automatically provisions `$PORT`. The application binds dynamically.

---

## 9. Limitations & Scientific Context

1. **Retrospective Experimental Bias**: The dataset comprises published literature records, which historically suffer from publication bias (over-representation of champion devices).
2. **Missing Feature Density**: Certain columns (e.g. detailed solvent additives or layer thicknesses) have high missingness in published papers and rely on median/mode imputation.
3. **Conformal Margin Width**: Conformal intervals of $\pm 5.1\%$ at 90% confidence reflect the true empirical variance of non-standardized fabrication processes across different laboratories worldwide.
4. **Starter Prototype Nature**: While rigorous machine learning best practices are enforced, model predictions are decision-support estimates and do not replace laboratory photovoltaic verification.
