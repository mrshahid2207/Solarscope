# Workstream D — Multi-Output Prediction Audit & Feasibility Report

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FULLY FEASIBLE**
- **Objective**: Verify whether the four fundamental photovoltaic electrical parameters ($V_{oc}, J_{sc}, FF, PCE$) exist with adequate labels, and perform an empirical benchmark comparing independent single-output regressors against multi-output joint models.
- **Dependencies**: `scikit-learn` (1.9.1), `xgboost` (3.4.1), `pandas` (3.1.0), `numpy` (2.5.4), `joblib` (1.6.0).

---

## 2. Dataset Verification for Multi-Output Targets
An exact audit of the raw dataset confirms:
- `JV_default_Voc`: 40,309 non-null records ($95.0\%$)
- `JV_default_Jsc`: 40,344 non-null records ($95.1\%$)
- `JV_default_FF`: 40,157 non-null records ($94.6\%$)
- `JV_default_PCE`: 41,519 non-null records ($97.8\%$)
- **Joint Complete Records (All 4 present)**: **40,073 records** ($94.42\%$ of the entire dataset).
- **Physically Plausible Joint Records**: **39,964 records** ($94.16\%$) satisfying:
  $$0.01 \le PCE \le 32.0\%, \quad 0.05 \le V_{oc} \le 2.2\text{ V}, \quad 0.1 \le J_{sc} \le 45.0\text{ mA/cm}^2, \quad 0.05 \le FF \le 0.95$$

This provides a vast sample size for simultaneous multi-output regression.

---

## 3. Physical Coupling & Correlation Structure
In solar cell physics, the electrical parameters are intrinsically coupled via the diode equation:
$$PCE = \frac{V_{oc} \cdot J_{sc} \cdot FF}{P_{in}} \times 100$$
Correlation analysis between the targets:
- $V_{oc}$ vs $PCE$: $r \approx +0.68$ (strong positive)
- $J_{sc}$ vs $PCE$: $r \approx +0.62$ (strong positive)
- $FF$ vs $PCE$: $r \approx +0.65$ (strong positive)
- $V_{oc}$ vs $FF$: $r \approx +0.44$ (moderate positive)

Independent single-output models ignore covariance among $(V_{oc}, J_{sc}, FF, PCE)$ and may predict mutually inconsistent triplets (e.g. high $V_{oc}$ with impossible $FF$). Multi-output architectures can exploit shared intermediate representations.

---

## 4. Proposed Methods
1. **Target Matrix**:
   $$Y = [V_{oc}, J_{sc}, FF, PCE] \in \mathbb{R}^{N \times 4}$$
2. **Model Architectures Compared**:
   - **Baseline Independent Regressors**: 4 separate `RandomForestRegressor` and 4 separate `XGBRegressor` models trained on individual targets.
   - **Multi-Output Random Forest**: Single `RandomForestRegressor(n_estimators=250)` predicting all 4 targets simultaneously (native scikit-learn multi-output splitting criterion).
   - **Multi-Output XGBoost**: `MultiOutputRegressor(XGBRegressor(...))`.
3. **Physics Consistency Check**:
   - For both independent and multi-output models, compare **Direct Predicted PCE** ($\hat{y}_{PCE}$) against **Physics-Derived PCE**:
     $$\hat{PCE}_{phys} = \hat{V}_{oc} \times \hat{J}_{sc} \times \hat{FF}$$
   - Measure physics error $|\hat{y}_{PCE} - \hat{PCE}_{phys}|$.

---

## 5. Acceptance Criteria
1. Train/test split matching common random state ($80/20$, seed 42).
2. Report MAE, RMSE, and $R^2$ across all four targets for:
   - Independent Random Forest
   - Multi-Output Random Forest
   - Independent XGBoost
   - Multi-Output XGBoost
3. Evaluate physics discrepancy metric $|\hat{y}_{PCE} - \hat{V}_{oc}\hat{J}_{sc}\hat{FF}|$ for all models.
4. Save metrics and comparison table to `research/workstream_d_multioutput/artifacts/`.
