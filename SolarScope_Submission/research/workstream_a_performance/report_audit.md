# Workstream A — Performance Prediction Audit & Feasibility Report

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FULLY FEASIBLE**
- **Objective**: Improve mixed-type feature preprocessing, conduct target/data-quality auditing, perform fair benchmark model comparison under identical train/test splits, verify zero target leakage, and evaluate model-agnostic feature importance.
- **Python Environment**: Python 3.14.5 on Windows.
- **Required Dependencies**: `scikit-learn` (1.9.1), `xgboost` (3.4.1), `pandas` (3.1.0), `numpy` (2.5.4), `joblib` (1.6.0). All installed and verified.

---

## 2. Dataset & Quality Findings
- **Raw Rows**: 42,443 | **Columns**: 30
- **Target (`JV_default_PCE`)**:
  - Valid entries: 41,519 (97.8% non-null)
  - Mean: 12.03% | Median: 12.73% | Std: 5.23%
  - Non-physical records: 72 exact zeros ($0.0\%$), 5 records $> 35\%$, 1 record with $36.2\%$.
  - Clean filtering rule: retain $0.01 \le PCE \le 32.0\%$, yielding 41,438 clean observations.
- **Mixed-Type Preprocessing Deficiencies in Baseline**:
  - Baseline `train_model.py` only converts string columns to numeric if $\ge 85\%$ of non-missing entries parse as numbers.
  - As a result, `Perovskite_deposition_thermal_annealing_temperature` (which has 25,113 numeric strings out of 42,443, i.e., $59.2\%$) remained an object column! "100.0" and "100" were split into separate arbitrary one-hot categories, losing ordinal and numeric relationship.
  - Same issue for `Perovskite_deposition_thermal_annealing_time` ($57.6\%$ numeric) and thickness columns.
  - Severe extreme outliers detected: thickness values up to $5,500,000$ nm and backcontact thickness up to $4,000,000,000$ nm (measurement unit confusion: nm vs $\mu$m vs angstrom).

---

## 3. Leakage Guard & Security
- Strict exclusion of all electrical outcome columns:
  - `JV_default_PCE` (Target)
  - `JV_default_Voc` (Outcome leakage)
  - `JV_default_Jsc` (Outcome leakage)
  - `JV_default_FF` (Outcome leakage)
  - `JV_measured` (Outcome indicator)
- Feature transformers fitted **strictly on training split only** ($80\%$) to prevent data snooping.

---

## 4. Proposed Methods
1. **Robust Mixed-Type Preprocessor**:
   - Regex-based string numeral extraction with physical bounds clamping:
     - Annealing Temperature: $[0^\circ\text{C}, 600^\circ\text{C}]$
     - Annealing Time: $[0\text{ min}, 10,000\text{ min}]$
     - Perovskite Thickness: $[10\text{ nm}, 5,000\text{ nm}]$
     - Backcontact Thickness: $[5\text{ nm}, 2,000\text{ nm}]$
   - Missing indicator flags (`SimpleImputer(add_indicator=True)`).
   - Frequency-thresholded One-Hot Encoding (`min_frequency=5`) to prevent explosive cardinality on stack sequences while capturing dominant materials.
2. **Model Comparison**:
   - Baseline Random Forest (250 trees)
   - Baseline XGBoost (depth=6, lr=0.05)
   - Tuned XGBoost (regularized, depth=7, subsample=0.85, colsample=0.85)
   - HistGradientBoostingRegressor (native missing value handling, fast histogram binning)
   - Regularized Linear Ridge (interpretable baseline)
   - Evaluation Metrics: MAE, RMSE, $R^2$, Median Absolute Error.
3. **Feature Importance**:
   - Model-native Gini / Split Gain
   - Model-agnostic Permutation Feature Importance on held-out test set.

---

## 5. Acceptance Criteria
1. Train/test split strictly 80/20 with `random_state=42`.
2. $0\%$ target leakage across all candidate models.
3. Benchmark table comparing all candidate models on identical test data.
4. Top 15 features identified with permutation importance scores and standard deviations.
5. Serialized artifacts saved in `research/workstream_a_performance/artifacts/`.
