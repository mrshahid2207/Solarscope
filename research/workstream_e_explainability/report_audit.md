# Workstream E — Explainability & Uncertainty Audit & Feasibility Report

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FEASIBLE VIA NATIVE TREE DECOMPOSITION, PERMUTATION IMPORTANCE, INDUCTIVE CONFORMAL PREDICTION, AND MAHALANOBIS/ISOLATION OOD SCORING**
- **Objective**: Provide interpretable local/global explanations, calibrated prediction intervals with finite-sample coverage guarantees, and out-of-distribution (OOD) detection for materials discovery.
- **Dependency Audit**:
  - `shap`: Incompatible on Python 3.14 Windows (no wheel distribution available).
  - Native alternative: Tree feature attribution decomposition ($\hat{y}(x) = \text{base} + \sum_j \phi_j(x)$) and Permutation Feature Importance (`sklearn.inspection.permutation_importance`).
  - Conformal Prediction: Implemented directly via Inductive Split Conformal Prediction (zero external dependencies, mathematically exact).

---

## 2. Statistical Foundations & Technical Approach

### A. Explainability without C-extension SHAP
Tree ensemble predictions can be written as the sum of decision path contributions:
$$\hat{y}(x) = \mathbb{E}[y] + \sum_{j=1}^D \text{contrib}_j(x)$$
For tree-based models, tracking sample movement across split nodes yields the exact additive attribution of each feature to the final prediction for individual queries. Combined with test-set Permutation Importance, this delivers full global and local transparency without relying on unmaintained third-party C-bindings.

### B. Inductive Split Conformal Prediction
Standard ML models output a single point estimate $\hat{y}$ without reliable error bounds. Conformal prediction provides distribution-free, finite-sample valid prediction intervals:
$$C(x) = [\hat{y}(x) - q_{1-\alpha}, \; \hat{y}(x) + q_{1-\alpha}]$$
where $q_{1-\alpha}$ is the $\lceil (n_{cal} + 1)(1 - \alpha) \rceil / n_{cal}$ empirical quantile of absolute residuals $|y_i - \hat{y}_i|$ on a dedicated held-out calibration set.
- Theoretical guarantee: $\mathbb{P}(y \in C(x)) \ge 1 - \alpha$ under exchangeability, requiring no normality assumptions.
- We implement split conformal intervals for both $90\%$ ($\alpha = 0.10$) and $95\%$ ($\alpha = 0.05$) confidence.

### C. Out-of-Distribution (OOD) Detection
When a user queries the model with an exotic or unrealistic material formulation (e.g. unknown solvent, extreme annealing temperature, or unrepresented metal combination), the model must flag that the input lies outside the training support.
- We construct an OOD scorer combining:
  1. Tree ensemble variance / leaf path distance.
  2. Isolation Forest feature-space anomaly score ($s(x) \in [0, 1]$).
  3. Mahalanobis distance in the reduced PCA space.

---

## 3. Acceptance Criteria
1. Conformal calibrator trained on held-out calibration split ($10\%$ of training data).
2. Empirical test coverage validated on test set: empirical coverage must meet or exceed $89.0\%$ for the nominal $90\%$ interval.
3. Prediction interval width analyzed across PCE ranges.
4. Local explanation function returns top positive and negative contributing factors for any input sample.
5. OOD score function returns a continuous risk metric $[0, 1]$ and binary out-of-domain flag.
6. Serialized calibrator and scoring artifacts saved to `research/workstream_e_explainability/artifacts/`.
