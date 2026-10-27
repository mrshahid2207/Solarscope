# Workstream B — Anomaly Detection Audit & Feasibility Report

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FEASIBLE (with scikit-learn algorithms and MLP Autoencoder; deep PyTorch/TF VAE blocked by Python 3.14 Windows environment)**
- **Objective**: Implement unsupervised anomaly detectors (Isolation Forest, Local Outlier Factor, One-Class SVM, and neural reconstruction autoencoders), and rigorously separate **physically valid champion devices** from **probable data entry/measurement errors**.
- **Dependencies**: `scikit-learn` (1.9.1), `numpy` (2.5.4), `pandas` (3.1.0). (PyTorch/TensorFlow unavailable on Python 3.14).

---

## 2. Dataset & Quality Findings for Anomaly Detection
Auditing the 42,443 rows revealed two distinct types of unusual records:

1. **Probable Data Errors & Physical Violations**:
   - $FF > 1.0$: 22 records report fill factor exceeding unity (e.g., $1.2, 5.0$). By definition, solar cell fill factor is bounded by $0 \le FF \le 1$ ($FF = \frac{P_{max}}{V_{oc} \cdot J_{sc}}$). Values $> 1.0$ represent severe data entry errors (e.g. entering percentages as decimals or raw numbers).
   - $V_{oc} > 2.5\text{ V}$: 1 record with $4.05\text{ V}$ in a single-junction cell context.
   - $J_{sc} > 50\text{ mA/cm}^2$: 2 records with $J_{sc} = 144.1\text{ mA/cm}^2$ (physically impossible under AM1.5G 1-sun solar spectrum).
   - Severe Physics Mismatch: 1,047 records where $|PCE - V_{oc} \cdot J_{sc} \cdot FF| > 2.0\%$.
   - Dimension Outliers: Thickness entries with $5,500,000\text{ nm}$ or $4,000,000,000\text{ nm}$.

2. **Legitimate High-Performing Champions**:
   - 1,024 records exhibit valid $PCE \ge 20.0\%$ with physically verified JV consistency ($|PCE - V_{oc} \cdot J_{sc} \cdot FF| < 0.5\%$).
   - Standard anomaly detectors (like Isolation Forest) flag both champion cells and data corruptions as "outliers" simply because both reside in low-density feature/target regions.
   - **Crucial scientific requirement**: The anomaly detection system must disentangle **champion material formulations** from **corrupt records**.

---

## 3. Feasibility of Autoencoders / VAEs
- **Deep PyTorch / TensorFlow VAE**: BLOCKED on Python 3.14.5 (no binary wheels for Python 3.14 on Windows; building from source requires C++ toolchains and CUDA configs not present).
- **Feasible Solution**: `sklearn.neural_network.MLPRegressor` configured as an autoencoder ($D \to 32 \to 8 \to 32 \to D$), trained with $X \to X$ to minimize mean squared reconstruction error:
  $$\mathcal{L}_{recon}(x) = \|x - \hat{x}\|_2^2$$
  Samples with large reconstruction error represent irregular feature combinations.

---

## 4. Proposed Methods
1. **Algorithms**:
   - **Isolation Forest**: Tree ensemble isolation depth score.
   - **Local Outlier Factor (LOF)**: Density ratio compared to $k$-nearest neighbors.
   - **One-Class SVM**: Non-linear kernel boundary in high-dimensional feature space.
   - **MLP Autoencoder**: Bottleneck neural reconstruction error.
2. **Disentanglement Taxonomy**:
   - **Category A (Data Error)**: Outlier score $\le$ threshold AND physically inconsistent ($FF > 1.0$, $J_{sc} > 50$, or $|PCE - V_{oc} \cdot J_{sc} \cdot FF| > 2.0\%$).
   - **Category B (Champion Formulation)**: Outlier score $\le$ threshold AND valid high efficiency ($PCE \ge 20.0\%$, $|PCE - V_{oc} \cdot J_{sc} \cdot FF| \le 0.5\%$).
   - **Category C (Novel Process Setting)**: Outlier score $\le$ threshold AND normal PCE ($5 \le PCE < 20\%$) representing rare materials or unusual annealing protocols.
   - **Category D (In-Distribution / Nominal)**: Normal score and standard PCE.

---

## 5. Acceptance Criteria
1. Train detectors strictly on input features (no target leakage).
2. Compute anomaly scores and flags across all 4 candidate methods.
3. Validate agreement matrix between anomaly flags and ground-truth physical violations.
4. Output structured tabular summary and champion list to `research/workstream_b_anomaly/artifacts/`.
