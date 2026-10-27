# Workstream C — Unsupervised Discovery Audit & Feasibility Report

## 1. Executive Summary & Feasibility Assessment
- **Feasibility Status**: **FEASIBLE (PCA, TruncatedSVD, t-SNE, KMeans, Agglomerative clustering; UMAP is blocked by numba dependency on Python 3.14)**
- **Objective**: Engineer composition-aware domain features (cation/anion ratios, lead-free indicators, tolerance proxies), perform dimensionality reduction and clustering, and investigate how discovered clusters correlate with device PCE.
- **Dependencies**: `scikit-learn` (1.9.1), `numpy` (2.5.4), `pandas` (3.1.0).

---

## 2. Dataset & Chemical Composition Findings
The dataset features distinct perovskite chemical formulation fields:
- `Perovskite_composition_a_ions` (A-site cations):
  - Top cations: MA (methylammonium: 28,586), FA; MA (3,985), Cs; FA; MA (3,807 - "triple cation"), Cs (2,070), Cs; FA (1,061), BA; MA (2D/3D Ruddlesden-Popper: 218).
- `Perovskite_composition_b_ions` (B-site divalent metals):
  - Top metals: Pb (lead: 40,398), Sn (tin: 634), Pb; Sn (499 - narrow bandgap tandem candidate), Bi (bismuth: 263), Sb (antimony: 84).
- `Perovskite_composition_c_ions` (X-site halides):
  - Top halides: I (iodide: 31,964), Br; I (mixed halide: 9,120), Br (947), Cl (35).
- `Perovskite_composition_short_form`: 443 distinct formula abbreviations.
  - Dominant: MAPbI (27,040), CsFAMAPbBrI (3,624), FAMAPbBrI (2,898), FAMAPbI (927).

---

## 3. Dimensionality Reduction Feasibility (PCA vs UMAP)
- **UMAP**: Infeasible on Python 3.14. `umap-learn` requires `numba`, which relies on bytecode inspection and CPython internals not yet released for Python 3.14. Pip compilation fails.
- **Feasible & Statistically Sound Equivalents**:
  1. **Principal Component Analysis (PCA)**: Linear orthogonal projection preserving maximal global variance.
  2. **TruncatedSVD**: Fast randomized matrix decomposition for sparse one-hot feature blocks.
  3. **t-SNE (t-Distributed Stochastic Neighbor Embedding)**: Non-linear manifold learning preserving local neighborhood topologies.

---

## 4. Proposed Methods
1. **Composition-Aware Feature Engineering**:
   - `has_lead` (1 if Pb in B-site, 0 otherwise)
   - `is_lead_free` (1 if Sn/Bi/Sb only, 0 otherwise)
   - `is_multi_cation` (1 if multiple A-site cations, e.g. Cs/FA/MA)
   - `is_mixed_halide` (1 if multiple halides, e.g. Br+I)
   - Cation flags: `has_ma`, `has_fa`, `has_cs`, `has_sn`, `has_bi`
   - Annealing intensity proxy: $\text{Temp} \times \log(1 + \text{Time})$
2. **Clustering & Projection**:
   - Standardize engineered numerical and one-hot material features.
   - Fit PCA (explaining $\ge 80\%$ variance in top components).
   - Fit KMeans clustering ($k=4 \text{ to } 8$ determined by inertia and silhouette score).
3. **Cluster-versus-PCE Analysis**:
   - Compute distribution statistics per cluster: Mean PCE, Median PCE, Standard Deviation, IQR, and Champion Rate ($PCE \ge 18\%$).
   - Identify which chemical formulation clusters achieve the highest efficiency and stability profiles.

---

## 5. Acceptance Criteria
1. Feature extraction script parses A, B, C ion fields and creates compositional flags.
2. 2D and 3D PCA components computed and explained variance ratio documented.
3. Discovered clusters characterized by chemical archetype.
4. Cluster-vs-PCE summary table saved to `research/workstream_c_unsupervised/artifacts/`.
