"""
Workstream C: Unsupervised Discovery
Composition-aware feature engineering, PCA/t-SNE dimensionality reduction, KMeans clustering,
and Cluster-versus-PCE performance correlation analysis.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from research.common.data_loader import (
    load_raw_dataset,
    clean_numeric_series,
    RANDOM_SEED,
    TARGET_PCE,
    PHYSICAL_BOUNDS
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def engineer_composition_features(df: pd.DataFrame) -> Tuple_DF:
    """
    Extracts physically and chemically meaningful domain features from raw material strings.
    """
    feats = pd.DataFrame(index=df.index)

    # 1. Chemical ion presence flags
    a_ions = df["Perovskite_composition_a_ions"].fillna("").astype(str).str.upper()
    b_ions = df["Perovskite_composition_b_ions"].fillna("").astype(str).str.upper()
    c_ions = df["Perovskite_composition_c_ions"].fillna("").astype(str).str.upper()
    short = df["Perovskite_composition_short_form"].fillna("").astype(str).str.upper()

    # Cations (A-site)
    feats["has_ma"] = (a_ions.str.contains("MA") | short.str.contains("MA")).astype(int)
    feats["has_fa"] = (a_ions.str.contains("FA") | short.str.contains("FA")).astype(int)
    feats["has_cs"] = (a_ions.str.contains("CS") | short.str.contains("CS")).astype(int)
    feats["has_rb"] = (a_ions.str.contains("RB") | short.str.contains("RB")).astype(int)
    feats["has_2d_cation"] = (a_ions.str.contains("BA") | a_ions.str.contains("PEA")).astype(int)
    feats["is_multi_cation"] = (a_ions.str.contains(";") | a_ions.str.contains(",")).astype(int)

    # Divalent Metals (B-site)
    feats["has_pb"] = (b_ions.str.contains("PB") | short.str.contains("PB")).astype(int)
    feats["has_sn"] = (b_ions.str.contains("SN") | short.str.contains("SN")).astype(int)
    feats["has_bi"] = (b_ions.str.contains("BI") | short.str.contains("BI")).astype(int)
    feats["is_lead_free"] = ((feats["has_pb"] == 0) & ((feats["has_sn"] == 1) | (feats["has_bi"] == 1))).astype(int)
    feats["is_mixed_metal"] = (b_ions.str.contains(";") | b_ions.str.contains("PB; SN")).astype(int)

    # Halides (X/C-site)
    feats["has_i"] = (c_ions.str.contains("I") | short.str.contains("I")).astype(int)
    feats["has_br"] = (c_ions.str.contains("BR") | short.str.contains("BR")).astype(int)
    feats["has_cl"] = (c_ions.str.contains("CL") | short.str.contains("CL")).astype(int)
    feats["is_mixed_halide"] = ((feats["has_i"] + feats["has_br"] + feats["has_cl"]) > 1).astype(int)

    # 2. Process features
    temp = clean_numeric_series(df["Perovskite_deposition_thermal_annealing_temperature"], 0, 600)
    time = clean_numeric_series(df["Perovskite_deposition_thermal_annealing_time"], 0, 10000)
    thick = clean_numeric_series(df["Perovskite_thickness"], 10, 5000)

    # Impute medians for clustering feature space
    feats["annealing_temp"] = temp.fillna(temp.median())
    feats["annealing_time"] = time.fillna(time.median())
    feats["perovskite_thickness"] = thick.fillna(thick.median())
    feats["thermal_intensity"] = feats["annealing_temp"] * np.log1p(feats["annealing_time"])

    # 3. Architecture flags
    arch = df["Cell_architecture"].fillna("").astype(str).str.lower()
    feats["is_nip"] = arch.str.contains("nip").astype(int)
    feats["is_pin"] = arch.str.contains("pin").astype(int)

    # 4. Additive present flag
    additives = df["Perovskite_additives_compounds"].fillna("").astype(str).str.lower()
    feats["has_additive"] = (~additives.isin(["", "undoped", "unknown", "none"])).astype(int)

    return feats

# Type hint helper
Tuple_DF = pd.DataFrame

def run_workstream_c():
    print("=" * 60)
    print("WORKSTREAM C: Unsupervised Discovery & Chemical Archetype Clustering")
    print("=" * 60)

    # 1. Load data
    df = load_raw_dataset()
    pce = pd.to_numeric(df[TARGET_PCE], errors="coerce")
    valid_mask = pce.notna() & (pce >= PHYSICAL_BOUNDS["PCE_MIN"]) & (pce <= PHYSICAL_BOUNDS["PCE_MAX"])
    df = df[valid_mask].copy()
    pce = pce[valid_mask]
    n_samples = len(df)
    print(f"Loaded {n_samples:,} physically valid records for unsupervised discovery.")

    # 2. Engineer Composition Features
    print("Extracting domain-specific composition features...")
    feats = engineer_composition_features(df)
    print(f"Engineered {feats.shape[1]} composition and process features.")

    # 3. Standardize & Dimensionality Reduction (PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feats)

    print("\nComputing Principal Component Analysis (PCA)...")
    pca = PCA(n_components=10, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)

    var_ratios = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    cum_var = [round(float(c), 4) for c in np.cumsum(pca.explained_variance_ratio_)]
    print(f"PCA Variance Explained: PC1={var_ratios[0]:.3f}, PC2={var_ratios[1]:.3f}, PC3={var_ratios[2]:.3f}")
    print(f"Cumulative Variance (10 components): {cum_var[-1]:.3f}")

    # Top feature contributions to PC1 and PC2
    pc1_top = pd.Series(pca.components_[0], index=feats.columns).abs().sort_values(ascending=False).head(5)
    pc2_top = pd.Series(pca.components_[1], index=feats.columns).abs().sort_values(ascending=False).head(5)
    print("Top Loadings for PC1:", dict(pc1_top.round(3)))
    print("Top Loadings for PC2:", dict(pc2_top.round(3)))

    # 4. KMeans Clustering into 5 Material Archetypes
    K_CLUSTERS = 5
    print(f"\nFitting KMeans clustering (k={K_CLUSTERS})...")
    kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    df["cluster"] = cluster_labels
    df["pce"] = pce

    # 5. Cluster-versus-PCE Performance Analysis
    cluster_analysis = []
    archetype_names = {
        0: "Archetype A",
        1: "Archetype B",
        2: "Archetype C",
        3: "Archetype D",
        4: "Archetype E"
    }

    print("\n--- CLUSTER VERSUS PCE PERFORMANCE ANALYSIS ---")
    print(f"{'Cluster':<14} | {'Size':<7} | {'Mean PCE':<9} | {'Median PCE':<11} | {'Std Dev':<8} | {'Champion % (>=18%)':<18} | {'Dominant Chemistry'}")
    print("-" * 110)

    cluster_summaries = {}
    for c_id in range(K_CLUSTERS):
        c_sub = df[df["cluster"] == c_id]
        c_pce = c_sub["pce"]
        c_feats = feats.loc[c_sub.index]

        c_size = len(c_sub)
        mean_pce = float(c_pce.mean())
        median_pce = float(c_pce.median())
        std_pce = float(c_pce.std())
        p25 = float(c_pce.quantile(0.25))
        p75 = float(c_pce.quantile(0.75))
        iqr = float(p75 - p25)
        max_pce = float(c_pce.max())
        champion_rate = float((c_pce >= 18.0).mean() * 100)

        # Dominant chemistry identification
        top_a = c_feats[["has_ma", "has_fa", "has_cs", "is_multi_cation"]].mean().to_dict()
        top_b = c_feats[["has_pb", "has_sn", "is_lead_free"]].mean().to_dict()
        top_c = c_feats[["has_i", "has_br", "is_mixed_halide"]].mean().to_dict()
        nip_pct = float(c_feats["is_nip"].mean() * 100)

        # Assign descriptive chemical name
        if top_b["is_lead_free"] > 0.4:
            desc = "Lead-Free / Tin-Bismuth Perovskites"
        elif top_a["is_multi_cation"] > 0.6 or top_c["is_mixed_halide"] > 0.6:
            desc = "Multi-Cation Mixed-Halide (Cs/FA/MA, Br/I)"
        elif top_a["has_fa"] > 0.6 and top_a["has_ma"] < 0.3:
            desc = "FA-Rich Formamidinium Lead Iodide"
        elif top_a["has_ma"] > 0.8:
            desc = "Traditional MAPbI3 Methylammonium Formulation"
        else:
            desc = "Mixed Inorganic-Organic Composite Formulations"

        archetype_names[c_id] = desc

        print(f"Cluster {c_id} ({c_size:>5,}) | {mean_pce:6.2f}%   | {median_pce:6.2f}%     | {std_pce:5.2f}    | {champion_rate:5.1f}%             | {desc}")

        cluster_summaries[f"Cluster_{c_id}"] = {
            "cluster_id": c_id,
            "archetype_name": desc,
            "sample_count": c_size,
            "percentage_of_dataset": round(c_size / n_samples * 100, 2),
            "pce_statistics": {
                "mean": round(mean_pce, 2),
                "std": round(std_pce, 2),
                "median": round(median_pce, 2),
                "q25": round(p25, 2),
                "q75": round(p75, 2),
                "iqr": round(iqr, 2),
                "max": round(max_pce, 2),
                "champion_rate_pce_ge_18": round(champion_rate, 2)
            },
            "chemical_features": {
                "multi_cation_fraction": round(float(top_a["is_multi_cation"]), 3),
                "mixed_halide_fraction": round(float(top_c["is_mixed_halide"]), 3),
                "lead_free_fraction": round(float(top_b["is_lead_free"]), 3),
                "nip_architecture_fraction": round(nip_pct / 100, 3)
            }
        }

    # 6. Save Artifacts
    summary_payload = {
        "n_samples": n_samples,
        "n_features_engineered": feats.shape[1],
        "pca_explained_variance_10_components": cum_var[-1],
        "pca_variance_per_component": var_ratios,
        "clusters": cluster_summaries
    }

    out_summary = ARTIFACTS_DIR / "clustering_summary.json"
    out_summary.write_text(json.dumps(summary_payload, indent=2))
    print(f"\nSaved clustering summary to: {out_summary}")

    # Save models
    joblib.dump({
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "archetype_names": archetype_names,
        "feature_columns": feats.columns.tolist()
    }, ARTIFACTS_DIR / "unsupervised_models.joblib")
    print(f"Saved unsupervised pipeline artifact to: {ARTIFACTS_DIR / 'unsupervised_models.joblib'}")

    return summary_payload

if __name__ == "__main__":
    run_workstream_c()
