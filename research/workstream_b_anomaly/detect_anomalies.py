"""
Workstream B: Anomaly Detection
Implements Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, and MLP Autoencoder.
Crucially separates high-performing champion devices from probable data entry/measurement errors.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

from research.common.data_loader import (
    load_raw_dataset,
    clean_and_prepare_features,
    build_default_preprocessor,
    RANDOM_SEED,
    LEAKAGE_COLUMNS,
    TARGET_PCE,
    TARGET_VOC,
    TARGET_JSC,
    TARGET_FF,
    PHYSICAL_BOUNDS
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def run_workstream_b():
    print("=" * 60)
    print("WORKSTREAM B: Anomaly Detection & Data Quality Disentanglement")
    print("=" * 60)

    # 1. Load full raw dataset to audit anomalies across all records
    df = load_raw_dataset()
    n_total = len(df)
    print(f"Loaded raw dataset: {n_total:,} rows.")

    # Convert JV targets to numeric for audit
    for col in [TARGET_PCE, TARGET_VOC, TARGET_JSC, TARGET_FF]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. Physics-based Ground Truth Labeling for Data Quality
    # Rule-based error detection:
    # a. Non-physical FF (> 1.0)
    # b. Non-physical Jsc (> 45 mA/cm2)
    # c. Non-physical Voc (> 2.5 V)
    # d. Severe physics mismatch: |PCE - Voc * Jsc * FF| > 2.0%
    # e. Missing or negative PCE
    
    pce_calc = df[TARGET_VOC] * df[TARGET_JSC] * df[TARGET_FF]
    physics_diff = (df[TARGET_PCE] - pce_calc).abs()

    is_physical_error = (
        (df[TARGET_FF] > 1.0) |
        (df[TARGET_JSC] > 45.0) |
        (df[TARGET_VOC] > 2.5) |
        (physics_diff > 2.0) |
        (df[TARGET_PCE] > 32.0) |
        (df[TARGET_PCE] <= 0.0) |
        df[TARGET_PCE].isna()
    )

    # Legitimate Champions: high PCE (>= 20.0%) and physically consistent
    is_champion = (
        (df[TARGET_PCE] >= 20.0) &
        (physics_diff <= 0.5) &
        (~is_physical_error)
    )

    n_errors = int(is_physical_error.sum())
    n_champions = int(is_champion.sum())
    print(f"Physics ground-truth audit: {n_errors:,} probable errors/corruptions, {n_champions:,} verified high-performing champion cells.")

    # 3. Prepare Feature Matrix (Strictly excluding JV leakage)
    X_raw = df.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df.columns])
    X = clean_and_prepare_features(X_raw)

    # Preprocess features (fit on 80% subsample to avoid memory explosion, transform all)
    np.random.seed(RANDOM_SEED)
    sample_indices = np.random.choice(n_total, size=min(15000, n_total), replace=False)
    
    preprocessor = build_default_preprocessor(X.iloc[sample_indices], scale_numeric=True, categorical_min_frequency=10)
    preprocessor.fit(X.iloc[sample_indices])
    
    # Transform into sparse matrix
    X_proc = preprocessor.transform(X)
    print(f"Preprocessed feature matrix shape: {X_proc.shape}")

    # Reduce dimension via TruncatedSVD for distance/kernel methods (LOF, SVM, Autoencoder)
    pca = TruncatedSVD(n_components=20, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_proc)
    print(f"SVD reduced to 20 components (explained variance ratio: {pca.explained_variance_ratio_.sum():.3f})")

    # 4. Train Unsupervised Anomaly Detectors
    CONTAMINATION = 0.04  # ~4% expected anomaly rate

    # Model 1: Isolation Forest
    print("\nFitting Isolation Forest on feature space...")
    iso = IsolationForest(n_estimators=200, contamination=CONTAMINATION, random_state=RANDOM_SEED, n_jobs=-1)
    iso.fit(X_proc[sample_indices])
    iso_preds = iso.predict(X_proc)  # -1 = anomaly, 1 = normal
    iso_scores = -iso.score_samples(X_proc)  # higher = more anomalous

    # Model 2: Local Outlier Factor (LOF with novelty detection)
    print("Fitting Local Outlier Factor (LOF)...")
    lof = LocalOutlierFactor(n_neighbors=25, novelty=True, contamination=CONTAMINATION)
    lof.fit(X_pca[sample_indices])
    lof_preds = lof.predict(X_pca)
    lof_scores = -lof.score_samples(X_pca)

    # Model 3: One-Class SVM (on PCA space for efficiency)
    print("Fitting One-Class SVM...")
    oc_svm = OneClassSVM(nu=CONTAMINATION, kernel="rbf", gamma="scale")
    oc_svm.fit(X_pca[sample_indices[:5000]])  # fit on subset for fast convergence
    svm_preds = oc_svm.predict(X_pca)
    svm_scores = -oc_svm.score_samples(X_pca)

    # Model 4: Neural Autoencoder (MLPRegressor X -> X reconstruction error)
    print("Fitting Neural Autoencoder (MLP Reconstruction)...")
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(32, 8, 32),
        activation="relu",
        max_iter=80,
        random_state=RANDOM_SEED,
        early_stopping=True
    )
    autoencoder.fit(X_pca[sample_indices], X_pca[sample_indices])
    recon = autoencoder.predict(X_pca)
    recon_error = np.mean((X_pca - recon) ** 2, axis=1)
    recon_threshold = np.percentile(recon_error, 100 * (1 - CONTAMINATION))
    ae_preds = np.where(recon_error > recon_threshold, -1, 1)

    # 5. Comparative Evaluation: Detector overlap and physical violation capture
    detectors = {
        "Isolation Forest": {"preds": iso_preds, "scores": iso_scores},
        "Local Outlier Factor": {"preds": lof_preds, "scores": lof_scores},
        "One-Class SVM": {"preds": svm_preds, "scores": svm_scores},
        "Autoencoder Reconstruction": {"preds": ae_preds, "scores": recon_error}
    }

    detector_metrics = {}
    for name, det in detectors.items():
        flagged_anomalies = int((det["preds"] == -1).sum())
        flagged_pct = round(flagged_anomalies / n_total * 100, 2)
        
        # How many known data errors were flagged?
        errors_caught = int(((det["preds"] == -1) & is_physical_error).sum())
        recall_on_errors = round(errors_caught / max(1, n_errors) * 100, 2)

        # How many legitimate champions were flagged?
        champions_flagged = int(((det["preds"] == -1) & is_champion).sum())
        champion_flag_pct = round(champions_flagged / max(1, n_champions) * 100, 2)

        detector_metrics[name] = {
            "total_anomalies_flagged": flagged_anomalies,
            "flagged_percentage": flagged_pct,
            "data_errors_caught": errors_caught,
            "error_recall_pct": recall_on_errors,
            "champions_flagged_as_outliers": champions_flagged,
            "champions_flagged_pct": champion_flag_pct
        }
        print(f"  {name:25s} -> Flagged: {flagged_anomalies:,} ({flagged_pct}%), Errors Caught: {errors_caught:,} ({recall_on_errors}%), Champions Flagged: {champions_flagged:,} ({champion_flag_pct}%)")

    # 6. Disentangled Classification Matrix
    # We assign every row into 4 mutually exclusive categories:
    # 1. 'PHYSICAL_DATA_ERROR': Severe measurement/recording flaw
    # 2. 'CHAMPION_DEVICE': Verified exceptional performance (PCE >= 20%)
    # 3. 'RARE_NOVEL_FORMULATION': Unsupervised anomaly but physically sound
    # 4. 'NOMINAL': Standard in-distribution cell
    
    primary_anomaly_flag = (iso_preds == -1) | (ae_preds == -1)
    
    categories = []
    for i in range(n_total):
        if is_physical_error.iloc[i]:
            categories.append("PHYSICAL_DATA_ERROR")
        elif is_champion.iloc[i]:
            categories.append("CHAMPION_DEVICE")
        elif primary_anomaly_flag[i]:
            categories.append("RARE_NOVEL_FORMULATION")
        else:
            categories.append("NOMINAL")

    df_tax = df[[
        "Cell_architecture",
        "Perovskite_composition_short_form",
        "ETL_stack_sequence",
        "HTL_stack_sequence",
        "Perovskite_deposition_thermal_annealing_temperature",
        "Perovskite_deposition_thermal_annealing_time",
        TARGET_PCE,
        TARGET_VOC,
        TARGET_JSC,
        TARGET_FF
    ]].copy()
    df_tax["physics_calculated_pce"] = pce_calc.round(3)
    df_tax["physics_mismatch"] = physics_diff.round(3)
    df_tax["isolation_forest_score"] = iso_scores.round(4)
    df_tax["autoencoder_recon_error"] = recon_error.round(4)
    df_tax["category"] = categories

    cat_counts = pd.Series(categories).value_counts().to_dict()
    print("\nFinal Taxonomy Distribution across 42,443 records:")
    for cat, count in cat_counts.items():
        print(f"  {cat:25s}: {count:,} ({count/n_total*100:.2f}%)")

    # 7. Save Artifacts
    # Save Champions Table (Top 100 highest PCE verified champions)
    champions_df = df_tax[df_tax["category"] == "CHAMPION_DEVICE"].sort_values(TARGET_PCE, ascending=False).head(100)
    champions_path = ARTIFACTS_DIR / "champion_cells.csv"
    champions_df.to_csv(champions_path, index=False)
    print(f"\nSaved top champion cells to: {champions_path}")

    # Save Data Errors Table (Top 100 worst discrepancies)
    errors_df = df_tax[df_tax["category"] == "PHYSICAL_DATA_ERROR"].sort_values("physics_mismatch", ascending=False).head(100)
    errors_path = ARTIFACTS_DIR / "data_errors.csv"
    errors_df.to_csv(errors_path, index=False)
    print(f"Saved severe data errors sample to: {errors_path}")

    # Save detector metrics and model
    summary = {
        "total_records_audited": n_total,
        "detector_comparisons": detector_metrics,
        "taxonomy_breakdown": cat_counts,
        "champion_count": int(cat_counts.get("CHAMPION_DEVICE", 0)),
        "error_count": int(cat_counts.get("PHYSICAL_DATA_ERROR", 0)),
        "rare_formulation_count": int(cat_counts.get("RARE_NOVEL_FORMULATION", 0)),
        "nominal_count": int(cat_counts.get("NOMINAL", 0))
    }
    (ARTIFACTS_DIR / "anomaly_metrics.json").write_text(json.dumps(summary, indent=2))

    # Serialize detector pipeline
    detector_artifact = {
        "preprocessor": preprocessor,
        "isolation_forest": iso,
        "pca": pca,
        "autoencoder": autoencoder,
        "recon_threshold": float(recon_threshold)
    }
    joblib.dump(detector_artifact, ARTIFACTS_DIR / "anomaly_detector.joblib")
    print(f"Saved anomaly detector model to: {ARTIFACTS_DIR / 'anomaly_detector.joblib'}")

    return summary

if __name__ == "__main__":
    run_workstream_b()
