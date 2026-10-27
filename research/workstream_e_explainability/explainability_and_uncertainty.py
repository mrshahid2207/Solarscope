"""
Workstream E: Explainable AI & Uncertainty-Aware Prediction
Implements:
1. Global and Local Feature Attribution (tree path decomposition & permutation importance)
2. Inductive Split Conformal Prediction for distribution-free calibrated prediction intervals
3. Out-of-Distribution (OOD) Scoring & Detection
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from research.common.data_loader import (
    get_performance_dataset,
    get_train_test_split,
    build_default_preprocessor,
    RANDOM_SEED,
    TARGET_PCE,
    PHYSICAL_BOUNDS
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class ConformalPCEPredictor:
    """
    Inductive Split Conformal Regressor providing finite-sample valid prediction intervals.
    Guarantees P(y in [lower, upper]) >= 1 - alpha under exchangeability.
    """
    def __init__(self, base_pipeline: Pipeline, confidence_levels: List[float] = [0.90, 0.95]):
        self.base_pipeline = base_pipeline
        self.confidence_levels = confidence_levels
        self.quantiles: Dict[float, float] = {}
        self.cal_residuals: Optional[np.ndarray] = None

    def calibrate(self, X_cal: pd.DataFrame, y_cal: pd.Series):
        """Calibrate on held-out calibration split."""
        preds = self.base_pipeline.predict(X_cal)
        residuals = np.abs(np.asarray(y_cal) - preds)
        self.cal_residuals = residuals
        n = len(residuals)

        for conf in self.confidence_levels:
            alpha = 1.0 - conf
            # Conformal quantile index: ceil((n + 1) * (1 - alpha)) / n
            k = int(np.ceil((n + 1) * conf))
            k = min(n, max(1, k))
            # Empirical sorted quantile
            sorted_res = np.sort(residuals)
            q_val = float(sorted_res[k - 1])
            self.quantiles[conf] = q_val

        return self.quantiles

    def predict_interval(self, X: pd.DataFrame, conf: float = 0.90) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns point_prediction, lower_bound, upper_bound clamped to physical limits."""
        point_pred = self.base_pipeline.predict(X)
        q = self.quantiles.get(conf, self.quantiles[0.90])
        
        lower = np.clip(point_pred - q, 0.0, PHYSICAL_BOUNDS["PCE_MAX"])
        upper = np.clip(point_pred + q, 0.0, PHYSICAL_BOUNDS["PCE_MAX"])
        return point_pred, lower, upper


class TreeExplainer:
    """
    Exact local additive feature attribution for tree ensembles (Saabas path attribution).
    Decomposes y_hat(x) = E[y] + sum(phi_j(x)).
    """
    def __init__(self, rf_model: RandomForestRegressor, feature_names: List[str]):
        self.rf = rf_model
        self.feature_names = feature_names
        # Compute baseline prediction (root node value of forest)
        self.expected_value = float(np.mean([t.tree_.value[0][0][0] for t in self.rf.estimators_]))

    def explain_instance(self, x_proc: np.ndarray, top_n: int = 8) -> Dict[str, Any]:
        """
        Decomposes the prediction for a single processed sample into per-feature contributions.
        x_proc must be 1D array of length equal to number of preprocessed features.
        """
        if x_proc.ndim == 1:
            x_proc = x_proc.reshape(1, -1)

        contributions = np.zeros(len(self.feature_names), dtype=np.float64)

        for tree in self.rf.estimators_:
            t = tree.tree_
            node = 0
            while t.children_left[node] != t.children_right[node]:  # not a leaf
                feat = t.feature[node]
                thresh = t.threshold[node]
                curr_val = t.value[node][0][0]
                
                if x_proc[0, feat] <= thresh:
                    next_node = t.children_left[node]
                else:
                    next_node = t.children_right[node]
                
                next_val = t.value[next_node][0][0]
                contributions[feat] += (next_val - curr_val)
                node = next_node

        contributions /= len(self.rf.estimators_)
        predicted_val = self.expected_value + np.sum(contributions)

        # Sort contributions
        sorted_indices = np.argsort(np.abs(contributions))[::-1]
        
        factors = []
        for idx in sorted_indices[:top_n]:
            if abs(contributions[idx]) > 1e-4:
                factors.append({
                    "feature": self.feature_names[idx].replace("numeric__", "").replace("categorical__", ""),
                    "impact": round(float(contributions[idx]), 4),
                    "direction": "positive" if contributions[idx] > 0 else "negative"
                })

        return {
            "baseline_mean_pce": round(self.expected_value, 3),
            "predicted_pce": round(float(predicted_val), 3),
            "top_contributions": factors
        }


class OODDetector:
    """
    Out-of-Distribution Detector combining Isolation Forest score,
    PCA reconstruction residual, and domain boundary checking.
    """
    def __init__(self, isolation_forest: IsolationForest, pca: PCA, domain_bounds: Dict[str, Tuple[float, float]]):
        self.iso = isolation_forest
        self.pca = pca
        self.bounds = domain_bounds
        self.recon_threshold = 0.0

    def fit_threshold(self, X_proc: np.ndarray, percentile: float = 95.0):
        # PCA reconstruction error on in-distribution data
        X_pca = self.pca.transform(X_proc)
        X_recon = self.pca.inverse_transform(X_pca)
        errors = np.mean((X_proc - X_recon) ** 2, axis=1)
        self.recon_threshold = float(np.percentile(errors, percentile))

    def evaluate_sample(self, raw_row: Dict[str, Any], x_proc: np.ndarray) -> Dict[str, Any]:
        """Evaluates OOD risk for a given query row."""
        reasons = []
        risk_score = 0.0

        # 1. Physical Domain Bounds Checks
        temp = raw_row.get("Perovskite_deposition_thermal_annealing_temperature")
        if temp is not None:
            try:
                t_val = float(temp)
                if t_val < 30.0 or t_val > 350.0:
                    reasons.append(f"Annealing temperature ({t_val}°C) outside typical laboratory support (30-350°C)")
                    risk_score += 0.35
            except (ValueError, TypeError):
                pass

        time_val = raw_row.get("Perovskite_deposition_thermal_annealing_time")
        if time_val is not None:
            try:
                tm_val = float(time_val)
                if tm_val < 1.0 or tm_val > 600.0:
                    reasons.append(f"Annealing duration ({tm_val} min) unusual for perovskite processing (1-600 min)")
                    risk_score += 0.25
            except (ValueError, TypeError):
                pass

        thick = raw_row.get("Perovskite_thickness")
        if thick is not None:
            try:
                th_val = float(thick)
                if th_val < 50.0 or th_val > 2500.0:
                    reasons.append(f"Perovskite thickness ({th_val} nm) outside standard thin-film regime (50-2500 nm)")
                    risk_score += 0.25
            except (ValueError, TypeError):
                pass

        # 2. Isolation Forest Outlier Score
        if x_proc.ndim == 1:
            x_proc = x_proc.reshape(1, -1)

        iso_score = float(-self.iso.score_samples(x_proc)[0])  # ~0.35 to 0.70+
        iso_risk = np.clip((iso_score - 0.45) / 0.25, 0.0, 1.0)
        risk_score += 0.4 * iso_risk
        if iso_score > 0.62:
            reasons.append("Multi-dimensional feature profile lies in an extremely sparse or unseen region of the feature space")

        # 3. PCA Reconstruction Error
        x_pca = self.pca.transform(x_proc)
        x_recon = self.pca.inverse_transform(x_pca)
        recon_err = float(np.mean((x_proc - x_recon) ** 2))
        if self.recon_threshold > 0 and recon_err > self.recon_threshold:
            risk_score += 0.2
            reasons.append("Feature subspace correlation structure deviates from trained material configurations")

        total_risk = round(float(np.clip(risk_score, 0.0, 1.0)), 3)
        is_ood = total_risk >= 0.50

        return {
            "ood_risk_score": total_risk,
            "is_ood": is_ood,
            "isolation_score": round(iso_score, 4),
            "reasons": reasons if reasons else ["Sample is well within standard training distribution."]
        }


def run_workstream_e():
    print("=" * 60)
    print("WORKSTREAM E: Explainable AI & Calibrated Uncertainty")
    print("=" * 60)

    # 1. Load data
    X, y = get_performance_dataset(filter_non_physical=True)
    print(f"Loaded clean dataset: {len(X):,} samples.")

    # 2. Split into Train (70%), Calibration (10%), Test (20%)
    X_train_full, X_test, y_train_full, y_test = get_train_test_split(X, y, test_size=0.20, random_state=RANDOM_SEED)
    X_train, X_cal, y_train, y_cal = get_train_test_split(X_train_full, y_train_full, test_size=0.125, random_state=RANDOM_SEED)

    print(f"Data partitioning: Train={len(X_train):,}, Calibration={len(X_cal):,}, Test={len(X_test):,}")

    # 3. Preprocessor & Base Random Forest Pipeline
    preprocessor = build_default_preprocessor(X_train, scale_numeric=False, categorical_min_frequency=5)
    
    print("\nFitting Random Forest Model for Attribution & Conformal Calibration...")
    rf_model = RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1)
    
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", rf_model)
    ])
    pipe.fit(X_train, y_train)

    # Feature names
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out().tolist()

    # 4. Inductive Split Conformal Prediction
    print("\nCalibrating Inductive Split Conformal Prediction...")
    conformal = ConformalPCEPredictor(pipe, confidence_levels=[0.90, 0.95])
    cal_quantiles = conformal.calibrate(X_cal, y_cal)
    print(f"Calibration Quantiles: 90% Bound = +/-{cal_quantiles[0.90]:.3f}% PCE | 95% Bound = +/-{cal_quantiles[0.95]:.3f}% PCE")

    # Evaluate on held-out test split
    preds_test, lower_90, upper_90 = conformal.predict_interval(X_test, conf=0.90)
    _, lower_95, upper_95 = conformal.predict_interval(X_test, conf=0.95)

    cov_90 = float(np.mean((y_test >= lower_90) & (y_test <= upper_90)) * 100)
    cov_95 = float(np.mean((y_test >= lower_95) & (y_test <= upper_95)) * 100)
    avg_width_90 = float(np.mean(upper_90 - lower_90))
    avg_width_95 = float(np.mean(upper_95 - lower_95))

    mae = float(mean_absolute_error(y_test, preds_test))
    rmse = float(root_mean_squared_error(y_test, preds_test))
    r2 = float(r2_score(y_test, preds_test))

    print(f"\nTest Set Conformal Evaluation:")
    print(f"  Test Accuracy: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")
    print(f"  90% Interval: Empirical Coverage = {cov_90:.2f}% (Target: >=90.0%) | Avg Width = {avg_width_90:.2f}% PCE")
    print(f"  95% Interval: Empirical Coverage = {cov_95:.2f}% (Target: >=95.0%) | Avg Width = {avg_width_95:.2f}% PCE")

    # 5. Tree Explainer for Local Attribution
    print("\nInitializing Tree Attribution Explainer...")
    explainer = TreeExplainer(pipe.named_steps["model"], feature_names)

    # Transform test sample and demonstrate local attribution
    sample_df = X_test.iloc[0:1]
    sample_proc = pipe.named_steps["preprocessor"].transform(sample_df)
    if hasattr(sample_proc, "toarray"):
        sample_proc = sample_proc.toarray()
    
    local_exp = explainer.explain_instance(sample_proc[0], top_n=6)
    print(f"\nSample Prediction Local Explanation (Actual PCE={y_test.iloc[0]:.2f}%):")
    print(f"  Baseline Dataset Mean PCE: {local_exp['baseline_mean_pce']}%")
    print(f"  Sample Predicted PCE:      {local_exp['predicted_pce']}%")
    print("  Key Contributing Factors:")
    for f in local_exp["top_contributions"]:
        sign = "+" if f["impact"] > 0 else ""
        print(f"    - {f['feature']:<35s}: {sign}{f['impact']:.3f}% ({f['direction']})")

    # 6. Out-of-Distribution (OOD) Detector Training
    print("\nTraining Out-of-Distribution Detector (Isolation Forest & PCA Subspace)...")
    # Process training data into sparse/dense array
    X_train_proc = pipe.named_steps["preprocessor"].transform(X_train)
    if hasattr(X_train_proc, "toarray"):
        X_train_proc = X_train_proc.toarray()

    iso_forest = IsolationForest(n_estimators=150, contamination=0.05, random_state=RANDOM_SEED, n_jobs=-1)
    iso_forest.fit(X_train_proc)

    pca = PCA(n_components=min(25, X_train_proc.shape[1]), random_state=RANDOM_SEED)
    pca.fit(X_train_proc)

    ood = OODDetector(
        isolation_forest=iso_forest,
        pca=pca,
        domain_bounds={
            "temp": (30.0, 350.0),
            "time": (1.0, 600.0),
            "thickness": (50.0, 2500.0)
        }
    )
    ood.fit_threshold(X_train_proc, percentile=95.0)

    # Test OOD on nominal sample vs extreme exotic sample
    nominal_check = ood.evaluate_sample(sample_df.iloc[0].to_dict(), sample_proc[0])
    print(f"\nOOD Evaluation on Nominal In-Distribution Sample:")
    print(f"  OOD Risk Score: {nominal_check['ood_risk_score']} | Flagged OOD: {nominal_check['is_ood']}")

    exotic_sample = sample_df.iloc[0].to_dict()
    exotic_sample["Perovskite_deposition_thermal_annealing_temperature"] = 750.0  # extreme temp
    exotic_sample["Perovskite_thickness"] = 10000.0  # huge thickness
    exotic_check = ood.evaluate_sample(exotic_sample, sample_proc[0])
    print(f"\nOOD Evaluation on Extreme Out-of-Distribution Sample:")
    print(f"  OOD Risk Score: {exotic_check['ood_risk_score']} | Flagged OOD: {exotic_check['is_ood']}")
    print(f"  Reasons Detected: {exotic_check['reasons']}")

    # 7. Permutation Feature Importance Summary
    print("\nComputing Permutation Feature Importance on Test Split...")
    perm = permutation_importance(pipe, X_test.iloc[:800], y_test.iloc[:800], n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1)
    global_importance = {}
    sorted_idx = np.argsort(perm.importances_mean)[::-1][:15]
    for idx in sorted_idx:
        col = X_test.columns[idx]
        global_importance[col] = {
            "mean_decrease_r2": round(float(perm.importances_mean[idx]), 5),
            "std": round(float(perm.importances_std[idx]), 5)
        }

    # 8. Save Artifacts
    metrics_summary = {
        "model": "Random Forest Conformal Regressor",
        "train_samples": len(X_train),
        "calibration_samples": len(X_cal),
        "test_samples": len(X_test),
        "test_metrics": {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        },
        "conformal_calibration": {
            "cal_size": len(X_cal),
            "q_90": round(cal_quantiles[0.90], 4),
            "q_95": round(cal_quantiles[0.95], 4),
            "empirical_coverage_90_pct": round(cov_90, 2),
            "empirical_coverage_95_pct": round(cov_95, 2),
            "average_width_90": round(avg_width_90, 3),
            "average_width_95": round(avg_width_95, 3)
        },
        "global_permutation_importance_top15": global_importance
    }

    out_metrics = ARTIFACTS_DIR / "explainability_metrics.json"
    out_metrics.write_text(json.dumps(metrics_summary, indent=2))
    print(f"\nSaved explainability & uncertainty metrics to: {out_metrics}")

    # Serialize complete bundle
    bundle = {
        "pipeline": pipe,
        "feature_names": feature_names,
        "conformal_predictor": conformal,
        "tree_explainer": explainer,
        "ood_detector": ood,
        "quantiles": cal_quantiles,
        "input_columns": X.columns.tolist()
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "explainability_uncertainty_bundle.joblib")
    print(f"Saved complete research model bundle to: {ARTIFACTS_DIR / 'explainability_uncertainty_bundle.joblib'}")

    return metrics_summary


if __name__ == "__main__":
    run_workstream_e()
