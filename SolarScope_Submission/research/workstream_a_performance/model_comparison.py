"""
Workstream A: Performance Prediction
Mixed-type preprocessing, target quality filtering, fair model comparison, leakage verification, and feature importance.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

from research.common.data_loader import (
    get_performance_dataset,
    get_train_test_split,
    build_default_preprocessor,
    RANDOM_SEED,
    LEAKAGE_COLUMNS,
    TARGET_PCE
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def run_workstream_a():
    print("=" * 60)
    print("WORKSTREAM A: Performance Prediction Benchmark & Audit")
    print("=" * 60)

    # 1. Load clean data
    X, y = get_performance_dataset(filter_non_physical=True)
    print(f"Dataset loaded: {len(X):,} samples, {X.shape[1]} input features.")
    
    # 2. Verify Zero Target Leakage
    leaked = [col for col in LEAKAGE_COLUMNS if col in X.columns]
    if leaked:
        raise ValueError(f"LEAKAGE DETECTED! Columns found in X: {leaked}")
    print("Leakage Check PASSED: No JV outcome columns in feature matrix.")

    # 3. Train/Test Split (80/20, seed=42)
    X_train, X_test, y_train, y_test = get_train_test_split(X, y)
    print(f"Training split: {len(X_train):,} samples | Test split: {len(X_test):,} samples.")

    # 4. Define candidate models
    models = {
        "Random Forest (Baseline)": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost (Baseline)": XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost (Tuned)": XGBRegressor(
            n_estimators=600, max_depth=7, learning_rate=0.04,
            subsample=0.80, colsample_bytree=0.80, reg_lambda=2.0, min_child_weight=3,
            objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Ridge Regression (Linear Baseline)": Ridge(alpha=10.0, random_state=RANDOM_SEED)
    }

    # Preprocessor
    preprocessor = build_default_preprocessor(X_train, scale_numeric=False, categorical_min_frequency=5)

    benchmark_results = {}
    fitted_pipelines = {}

    for name, model in models.items():
        print(f"\nTraining candidate model: {name}...")
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        # Fit strictly on train split
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        # Predict on held-out test split
        preds = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        medae = float(median_absolute_error(y_test, preds))

        benchmark_results[name] = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "MedAE": round(medae, 4)
        }
        print(f"  -> Test Evaluation: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, MedAE={medae:.4f}")

    # Determine best model by R2
    best_model_name = max(benchmark_results.keys(), key=lambda k: benchmark_results[k]["R2"])
    print(f"\nBest Model: {best_model_name} (R2={benchmark_results[best_model_name]['R2']})")

    # 5. Feature Importance Analysis using best model
    best_pipe = fitted_pipelines[best_model_name]
    feature_names = best_pipe.named_steps["preprocessor"].get_feature_names_out()
    
    # Model-based importance if available
    model_imp = {}
    if hasattr(best_pipe.named_steps["model"], "feature_importances_"):
        raw_imp = best_pipe.named_steps["model"].feature_importances_
        sorted_idx = np.argsort(raw_imp)[::-1][:20]
        for idx in sorted_idx:
            clean_name = feature_names[idx].replace("numeric__", "").replace("categorical__", "")
            model_imp[clean_name] = round(float(raw_imp[idx]), 5)

    # Permutation importance on test set (sample of 1000 for efficiency)
    print("\nComputing Permutation Feature Importance on held-out test data...")
    test_sample_idx = np.random.RandomState(RANDOM_SEED).choice(len(X_test), size=min(1000, len(X_test)), replace=False)
    X_test_sub = X_test.iloc[test_sample_idx]
    y_test_sub = y_test.iloc[test_sample_idx]

    perm_res = permutation_importance(
        best_pipe, X_test_sub, y_test_sub, n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1
    )
    perm_imp = {}
    sorted_perm_idx = np.argsort(perm_res.importances_mean)[::-1][:15]
    for idx in sorted_perm_idx:
        col_name = X_test.columns[idx]
        perm_imp[col_name] = {
            "mean_decrease_r2": round(float(perm_res.importances_mean[idx]), 5),
            "std": round(float(perm_res.importances_std[idx]), 5)
        }
        print(f"  {col_name:45s}: {perm_res.importances_mean[idx]:.5f} +/- {perm_res.importances_std[idx]:.5f}")

    # 6. Save artifacts
    metrics_payload = {
        "target": TARGET_PCE,
        "total_clean_samples": len(X),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "features_count": X.shape[1],
        "benchmark": benchmark_results,
        "best_model": best_model_name,
        "model_feature_importance_top20": model_imp,
        "permutation_importance_top15": perm_imp
    }

    out_metrics = ARTIFACTS_DIR / "model_comparison_metrics.json"
    out_metrics.write_text(json.dumps(metrics_payload, indent=2))
    print(f"\nSaved benchmark metrics to: {out_metrics}")

    # Save best model pipeline
    out_model = ARTIFACTS_DIR / "best_model.joblib"
    joblib.dump({
        "pipeline": best_pipe,
        "model_name": best_model_name,
        "input_columns": X.columns.tolist(),
        "metrics": benchmark_results[best_model_name]
    }, out_model)
    print(f"Saved best model artifact to: {out_model}")

    return metrics_payload

if __name__ == "__main__":
    run_workstream_a()
