"""
Workstream D: Multi-Output Prediction
Trains and compares independent single-target regressors vs multi-output models predicting
Voc, Jsc, FF, and PCE simultaneously, evaluating target covariance and physics consistency.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from xgboost import XGBRegressor

from research.common.data_loader import (
    get_multioutput_dataset,
    get_train_test_split,
    build_default_preprocessor,
    RANDOM_SEED,
    TARGET_PCE,
    TARGET_VOC,
    TARGET_JSC,
    TARGET_FF,
    ALL_JV_TARGETS
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_predictions(y_true: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Evaluates MAE, RMSE, R2 per target and overall physics discrepancy."""
    res = {}
    col_names = ALL_JV_TARGETS
    for i, col in enumerate(col_names):
        true_col = y_true.iloc[:, i].values
        pred_col = y_pred[:, i]
        res[col] = {
            "MAE": round(float(mean_absolute_error(true_col, pred_col)), 4),
            "RMSE": round(float(root_mean_squared_error(true_col, pred_col)), 4),
            "R2": round(float(r2_score(true_col, pred_col)), 4)
        }

    # Mean R2 across the 4 targets
    res["mean_R2"] = round(float(np.mean([res[c]["R2"] for c in col_names])), 4)

    # Physics consistency check: Direct predicted PCE vs (Voc * Jsc * FF)
    # y_pred indices: 0: PCE, 1: Voc, 2: Jsc, 3: FF (or order in ALL_JV_TARGETS)
    pce_pred = y_pred[:, col_names.index(TARGET_PCE)]
    voc_pred = y_pred[:, col_names.index(TARGET_VOC)]
    jsc_pred = y_pred[:, col_names.index(TARGET_JSC)]
    ff_pred = y_pred[:, col_names.index(TARGET_FF)]

    calc_pce_pred = voc_pred * jsc_pred * ff_pred
    physics_diff = np.abs(pce_pred - calc_pce_pred)

    res["physics_consistency"] = {
        "median_mismatch": round(float(np.median(physics_diff)), 4),
        "p90_mismatch": round(float(np.percentile(physics_diff, 90)), 4),
        "pct_within_0_5_pce": round(float(np.mean(physics_diff <= 0.5) * 100), 2),
        "pct_within_1_0_pce": round(float(np.mean(physics_diff <= 1.0) * 100), 2)
    }

    return res

def run_workstream_d():
    print("=" * 60)
    print("WORKSTREAM D: Multi-Output Prediction (Voc, Jsc, FF, PCE)")
    print("=" * 60)

    # 1. Load multi-target clean dataset
    X, Y = get_multioutput_dataset(filter_non_physical=True)
    print(f"Loaded multi-output dataset: {len(X):,} rows with all 4 JV targets present.")
    print("Target columns:", list(Y.columns))

    # 2. Train/Test Split (80/20, seed=42)
    X_train, X_test, Y_train, Y_test = get_train_test_split(X, Y)
    print(f"Train set: {len(X_train):,} | Test set: {len(X_test):,}")

    # Build common preprocessor
    preprocessor = build_default_preprocessor(X_train, scale_numeric=False, categorical_min_frequency=5)

    results = {}

    # --- ARCHITECTURE 1: Multi-Output Random Forest ---
    print("\n1. Training Multi-Output Random Forest (native joint multi-target)...")
    rf_multi = RandomForestRegressor(
        n_estimators=150, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
    )
    pipe_rf_multi = Pipeline([
        ("preprocessor", preprocessor),
        ("model", rf_multi)
    ])
    pipe_rf_multi.fit(X_train, Y_train)
    preds_rf_multi = pipe_rf_multi.predict(X_test)
    results["Multi-Output Random Forest"] = evaluate_predictions(Y_test, preds_rf_multi)
    print("  Results:", results["Multi-Output Random Forest"])

    # --- ARCHITECTURE 2: Independent Random Forests (4 models) ---
    print("\n2. Training Independent Random Forests (4 separate models)...")
    preds_rf_indep = np.zeros((len(X_test), len(ALL_JV_TARGETS)))
    for i, col in enumerate(ALL_JV_TARGETS):
        print(f"   Fitting RF for {col}...")
        rf_single = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
        )
        pipe_single = Pipeline([
            ("preprocessor", preprocessor),
            ("model", rf_single)
        ])
        pipe_single.fit(X_train, Y_train[col])
        preds_rf_indep[:, i] = pipe_single.predict(X_test)

    results["Independent Random Forests"] = evaluate_predictions(Y_test, preds_rf_indep)
    print("  Results:", results["Independent Random Forests"])

    # --- ARCHITECTURE 3: Multi-Output XGBoost ---
    print("\n3. Training Multi-Output XGBoost...")
    xgb_base = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_SEED, n_jobs=-1
    )
    xgb_multi = MultiOutputRegressor(xgb_base)
    pipe_xgb_multi = Pipeline([
        ("preprocessor", preprocessor),
        ("model", xgb_multi)
    ])
    pipe_xgb_multi.fit(X_train, Y_train)
    preds_xgb_multi = pipe_xgb_multi.predict(X_test)
    results["Multi-Output XGBoost"] = evaluate_predictions(Y_test, preds_xgb_multi)
    print("  Results:", results["Multi-Output XGBoost"])

    # --- SUMMARY TABLE ---
    print("\n" + "=" * 95)
    print(f"{'Model Architecture':<32} | {'Voc R2':<8} | {'Jsc R2':<8} | {'FF R2':<8} | {'PCE R2':<8} | {'Physics Match %':<15}")
    print("-" * 95)
    for model_name, res in results.items():
        voc_r2 = res[TARGET_VOC]["R2"]
        jsc_r2 = res[TARGET_JSC]["R2"]
        ff_r2 = res[TARGET_FF]["R2"]
        pce_r2 = res[TARGET_PCE]["R2"]
        phys_pct = res["physics_consistency"]["pct_within_0_5_pce"]
        print(f"{model_name:<32} | {voc_r2:<8.3f} | {jsc_r2:<8.3f} | {ff_r2:<8.3f} | {pce_r2:<8.3f} | {phys_pct:<15.1f}%")
    print("=" * 95)

    # 4. Save Artifacts
    payload = {
        "targets": ALL_JV_TARGETS,
        "n_samples": len(X),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "evaluations": results
    }
    out_json = ARTIFACTS_DIR / "multioutput_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved multioutput metrics to: {out_json}")

    # Serialize Multi-Output RF pipeline (best joint performer)
    joblib.dump({
        "pipeline": pipe_rf_multi,
        "target_names": ALL_JV_TARGETS,
        "input_columns": X.columns.tolist(),
        "metrics": results["Multi-Output Random Forest"]
    }, ARTIFACTS_DIR / "multioutput_rf.joblib")
    print(f"Saved Multi-Output RF artifact to: {ARTIFACTS_DIR / 'multioutput_rf.joblib'}")

    return payload

if __name__ == "__main__":
    run_workstream_d()
