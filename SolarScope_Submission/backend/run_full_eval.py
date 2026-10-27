import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from backend.benchmark_models import (
    CSV_PATH, TARGET, LEAKAGE_COLUMNS,
    SolarFeatureTransformer, clean_num, parse_formula
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def evaluate_models():
    print("Loading data...", flush=True)
    df = pd.read_csv(CSV_PATH, low_memory=False)
    valid = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= 30)].copy()
    y = valid[TARGET].values
    X = valid.drop(columns=[c for c in LEAKAGE_COLUMNS if c in valid.columns])
    
    # 80/20 train/test split with fixed random seed
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessing
    feat_trans = SolarFeatureTransformer()
    X_train_ext = feat_trans.fit_transform(X_train)
    X_test_ext = feat_trans.transform(X_test)
    
    num_cols = [
        'Perovskite_deposition_thermal_annealing_temperature',
        'Perovskite_deposition_thermal_annealing_time',
        'Perovskite_thickness',
        'Backcontact_thickness_list',
        'Perovskite_deposition_number_of_deposition_steps',
        'Encapsulation',
        'Perovskite_deposition_quenching_induced_crystallisation',
        'comp_valid',
        'comp_has_MA',
        'comp_has_FA',
        'comp_has_Cs',
        'comp_has_Rb',
        'comp_has_Pb',
        'comp_has_Sn',
        'comp_has_Bi',
        'comp_has_I',
        'comp_has_Br',
        'comp_has_Cl',
        'comp_is_lead_free',
        'comp_is_mixed_cation',
        'comp_is_mixed_halide'
    ]
    num_cols = [c for c in num_cols if c in X_train_ext.columns]
    cat_cols = [c for c in X_train_ext.columns if c not in num_cols]
    
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=True))
    ])
    col_trans = ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols)
    ])
    
    preprocessor = Pipeline([
        ('feat_extract', feat_trans),
        ('col_trans', col_trans)
    ])
    
    print("Fitting preprocessor on training data...", flush=True)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    
    # Candidate models
    candidates = {
        "Dummy (Mean)": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=10.0),
        "Random Forest (100 Trees)": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, max_depth=25, random_state=42, n_jobs=-1
        ),
        "Extra Trees (100 Trees)": ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=2, max_depth=25, random_state=42, n_jobs=-1
        ),
        "XGBoost (Depth 6)": XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=42, n_jobs=-1
        ),
        "XGBoost (Depth 8)": XGBRegressor(
            n_estimators=400, max_depth=8, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=42, n_jobs=-1
        ),
        "XGBoost (Depth 10)": XGBRegressor(
            n_estimators=500, max_depth=10, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=42, n_jobs=-1
        ),
    }
    
    # 3-Fold Cross-Validation on TRAIN partition ONLY
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    cv_results = {}
    print("\n--- 3-FOLD CROSS-VALIDATION ON TRAINING PARTITION ---", flush=True)
    for name, model in candidates.items():
        r2_folds = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_proc)):
            m = model.__class__(**model.get_params())
            m.fit(X_train_proc[train_idx], y_train[train_idx])
            pred_val = m.predict(X_train_proc[val_idx])
            r2_folds.append(r2_score(y_train[val_idx], pred_val))
        mean_cv_r2 = float(np.mean(r2_folds))
        std_cv_r2 = float(np.std(r2_folds))
        cv_results[name] = {"CV_R2_mean": round(mean_cv_r2, 4), "CV_R2_std": round(std_cv_r2, 4)}
        print(f"{name:30s} | CV R2: {mean_cv_r2:.4f} +/- {std_cv_r2:.4f}", flush=True)
        
    # Held-Out Test Evaluation
    print("\n--- EVALUATION ON HELD-OUT TEST OBSERVATIONS ---", flush=True)
    test_results = {}
    fitted_models = {}
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_train_proc, y_train)
        fit_time = time.time() - t0
        preds = model.predict(X_test_proc)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        test_results[name] = {
            "CV_R2": f"{cv_results[name]['CV_R2_mean']:.4f} +/- {cv_results[name]['CV_R2_std']:.4f}",
            "Test_MAE": round(mae, 4),
            "Test_RMSE": round(rmse, 4),
            "Test_R2": round(r2, 4),
            "Fit_Time_s": round(fit_time, 2)
        }
        fitted_models[name] = model
        print(f"{name:30s} | Test MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f} | Time: {fit_time:.2f}s", flush=True)
        
    df_res = pd.DataFrame(test_results).T
    print("\nFINAL MODEL COMPARISON TABLE:")
    print(df_res.to_string())
    
    (ROOT / "model_comparison_results.json").write_text(json.dumps(test_results, indent=2))
    print("\nSaved model_comparison_results.json successfully.", flush=True)

if __name__ == "__main__":
    evaluate_models()
