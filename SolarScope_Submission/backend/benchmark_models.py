import sys
import time
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "Solar Cell data set.csv"
TARGET = "JV_default_PCE"
LEAKAGE_COLUMNS = ["JV_default_PCE", "JV_default_Voc", "JV_default_Jsc", "JV_default_FF", "JV_measured"]

METALS = ['Pb', 'Sn', 'Bi', 'Sb', 'Ge', 'Cu', 'Ag', 'In', 'Mn', 'Zn', 'Fe', 'Ti', 'Eu', 'Co', 'Sr', 'Ba']
A_CATIONS = ['(5-AVA)', '(PEA)', 'PEA', 'BA', 'GU', 'Cs', 'Rb', 'K', 'Na', 'FA', 'MA', 'Ag', 'DMA', 'EDA', 'GA', 'HA', 'OA', 'PA', 'CA']
HALIDES = ['I', 'Br', 'Cl', 'F', '(SCN)', 'SCN', 'BF4', 'PF6']

def clean_num(val):
    if pd.isna(val) or val is None or val == '' or str(val).strip().lower() == 'unknown':
        return np.nan
    s = str(val).strip()
    if '>>' in s:
        parts = s.split('>>')
        for p in reversed(parts):
            p = p.strip()
            try:
                return float(p)
            except ValueError:
                continue
    if ';' in s:
        nums = []
        for p in s.split(';'):
            try:
                nums.append(float(p.strip()))
            except ValueError:
                pass
        if nums:
            return max(nums)
    if '|' in s:
        nums = []
        for p in s.split('|'):
            try:
                nums.append(float(p.strip()))
            except ValueError:
                pass
        if nums:
            return max(nums)
    try:
        return float(s)
    except ValueError:
        return np.nan

def parse_formula(val):
    if not isinstance(val, str) or not val.strip():
        return {
            'comp_valid': 0.0,
            'comp_normalized': 'unknown',
            'comp_has_MA': 0.0,
            'comp_has_FA': 0.0,
            'comp_has_Cs': 0.0,
            'comp_has_Rb': 0.0,
            'comp_has_Pb': 0.0,
            'comp_has_Sn': 0.0,
            'comp_has_Bi': 0.0,
            'comp_has_I': 0.0,
            'comp_has_Br': 0.0,
            'comp_has_Cl': 0.0,
            'comp_is_lead_free': 0.0,
            'comp_is_mixed_cation': 0.0,
            'comp_is_mixed_halide': 0.0,
        }
    s = val.strip()
    norm = re.sub(r'(?<=[A-Za-z\)])\d+(\.\d+)?$', '', s)
    found_metal = None
    metal_idx = -1
    for m in METALS:
        idx = norm.rfind(m)
        if idx > 0 and (found_metal is None or idx > metal_idx):
            metal_idx = idx
            found_metal = m
            
    if not found_metal or metal_idx <= 0:
        return {
            'comp_valid': 0.0,
            'comp_normalized': norm,
            'comp_has_MA': 0.0,
            'comp_has_FA': 0.0,
            'comp_has_Cs': 0.0,
            'comp_has_Rb': 0.0,
            'comp_has_Pb': 0.0,
            'comp_has_Sn': 0.0,
            'comp_has_Bi': 0.0,
            'comp_has_I': 0.0,
            'comp_has_Br': 0.0,
            'comp_has_Cl': 0.0,
            'comp_is_lead_free': 0.0,
            'comp_is_mixed_cation': 0.0,
            'comp_is_mixed_halide': 0.0,
        }
        
    a_part = norm[:metal_idx]
    x_part = norm[metal_idx + len(found_metal):]
    
    a_ions = [a for a in A_CATIONS if a in a_part]
    x_ions = [x for x in HALIDES if x in x_part]
    
    return {
        'comp_valid': 1.0,
        'comp_normalized': norm,
        'comp_has_MA': 1.0 if 'MA' in a_ions else 0.0,
        'comp_has_FA': 1.0 if 'FA' in a_ions else 0.0,
        'comp_has_Cs': 1.0 if 'Cs' in a_ions else 0.0,
        'comp_has_Rb': 1.0 if 'Rb' in a_ions else 0.0,
        'comp_has_Pb': 1.0 if found_metal == 'Pb' else 0.0,
        'comp_has_Sn': 1.0 if found_metal == 'Sn' else 0.0,
        'comp_has_Bi': 1.0 if found_metal == 'Bi' else 0.0,
        'comp_has_I': 1.0 if 'I' in x_ions else 0.0,
        'comp_has_Br': 1.0 if 'Br' in x_ions else 0.0,
        'comp_has_Cl': 1.0 if 'Cl' in x_ions else 0.0,
        'comp_is_lead_free': 1.0 if found_metal != 'Pb' else 0.0,
        'comp_is_mixed_cation': 1.0 if len(a_ions) > 1 else 0.0,
        'comp_is_mixed_halide': 1.0 if len(x_ions) > 1 else 0.0,
    }

class SolarFeatureTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        
        # Parse chemical composition
        if 'Perovskite_composition_short_form' in X_df.columns:
            comp_dicts = X_df['Perovskite_composition_short_form'].apply(parse_formula).tolist()
            comp_df = pd.DataFrame(comp_dicts, index=X_df.index)
            for c in comp_df.columns:
                X_df[c] = comp_df[c]
                
        # Clean numeric features
        num_clean_cols = [
            'Perovskite_deposition_thermal_annealing_temperature',
            'Perovskite_deposition_thermal_annealing_time',
            'Perovskite_thickness',
            'Backcontact_thickness_list'
        ]
        for col in num_clean_cols:
            if col in X_df.columns:
                X_df[col] = X_df[col].apply(clean_num)
                if col == 'Perovskite_thickness':
                    X_df[col] = X_df[col].apply(lambda v: v if (pd.isna(v) or (0 < v <= 50000)) else np.nan)
                elif col == 'Perovskite_deposition_thermal_annealing_temperature':
                    X_df[col] = X_df[col].apply(lambda v: v if (pd.isna(v) or (0 <= v <= 1200)) else np.nan)
                elif col == 'Perovskite_deposition_thermal_annealing_time':
                    X_df[col] = X_df[col].apply(lambda v: v if (pd.isna(v) or (0 <= v <= 20000)) else np.nan)
                    
        # Booleans to numeric float
        bool_cols = [
            'Encapsulation',
            'Perovskite_deposition_quenching_induced_crystallisation'
        ]
        for col in bool_cols:
            if col in X_df.columns:
                X_df[col] = X_df[col].apply(lambda v: 1.0 if (v is True or str(v).lower() in ['true', '1', 'on']) else 0.0 if (v is False or str(v).lower() in ['false', '0']) else np.nan)

        return X_df

def main():
    print(f"Loading {CSV_PATH}...", flush=True)
    df = pd.read_csv(CSV_PATH, low_memory=False)
    before = len(df)
    valid = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= 30)].copy()
    print(f"Dataset: {before} rows -> {len(valid)} valid rows after PCE filtering (>0 and <=30)", flush=True)
    
    y = valid[TARGET].values
    X = valid.drop(columns=[c for c in LEAKAGE_COLUMNS if c in valid.columns])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Split: 80% train ({len(X_train)}), 20% test ({len(X_test)})", flush=True)
    
    # Preprocessor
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
    
    print(f"Features: {len(num_cols)} numeric/indicator, {len(cat_cols)} categorical", flush=True)
    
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
    t0 = time.time()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print(f"Preprocessed train matrix: {X_train_proc.shape} (CSR sparse) in {time.time()-t0:.2f}s", flush=True)
    
    models = {
        "Dummy (Mean Baseline)": DummyRegressor(strategy="mean"),
        "Ridge (L2 Linear)": Ridge(alpha=10.0),
        "XGBoost (Default Depth=6)": XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=42, n_jobs=-1
        ),
        "XGBoost (Tuned Depth=8)": XGBRegressor(
            n_estimators=400, max_depth=8, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", random_state=42, n_jobs=-1
        ),
        "Random Forest (100 Trees)": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, max_depth=25,
            random_state=42, n_jobs=-1
        )
    }
    
    results = {}
    print("\nEvaluating candidate models...", flush=True)
    for name, model in models.items():
        t_start = time.time()
        print(f"--> Training {name}...", end=" ", flush=True)
        model.fit(X_train_proc, y_train)
        fit_time = time.time() - t_start
        
        preds = model.predict(X_test_proc)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        
        results[name] = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "Fit_Time_sec": round(fit_time, 2)
        }
        print(f"Done in {fit_time:.1f}s | Test MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}", flush=True)
        
    print("\nSummary Results Table:")
    res_df = pd.DataFrame(results).T
    print(res_df.to_string())
    
    # Save results to json
    (ROOT / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved benchmark_results.json successfully.", flush=True)

if __name__ == "__main__":
    main()
