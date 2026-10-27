import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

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
