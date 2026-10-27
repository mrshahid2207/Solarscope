"""
Shared Data Loading, Cleaning, and Preprocessing Module for SolarScope Research Workstreams.
Ensures consistency, reproducibility, target leakage prevention, and physics validation across all workstreams.
"""

from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = PROJECT_ROOT / "backend" / "Solar Cell data set.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.20

# Strict Target & Leakage Definitions
TARGET_PCE = "JV_default_PCE"
TARGET_VOC = "JV_default_Voc"
TARGET_JSC = "JV_default_Jsc"
TARGET_FF = "JV_default_FF"

ALL_JV_TARGETS = [TARGET_PCE, TARGET_VOC, TARGET_JSC, TARGET_FF]
LEAKAGE_COLUMNS = [
    "JV_default_PCE",
    "JV_default_Voc",
    "JV_default_Jsc",
    "JV_default_FF",
    "JV_measured"
]

# Physical plausibility limits for perovskite solar cells under AM1.5G (1-sun)
PHYSICAL_BOUNDS = {
    "PCE_MIN": 0.01,
    "PCE_MAX": 32.0,   # Theoretical Shockley-Queisser ~33% for single-junction
    "VOC_MIN": 0.05,
    "VOC_MAX": 2.2,    # Max bandgap-limited open-circuit voltage
    "JSC_MIN": 0.1,
    "JSC_MAX": 45.0,   # Max theoretical AM1.5G integrated current density
    "FF_MIN": 0.05,
    "FF_MAX": 0.95,    # Ideal diode fill factor upper limit
    "TEMP_MIN": 0.0,
    "TEMP_MAX": 600.0, # Annealing temperature in Celsius
    "TIME_MIN": 0.0,
    "TIME_MAX": 10000.0,# Annealing time in minutes
    "THICKNESS_MIN": 10.0,
    "THICKNESS_MAX": 5000.0, # Perovskite thickness in nm
    "BACKCONTACT_THICKNESS_MIN": 5.0,
    "BACKCONTACT_THICKNESS_MAX": 2000.0
}

def clean_numeric_series(series: pd.Series, val_min: Optional[float] = None, val_max: Optional[float] = None) -> pd.Series:
    """Robustly parse strings with text/commas to floats, masking out-of-range corruptions."""
    # Handle object/string cleaning
    s_clean = series.astype(str).str.strip().str.replace(",", "").str.replace("Unknown", "").str.replace("none", "")
    # If multiple values separated by ';' or '|', take the first numeric token
    s_first = s_clean.str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")[0]
    num = pd.to_numeric(s_first, errors="coerce")
    
    if val_min is not None:
        num = num.mask(num < val_min, np.nan)
    if val_max is not None:
        num = num.mask(num > val_max, np.nan)
    return num

def load_raw_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    path = csv_path or DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path, low_memory=False)
    return df

def clean_and_prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardized feature cleaning across workstreams:
    - Parses dirty numeric strings with physical sanity checks
    - Preserves categorical variables cleanly
    """
    df = df.copy()
    
    # 1. Temperature
    if "Perovskite_deposition_thermal_annealing_temperature" in df.columns:
        df["Perovskite_deposition_thermal_annealing_temperature"] = clean_numeric_series(
            df["Perovskite_deposition_thermal_annealing_temperature"],
            PHYSICAL_BOUNDS["TEMP_MIN"],
            PHYSICAL_BOUNDS["TEMP_MAX"]
        )

    # 2. Annealing Time
    if "Perovskite_deposition_thermal_annealing_time" in df.columns:
        df["Perovskite_deposition_thermal_annealing_time"] = clean_numeric_series(
            df["Perovskite_deposition_thermal_annealing_time"],
            PHYSICAL_BOUNDS["TIME_MIN"],
            PHYSICAL_BOUNDS["TIME_MAX"]
        )

    # 3. Perovskite Thickness
    if "Perovskite_thickness" in df.columns:
        df["Perovskite_thickness"] = clean_numeric_series(
            df["Perovskite_thickness"],
            PHYSICAL_BOUNDS["THICKNESS_MIN"],
            PHYSICAL_BOUNDS["THICKNESS_MAX"]
        )

    # 4. Backcontact Thickness
    if "Backcontact_thickness_list" in df.columns:
        df["Backcontact_thickness_list"] = clean_numeric_series(
            df["Backcontact_thickness_list"],
            PHYSICAL_BOUNDS["BACKCONTACT_THICKNESS_MIN"],
            PHYSICAL_BOUNDS["BACKCONTACT_THICKNESS_MAX"]
        )

    # 5. Generic numeric-like object column conversion (where >= 85% convert cleanly)
    for col in df.columns:
        if col not in LEAKAGE_COLUMNS and df[col].dtype == "object":
            as_num = pd.to_numeric(df[col], errors="coerce")
            nonmissing = df[col].notna().sum()
            if nonmissing > 0 and (as_num.notna().sum() / nonmissing) >= 0.85:
                df[col] = as_num

    return df

def get_performance_dataset(
    csv_path: Optional[Path] = None,
    filter_non_physical: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Returns clean feature matrix X and target y (PCE) with strict leakage exclusion.
    """
    df = load_raw_dataset(csv_path)
    df[TARGET_PCE] = pd.to_numeric(df[TARGET_PCE], errors="coerce")
    
    if filter_non_physical:
        mask = (
            df[TARGET_PCE].notna() &
            (df[TARGET_PCE] >= PHYSICAL_BOUNDS["PCE_MIN"]) &
            (df[TARGET_PCE] <= PHYSICAL_BOUNDS["PCE_MAX"])
        )
        df = df[mask].copy()
    else:
        df = df[df[TARGET_PCE].notna()].copy()

    y = df[TARGET_PCE]
    X_raw = df.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df.columns])
    X = clean_and_prepare_features(X_raw)
    return X, y

def get_multioutput_dataset(
    csv_path: Optional[Path] = None,
    filter_non_physical: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns clean feature matrix X and multi-target DataFrame Y (Voc, Jsc, FF, PCE).
    """
    df = load_raw_dataset(csv_path)
    for col in ALL_JV_TARGETS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if filter_non_physical:
        mask = (
            df[TARGET_PCE].between(PHYSICAL_BOUNDS["PCE_MIN"], PHYSICAL_BOUNDS["PCE_MAX"]) &
            df[TARGET_VOC].between(PHYSICAL_BOUNDS["VOC_MIN"], PHYSICAL_BOUNDS["VOC_MAX"]) &
            df[TARGET_JSC].between(PHYSICAL_BOUNDS["JSC_MIN"], PHYSICAL_BOUNDS["JSC_MAX"]) &
            df[TARGET_FF].between(PHYSICAL_BOUNDS["FF_MIN"], PHYSICAL_BOUNDS["FF_MAX"])
        )
        df = df[mask].copy()
    else:
        df = df.dropna(subset=ALL_JV_TARGETS).copy()

    Y = df[ALL_JV_TARGETS]
    X_raw = df.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df.columns])
    X = clean_and_prepare_features(X_raw)
    return X, Y

def get_train_test_split(
    X: pd.DataFrame,
    y: Any,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
):
    """Consistent 80/20 train/test split with seed 42."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def build_default_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = False,
    categorical_min_frequency: int = 5
) -> ColumnTransformer:
    """
    Builds a ColumnTransformer matching the feature types of X.
    Categorical min_frequency=5 avoids explosion of sparse single-occurrence categories.
    """
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=categorical_min_frequency))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])
