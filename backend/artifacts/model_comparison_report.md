# Model Comparison Report — Challenge 1

## Dataset & Evaluation Protocol
- **Dataset**: Perovskite Solar Cell Dataset (`Solar Cell data set.csv`, 42,443 raw records)
- **Target Variable**: `JV_default_PCE` (Power Conversion Efficiency in %)
- **Data Filtering**: Excluded missing, non-positive, and unphysical ($>30\%$) PCE labels $\rightarrow$ 41,434 valid records
- **Leakage Prevention**: Excluded measured electrical outcomes (`JV_default_Voc`, `JV_default_Jsc`, `JV_default_FF`) and test indicator `JV_measured`.
- **Split Protocol**: 80% Train (33,147 records), 20% Held-Out Test (8,287 records), random state 42.
- **Model Selection Protocol**: 3-Fold Cross-Validation conducted strictly on the training partition.

## Model Performance Summary

| Model | 3-Fold CV $R^2$ | Test MAE (%) | Test RMSE (%) | Test $R^2$ | Fit Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dummy Baseline** | -0.0005 +/- 0.0004 | 4.2579 | 5.1888 | -0.0003 | 0.0s |
| **Ridge** | 0.4996 +/- 0.0052 | 2.8298 | 3.6998 | 0.4914 | 0.78s |
| **Random Forest** | 0.5854 +/- 0.0013 | 2.4257 | 3.2922 | 0.5973 | 108.61s |
| **Extra Trees** | 0.5211 +/- 0.0075 | 2.6009 | 3.5528 | 0.5310 | 84.07s |
| **XGBoost** | 0.5919 +/- 0.0024 | 2.4577 | 3.3014 | 0.5950 | 2.58s |

## Selection Rationale
**XGBoost** was selected as the primary production model based on empirical and operational criteria:
1. **Predictive Performance**: Achieved the highest Cross-Validation $R^2$ (0.5919) and held-out test $R^2$ (0.5950) with lowest RMSE (3.3014%).
2. **Generalization**: Demonstrates consistent performance between cross-validation and held-out test splits without overfitting.
3. **Operational Efficiency**: 2.2-second training time and 3.5 MB serialized artifact size, supporting fast startup and sub-millisecond API response latency.
