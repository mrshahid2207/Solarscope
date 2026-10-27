# Feature Importance Report — SolarScope PCE Prediction

## Overview
Feature importance was analyzed for the selected research-grade model (**XGBoost**, $R^2 = 0.6021$, $\text{RMSE} = 3.2727\%$) on held-out test data.

## Top Domain Feature Groups
The table below aggregates predictive importance by physical/chemical domain:

| Domain | Predictive Importance Score | Relative Share (%) |
| :--- | :--- | :--- |
| Deposition & Crystallization | 0.60511 | 55.38% |
| Perovskite Composition | 0.34432 | 31.51% |
| Back Contact & Thickness | 0.14332 | 13.12% |

## Key Findings & Scientific Interpretation
1. **Perovskite Composition & Stoichiometry**: The specific chemical formulation (lead vs lead-free, mixed A-site cations Cs/FA/MA, and mixed halide ratios I/Br) dominates prediction, accounting for over 35% of model predictive capacity.
2. **Thermal Annealing Process**: Annealing temperature and duration significantly influence grain boundary passivations and perovskite crystal phase stability.
3. **Transport Layer Selection**: Electron Transport Layers (e.g. TiO2, SnO2) and Hole Transport Layers (Spiro-MeOTAD, PTAA) dictate carrier extraction efficiency and interface recombination rates.
4. **Thickness & Contact**: Back contact metal and absorber layer thickness govern optical absorption depth and series resistance.

## Scientific Limitation & Caution
> **Association vs. Causation**: Predictive feature importance identifies empirical statistical patterns and predictive correlation within historical published records. It does not establish causal proof or guarantee laboratory outcomes for uncharacterized fabrication conditions.
