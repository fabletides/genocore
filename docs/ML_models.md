# GenoCore ML Models — Technical Reference

## Overview

GenoCore uses four ML engines internally, called synchronously by the FastAPI server.
No microservices. No external ML APIs. All inference is local, deterministic, and safe.

---

## 1. Biological Age Model (`aging_model.pkl`)

**Algorithm**: LightGBM Regressor with Optuna hyperparameter tuning  
**Input**: 30+ feature vector (biomarkers + lifestyle + demographics + derived indices)  
**Output**: Estimated biological age, aging delta (bio − chronological), aging velocity  
**Training target**: Chronological age + biomarker-weighted perturbation (simulates biological age dispersion)  
**CV**: 5-fold, RMSE primary metric  
**Limitations**: Trained on synthetic NHANES-based data. Not validated on clinical longitudinal cohorts.

### Key Features (by SHAP importance, typical ranking)
1. `inflammation_index` — CRP + homocysteine composite
2. `metabolic_score` — glucose + insulin + HbA1c
3. `hormonal_vitality` — testosterone + DHEA-S + IGF-1
4. `age` (chronological) — strong prior
5. `vitamin_d` — nutrient depletion signal
6. `exercise_benefit` — log-transformed exercise days
7. `allostatic_load` — sleep deprivation + stress

### Safety
- Output clamped to [18, 110] years
- No NaN propagation (imputer + nan_to_num guard)

---

## 2. Disease Risk Model (`risk_model.pkl`)

**Algorithm**: XGBoost Classifier per condition + lifelines CoxPHFitter survival proxy  
**Conditions predicted** (5 binary labels):
- `diabetes_risk` — surrogate: glucose > 100 + HbA1c > 5.7 + BMI > 30 + PRS_T2D > 1
- `cardiovascular_risk` — surrogate: LDL > 130 + HDL < 40 + TG > 150 + smoking + PRS_CVD
- `inflammation_risk` — surrogate: CRP > 3 mg/L
- `metabolic_risk` — surrogate: ≥3 of metabolic syndrome criteria
- `cognitive_risk` — surrogate: homocysteine > 15 + B12 < 300 + PRS_Alzheimer > 1.5 + age > 65

**Output per condition**: `probability` [0–1], `tier` (low/medium/high)  
**AUC target**: > 0.70 on validation set  
**Imbalanced classes**: handled with `scale_pos_weight`

### ⚠️ Regulatory Disclaimer
Risk scores are population-level surrogate label estimates.  
They are **NOT** clinical diagnoses. They are intended as **risk trajectory signals**, not endpoints.  
Clinical escalation trigger: `probability > 0.6` → "Consult physician" notification.

---

## 3. Dosage Optimization Model (`dosage_model.pkl`)

**Algorithm**: MultiOutputRegressor wrapping LightGBM — one estimator per nutrient target  
**Outputs**: 25 nutrient dosages (continuous, in mg/IU/mcg)  
**Safety layer**:
- All outputs clamped to NIH Tolerable Upper Intake Levels
- All outputs clipped to ≥ 0
- Warning flags generated when dose approaches 95% of upper limit

### Nutrients predicted
vitamin_d3_iu, omega3_epa_mg, omega3_dha_mg, magnesium_mg, vitamin_k2_mcg,
vitamin_b12_mcg, folate_mcg, zinc_mg, selenium_mcg, coq10_mg,
nad_precursor_mg, berberine_mg, ashwagandha_mg, ala_mg, curcumin_mg,
resveratrol_mg, quercetin_mg, vitamin_c_mg, vitamin_e_iu, iron_mg,
iodine_mcg, boron_mg, l_theanine_mg, phosphatidylserine_mg, lithium_orotate_mg

**Training target**: Rule-based synthetic dosages with clinical logic + Gaussian noise, clamped at safety limits.

---

## 4. Biomarker Forecast Model (`forecast_model.pkl`)

**Algorithm**: XGBoost with quantile regression (alpha=0.05, 0.50, 0.95) per biomarker  
**Output**: Predicted value at 3-month horizon + 90% confidence interval  
**Note**: No true time-series. Lag features are simulated from cross-sectional data.  
When real longitudinal data exists, replace with LSTM/TFT.

### Biomarkers forecast
crp, glucose, hba1c, cholesterol_total, cholesterol_hdl, cholesterol_ldl,
triglycerides, vitamin_d, vitamin_b12, ferritin, tsh, testosterone,
dhea_s, igf1, homocysteine, insulin, uric_acid, albumin

---

## 5. Digital Twin (`DigitalTwin` class — no pkl)

**Algorithm**: Monte Carlo simulation (N=5,000–10,000 trajectories)  
**Method**: Add Gaussian noise to feature vector, run aging + risk models, aggregate percentiles  
**Outputs**: Median/P10/P90 biological age, risk score distribution, survival probability proxy

---

## Feature Definitions

| Feature | Source | Description |
|---|---|---|
| `inflammation_index` | Derived | log(CRP+1) + homocysteine Z-score, clipped |
| `metabolic_score` | Derived | glucose + log(insulin) + HbA1c composite |
| `hormonal_vitality` | Derived | testosterone + DHEA-S + IGF-1 Z-scores |
| `cv_composite` | Derived | LDL + inverted HDL + log(TG) Z-scores |
| `methylation_efficiency` | Derived | 1 − MTHFR_status × 0.35 |
| `vdr_efficiency` | Derived | 1 − VDR_status × 0.20 |
| `allostatic_load` | Derived | (10 − sleep_hours) × 0.5 + stress × 0.5 |
| `nutrient_depletion_score` | Derived | Count of Vit D < 30, B12 < 300, ferritin < 30 |
| `exercise_benefit` | Derived | log(exercise_days + 1) × 2 |

---

## Model Limitations

1. **Synthetic training data** — models trained on NHANES-inspired synthetic data, not a real clinical cohort
2. **No longitudinal validation** — cross-sectional design; temporal predictions are approximations
3. **Population heterogeneity** — genetic PRS scores are simplified; real PGS require genome-wide SNP arrays
4. **No causal inference** — associations ≠ causation; all outputs are risk signals
5. **Drift not monitored** — production deployment should add model drift detection (MLflow + Evidently AI)

---

## Reproducibility

```bash
# Reproduce full training pipeline
python -m ml.data.generate_dataset   # generates ml/data/genocore_master_dataset.csv
python -m ml.train                   # trains all 4 models with Optuna
python -m ml.train --no-tune         # fast training, no hyperparameter search
```

All models use `random_state=42`. Dataset generator uses `np.random.default_rng(42)`.
