"""
GenoCore ML Configuration — NHANES-based biological features, safety limits, model params.
All feature columns correspond to genocore_master_dataset.csv (77 features).
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 5
TEST_SIZE = 0.20
OPTUNA_TRIALS = 30

# ── Dataset column names (from genocore_master_dataset.csv, 77 features) ─────
DATASET_COLUMNS = [
    "SEQN","sex","age","race_ethnicity","education","marital_status",
    "household_size","income_poverty","pregnancy","weight_kg","weight",
    "height","bmi","leg_length","arm_circumference","waist","pulse",
    "systolic_bp","diastolic_bp","smoking_status","age_started_smoking",
    "drinks_per_day","alcohol_frequency","diabetes_diagnosis","arthritis",
    "heart_disease","stroke","cancer","hypertension_diagnosis","cycle",
    "cycle_seqn","language","cigarettes_per_day","alcohol_use","glucose",
    "insulin","hba1c","hdl","triglycerides","ldl","wbc","lymphocytes",
    "neutrophils","rbc","hemoglobin","hematocrit","platelets","sleep_hours",
    "snore","sleep_disorder","us_born","vitamin_d","physical_activity_work",
    "vigorous_activity","physical_activity_rec","sedentary_minutes",
    "binge_drinking","crp","bmi_category","waist_height_ratio","log_crp",
    "crp_high_risk","crp_low_risk","nlr","metabolic_score","tc_hdl_ratio",
    "tg_hdl_ratio","non_hdl_cholesterol","is_smoker","is_drinker",
    "short_sleeper","highly_sedentary","is_hypertensive_bp",
    "is_prediabetic_proxy","is_diabetic_proxy","age_group","vitamin_d_status",
]

# ── Core ML input features ─────────────────────────────────────────────────────
DEMOGRAPHIC_COLS = ["age","sex","bmi","race_ethnicity","education"]
ANTHROPOMETRIC_COLS = ["weight_kg","height","waist","waist_height_ratio","arm_circumference"]
CLINICAL_BIOMARKER_COLS = [
    "glucose","insulin","hba1c",
    "hdl","triglycerides","ldl","non_hdl_cholesterol","tc_hdl_ratio","tg_hdl_ratio",
    "wbc","lymphocytes","neutrophils","rbc","hemoglobin","hematocrit","platelets",
    "crp","log_crp","nlr",
    "vitamin_d",
    "systolic_bp","diastolic_bp","pulse",
    "metabolic_score",
]
LIFESTYLE_COLS = [
    "sleep_hours","sedentary_minutes","vigorous_activity",
    "physical_activity_work","physical_activity_rec",
    "smoking_status","cigarettes_per_day","alcohol_use","drinks_per_day",
    "alcohol_frequency","binge_drinking",
]
BINARY_CONDITION_COLS = [
    "diabetes_diagnosis","arthritis","heart_disease","stroke",
    "cancer","hypertension_diagnosis","snore","sleep_disorder",
]
ALL_FEATURES = DEMOGRAPHIC_COLS + ANTHROPOMETRIC_COLS + CLINICAL_BIOMARKER_COLS + LIFESTYLE_COLS + BINARY_CONDITION_COLS

# ── Risk prediction targets ───────────────────────────────────────────────────
RISK_CONDITIONS = [
    "diabetes_diagnosis", "hypertension_diagnosis", "heart_disease", "stroke", "cancer",
]

# ── Biomarkers to forecast ─────────────────────────────────────────────────────
FORECAST_BIOMARKER_COLS = [
    "glucose","hba1c","hdl","ldl","triglycerides","crp","systolic_bp","diastolic_bp",
    "bmi","wbc","rbc","hemoglobin","nlr",
]

# ── Nutrient dosage targets ───────────────────────────────────────────────────
NUTRIENT_TARGETS = [
    "vitamin_d3_iu","omega3_epa_mg","omega3_dha_mg","magnesium_glycinate_mg",
    "vitamin_k2_mk7_mcg","vitamin_b12_mcg","folate_5mthf_mcg","zinc_bisglycinate_mg",
    "selenium_selenomethionine_mcg","coq10_ubiquinol_mg","berberine_mg",
    "curcumin_phytosome_mg","resveratrol_mg","quercetin_mg","vitamin_c_mg",
    "vitamin_e_mixed_iu","iron_bisglycinate_mg","iodine_mcg","ashwagandha_ksm66_mg",
    "nad_niacin_mg","alpha_lipoic_acid_mg","phosphatidylserine_mg",
    "lithium_orotate_mg","l_theanine_mg","melatonin_mg",
]

NUTRIENT_UPPER_LIMITS = {
    "vitamin_d3_iu":10000,"omega3_epa_mg":5000,"omega3_dha_mg":3000,
    "magnesium_glycinate_mg":800,"vitamin_k2_mk7_mcg":1000,"vitamin_b12_mcg":2000,
    "folate_5mthf_mcg":1000,"zinc_bisglycinate_mg":40,"selenium_selenomethionine_mcg":400,
    "coq10_ubiquinol_mg":1200,"berberine_mg":1500,"curcumin_phytosome_mg":3000,
    "resveratrol_mg":1000,"quercetin_mg":1500,"vitamin_c_mg":2000,
    "vitamin_e_mixed_iu":1000,"iron_bisglycinate_mg":45,"iodine_mcg":1100,
    "ashwagandha_ksm66_mg":1200,"nad_niacin_mg":2000,"alpha_lipoic_acid_mg":1800,
    "phosphatidylserine_mg":800,"lithium_orotate_mg":20,"l_theanine_mg":600,"melatonin_mg":10,
}
NUTRIENT_LOWER_LIMITS = {k:0 for k in NUTRIENT_UPPER_LIMITS}

# ── Clinical reference ranges ─────────────────────────────────────────────────
BIOMARKER_RISK_THRESHOLDS = {
    "crp":            {"optimal":(0,1.0),"borderline":(1.0,3.0),"high":(3.0,999)},
    "glucose":        {"optimal":(70,99),"prediabetic":(100,125),"diabetic":(126,999)},
    "hba1c":          {"optimal":(4.0,5.6),"prediabetic":(5.7,6.4),"diabetic":(6.5,999)},
    "insulin":        {"optimal":(2,8),"elevated":(8,20),"high":(20,999)},
    "hdl":            {"low":(0,40),"borderline":(40,60),"optimal":(60,999)},
    "ldl":            {"optimal":(0,100),"borderline":(100,160),"high":(160,999)},
    "triglycerides":  {"optimal":(0,150),"borderline":(150,200),"high":(200,999)},
    "nlr":            {"optimal":(1.0,2.5),"elevated":(2.5,4.0),"high":(4.0,999)},
    "vitamin_d":      {"deficient":(0,20),"insufficient":(20,30),"sufficient":(30,60),"optimal":(60,80)},
    "systolic_bp":    {"normal":(0,120),"elevated":(120,130),"stage1":(130,140),"stage2":(140,999)},
    "wbc":            {"low":(0,4.0),"normal":(4.0,10.0),"elevated":(10.0,999)},
    "hemoglobin":     {"anemia":(0,12.0),"borderline":(12.0,13.5),"normal":(13.5,999)},
    "bmi":            {"underweight":(0,18.5),"normal":(18.5,25),"overweight":(25,30),"obese":(30,999)},
    "waist_height_ratio":{"low":(0,0.5),"elevated":(0.5,0.6),"high":(0.6,999)},
}

# ── Phenotypic Age coefficients (Levine 2018, Aging Cell) ─────────────────────
PHENOTYPIC_AGE_COEFS = {
    "intercept": -19.9067,
    "albumin": -0.0336,          # g/dL — higher = younger
    "creatinine": 0.0095,        # mg/dL
    "glucose": 0.1953,           # mg/dL
    "log_crp": 0.0954,           # ln(CRP mg/dL+1)
    "lymphocyte_pct": -0.0120,   # % lymphocytes
    "mean_cell_volume": 0.0268,  # fL (MCV)
    "red_cell_dist_width": 0.3306, # % RDW
    "alkaline_phosphatase": 0.00188, # U/L
    "wbc": 0.0554,               # 10^3/μL
}

# ── Framingham simplified (10-yr CVD %) ───────────────────────────────────────
FRAMINGHAM_COEFFICIENTS = {
    "male":  {"log_age":3.06117,"log_total_chol":1.12370,"log_hdl":-0.93263,
               "log_sbp_unt":1.93303,"log_sbp_t":1.99881,"smoking":0.65451,
               "baseline_survival":0.88936,"mean_sum":23.9802},
    "female":{"log_age":2.32888,"log_total_chol":1.20904,"log_hdl":-0.70833,
               "log_sbp_unt":2.82263,"log_sbp_t":2.76157,"smoking":0.52873,
               "baseline_survival":0.94833,"mean_sum":26.1931},
}

MLFLOW_TRACKING_URI = "file:./mlruns"
MLFLOW_EXPERIMENT = "genocore_nhanes_v1"
