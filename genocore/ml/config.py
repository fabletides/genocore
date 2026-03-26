"""
GenoCore ML Configuration — maps to genocore_master_dataset.csv (77 features).
All scientific thresholds sourced from published clinical guidelines.
"""
from pathlib import Path

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE  = 42
CV_FOLDS      = 5
TEST_SIZE     = 0.20
OPTUNA_TRIALS = 30

# ── Feature groups used in ML pipeline ──────────────────────────────────────
DEMOGRAPHIC_COLS = ["age", "sex", "bmi", "weight_kg", "height", "waist"]

BIOMARKER_COLS = [
    "glucose", "insulin", "hba1c",
    "hdl", "ldl", "triglycerides", "non_hdl_cholesterol",
    "wbc", "lymphocytes", "neutrophils", "rbc", "hemoglobin", "hematocrit", "platelets",
    "crp", "vitamin_d", "pulse", "systolic_bp", "diastolic_bp",
]

LIFESTYLE_COLS = [
    "sleep_hours", "sedentary_minutes", "physical_activity_rec",
    "vigorous_activity", "physical_activity_work",
    "smoking_status", "cigarettes_per_day",
    "drinks_per_day", "alcohol_frequency", "binge_drinking",
    "snore", "sleep_disorder",
]

COMPOSITE_COLS = [
    "nlr", "metabolic_score", "tc_hdl_ratio", "tg_hdl_ratio",
    "waist_height_ratio", "log_crp",
    "is_smoker", "is_drinker", "short_sleeper", "highly_sedentary",
    "is_hypertensive_bp", "is_prediabetic_proxy", "is_diabetic_proxy",
    "crp_high_risk", "crp_low_risk",
]

GENETIC_COLS = []

ALL_FEATURES = DEMOGRAPHIC_COLS + BIOMARKER_COLS + LIFESTYLE_COLS + COMPOSITE_COLS

# ── Disease risk targets (binary columns present in dataset) ────────────────
RISK_CONDITIONS = [
    "diabetes_diagnosis",
    "heart_disease",
    "hypertension_diagnosis",
    "stroke",
    "is_prediabetic_proxy",
]

# ── Forecast targets ─────────────────────────────────────────────────────────
FORECAST_TARGETS = [
    "glucose", "hba1c", "hdl", "ldl", "triglycerides",
    "crp", "vitamin_d", "systolic_bp", "diastolic_bp", "wbc",
]

# ── Nutrient dosage targets ──────────────────────────────────────────────────
NUTRIENT_TARGETS = [
    "vitamin_d3_iu", "omega3_epa_mg", "omega3_dha_mg", "magnesium_mg",
    "vitamin_k2_mcg", "vitamin_b12_mcg", "folate_mcg", "zinc_mg",
    "selenium_mcg", "coq10_mg", "nad_precursor_mg", "berberine_mg",
    "ashwagandha_mg", "ala_mg", "curcumin_mg", "resveratrol_mg",
    "quercetin_mg", "vitamin_c_mg", "vitamin_e_iu",
    "iodine_mcg", "boron_mg", "l_theanine_mg", "phosphatidylserine_mg",
    "lithium_orotate_mg",
]

# ── NIH Tolerable Upper Intake Levels ───────────────────────────────────────
NUTRIENT_UPPER_LIMITS = {
    "vitamin_d3_iu"        : 10000,
    "omega3_epa_mg"        : 5000,
    "omega3_dha_mg"        : 3000,
    "magnesium_mg"         : 800,
    "vitamin_k2_mcg"       : 1000,
    "vitamin_b12_mcg"      : 2000,
    "folate_mcg"           : 1000,
    "zinc_mg"              : 40,
    "selenium_mcg"         : 400,
    "coq10_mg"             : 1200,
    "nad_precursor_mg"     : 2000,
    "berberine_mg"         : 1500,
    "ashwagandha_mg"       : 1200,
    "ala_mg"               : 1800,
    "curcumin_mg"          : 3000,
    "resveratrol_mg"       : 1000,
    "quercetin_mg"         : 1500,
    "vitamin_c_mg"         : 2000,
    "vitamin_e_iu"         : 1000,
    "iodine_mcg"           : 1100,
    "boron_mg"             : 20,
    "l_theanine_mg"        : 600,
    "phosphatidylserine_mg": 800,
    "lithium_orotate_mg"   : 20,
}
NUTRIENT_LOWER_LIMITS = {k: 0 for k in NUTRIENT_UPPER_LIMITS}

# ── Clinical reference ranges ────────────────────────────────────────────────
BIOMARKER_REFERENCE_RANGES = {
    "glucose"      : {"optimal": (70,   99),  "borderline": (100, 125), "unit": "mg/dL"},
    "hba1c"        : {"optimal": (4.0, 5.6),  "borderline": (5.7, 6.4), "unit": "%"},
    "insulin"      : {"optimal": (2,   10),   "borderline": (10,  25),  "unit": "uIU/mL"},
    "hdl"          : {"optimal": (60, 999),   "borderline": (40,  59),  "unit": "mg/dL"},
    "ldl"          : {"optimal": (0,  100),   "borderline": (100, 159), "unit": "mg/dL"},
    "triglycerides": {"optimal": (0,  150),   "borderline": (150, 199), "unit": "mg/dL"},
    "crp"          : {"optimal": (0,  1.0),   "borderline": (1.0, 3.0), "unit": "mg/L"},
    "vitamin_d"    : {"optimal": (40, 80),    "borderline": (20,  39),  "unit": "ng/mL"},
    "systolic_bp"  : {"optimal": (90, 120),   "borderline": (120, 130), "unit": "mmHg"},
    "diastolic_bp" : {"optimal": (60,  80),   "borderline": (80,  90),  "unit": "mmHg"},
    "hemoglobin"   : {"optimal": (13.5, 17.5),"borderline": (12.0, 13.4),"unit": "g/dL"},
    "wbc"          : {"optimal": (4.5, 11.0), "borderline": (11.0, 14.0),"unit": "x10^3/uL"},
    "nlr"          : {"optimal": (1.0, 2.5),  "borderline": (2.5, 3.5), "unit": "ratio"},
}

# ── PhenoAge weights — Levine et al. 2018 (AGING journal) ────────────────────
# Used in biological age computation
PHENOAGE_WEIGHTS = {
    "age"         : 0.0804,
    "glucose"     : 0.0095,
    "crp"         : 0.0954,   # natural log of CRP used
    "lymphocytes" : -0.0120,  # percent lymphocytes
    "wbc"         : 0.0268,
    "rbc"         : 0.3306,
    "hematocrit"  : -0.0188,
}
PHENOAGE_INTERCEPT = -19.9067

MLFLOW_TRACKING_URI = "file:./mlruns"
MLFLOW_EXPERIMENT   = "genocore_bio_v2"
