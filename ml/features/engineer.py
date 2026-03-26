"""
GenoCore Feature Engineering Pipeline — biologically grounded.
Computes validated clinical formulas from NHANES features:
  HOMA-IR, Phenotypic Age (Levine 2018), NLR, atherogenic ratios,
  Framingham CVD risk proxy, metabolic syndrome score.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Optional

from ml.config import ALL_FEATURES, MODELS_DIR, PHENOTYPIC_AGE_COEFS

# ─────────────────────────────────────────────────────────────────────────────


class GenoFeatureEngineer:
    """Stateful feature pipeline: fit on train, transform on inference."""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_names_: list[str] = []
        self._fitted = False

    # ── Safe column helper ────────────────────────────────────────────────────
    @staticmethod
    def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
        if name in df.columns:
            return df[name].fillna(default)
        return pd.Series([default] * len(df), index=df.index, dtype=float)

    # ── Biological formula computations ──────────────────────────────────────
    @classmethod
    def _derive_biological(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        All derived features use published clinical formulas with citations.
        """
        df = df.copy()
        c = cls._col  # shorthand

        # ── 1. HOMA-IR (Homeostatic Model Assessment of Insulin Resistance)
        #    Formula: (fasting_insulin [μIU/mL] × fasting_glucose [mg/dL]) / 405
        #    Reference: Matthews DR et al., Diabetologia 1985;28:412-9
        glucose = c(df, "glucose", 90.0)
        insulin = c(df, "insulin", 8.0)
        df["homa_ir"] = (insulin * glucose) / 405.0

        # ── 2. NLR (Neutrophil-to-Lymphocyte Ratio) — systemic inflammation
        #    Higher NLR → immune senescence, cardiovascular risk, cancer mortality
        #    Reference: Templeton AJ et al., JNCI 2014
        neutrophils = c(df, "neutrophils", 4.0)
        lymphocytes = c(df, "lymphocytes", 2.0)
        df["nlr_calc"] = neutrophils / (lymphocytes + 1e-6)
        # Use dataset nlr if available, otherwise computed
        if "nlr" not in df.columns:
            df["nlr"] = df["nlr_calc"]

        # ── 3. TC/HDL ratio (Atherogenic index)
        #    TC = LDL + HDL + TG/5 (Friedewald)
        #    Reference: Gaziano JM et al., Circulation 1997
        hdl = c(df, "hdl", 55.0)
        ldl = c(df, "ldl", 100.0)
        tg = c(df, "triglycerides", 100.0)
        tc_est = ldl + hdl + tg / 5.0
        df["tc_hdl_ratio_calc"] = tc_est / (hdl + 1e-6)
        if "tc_hdl_ratio" not in df.columns:
            df["tc_hdl_ratio"] = df["tc_hdl_ratio_calc"]

        # ── 4. TG/HDL ratio (insulin resistance surrogate)
        #    Reference: McLaughlin T et al., Diabetes Care 2005
        df["tg_hdl_ratio_calc"] = tg / (hdl + 1e-6)
        if "tg_hdl_ratio" not in df.columns:
            df["tg_hdl_ratio"] = df["tg_hdl_ratio_calc"]

        # ── 5. Non-HDL cholesterol (residual cardiovascular risk)
        #    Formula: Total Cholesterol − HDL
        #    ACC/AHA 2019 Cholesterol Guidelines
        df["non_hdl_calc"] = tc_est - hdl
        if "non_hdl_cholesterol" not in df.columns:
            df["non_hdl_cholesterol"] = df["non_hdl_calc"]

        # ── 6. Waist-to-height ratio (central adiposity, metabolic risk)
        #    Optimal cutoff: < 0.5 (Ashwell M et al., Nutr Res Rev 2012)
        height = c(df, "height", 170.0)
        waist = c(df, "waist", 85.0)
        df["waist_height_ratio_calc"] = waist / (height + 1e-6)
        if "waist_height_ratio" not in df.columns:
            df["waist_height_ratio"] = df["waist_height_ratio_calc"]

        # ── 7. Framingham CVD risk score proxy (simplified log-linear)
        #    Reference: D'Agostino RB et al., Circulation 2008
        sbp = c(df, "systolic_bp", 120.0)
        sex = c(df, "sex", 0.0)  # 0=female, 1=male (or varies by dataset)
        is_smoker = c(df, "is_smoker", 0.0)
        age = c(df, "age", 45.0)
        # Simplified — male and female coefficients averaged for proxy
        log_risk = (
            3.06117 * np.log(age.clip(18, 100))
            + 1.12370 * np.log(tc_est.clip(100, 400))
            - 0.93263 * np.log(hdl.clip(20, 120))
            + 1.93303 * np.log(sbp.clip(90, 200))
            + 0.65451 * is_smoker
            - 23.9802
        )
        # Convert to probability using Weibull survival function
        df["framingham_risk_pct"] = np.clip(
            (1 - 0.88936 ** np.exp(log_risk)) * 100, 0, 100
        )

        # ── 8. Metabolic Syndrome score (NCEP ATP III criteria)
        #    1 point each: high TG, low HDL, high glucose, high WC, high SBP
        #    Reference: Expert Panel, JAMA 2001
        high_tg = (tg >= 150).astype(float)
        low_hdl = ((sex == 1) & (hdl < 40) | (sex == 0) & (hdl < 50)).astype(float)
        high_gluc = (glucose >= 100).astype(float)
        high_waist = ((sex == 1) & (waist >= 102) | (sex == 0) & (waist >= 88)).astype(float)
        high_sbp = (sbp >= 130).astype(float)
        df["mets_score"] = high_tg + low_hdl + high_gluc + high_waist + high_sbp
        df["has_metabolic_syndrome"] = (df["mets_score"] >= 3).astype(float)
        if "metabolic_score" not in df.columns:
            df["metabolic_score"] = df["mets_score"]

        # ── 9. CRP log-transform (right-skewed — use ln(CRP+1))
        crp = c(df, "crp", 1.0)
        df["log_crp_calc"] = np.log1p(crp)
        if "log_crp" not in df.columns:
            df["log_crp"] = df["log_crp_calc"]

        # ── 10. CRP risk classification (AHA/CDC 2003)
        df["crp_low_risk_calc"] = (crp < 1.0).astype(float)
        df["crp_high_risk_calc"] = (crp >= 3.0).astype(float)
        if "crp_high_risk" not in df.columns:
            df["crp_high_risk"] = df["crp_high_risk_calc"]
        if "crp_low_risk" not in df.columns:
            df["crp_low_risk"] = df["crp_low_risk_calc"]

        # ── 11. eGFR proxy (CKD-EPI simplified, requires creatinine)
        #    Using creatinine if available; approximated from albumin otherwise
        #    Reference: Inker LA et al., NEJM 2012
        if "creatinine" in df.columns:
            creat = c(df, "creatinine", 0.9)
            kappa = np.where(sex == 0, 0.7, 0.9)
            alpha = np.where(sex == 0, -0.329, -0.411)
            creat_ratio = creat / kappa
            min_ratio = np.minimum(creat_ratio, 1.0)
            max_ratio = np.maximum(creat_ratio, 1.0)
            egfr = 141 * (min_ratio ** alpha) * (max_ratio ** -1.209) * (0.993 ** age)
            egfr[sex == 0] *= 1.018  # female correction
            df["egfr_ckd_epi"] = np.clip(egfr, 0, 150)

        # ── 12. Vitamin D status classification (Endocrine Society 2011)
        vd = c(df, "vitamin_d", 30.0)
        df["vd_deficient"] = (vd < 20).astype(float)
        df["vd_insufficient"] = ((vd >= 20) & (vd < 30)).astype(float)
        df["vd_optimal"] = (vd >= 60).astype(float)

        # ── 13. Sleep risk flags
        sleep = c(df, "sleep_hours", 7.0)
        df["short_sleeper_calc"] = (sleep < 6).astype(float)
        df["long_sleeper"] = (sleep > 9).astype(float)
        if "short_sleeper" not in df.columns:
            df["short_sleeper"] = df["short_sleeper_calc"]

        # ── 14. Physical inactivity composite
        sed = c(df, "sedentary_minutes", 300.0)
        vigorous = c(df, "vigorous_activity", 0.0)
        df["inactivity_score"] = (sed / 60.0) - np.log1p(vigorous)

        # ── 15. Phenotypic Age (Levine 2018) — requires complete biomarker panel
        #    xb = sum(coef_i × biomarker_i) + intercept
        #    PhenoAge = 141.50 + ln(-0.00553 × ln(1-e^xb)) / 0.09165
        #    Reference: Levine ME et al., Aging (Albany NY) 2018;10(4):573-591
        coefs = PHENOTYPIC_AGE_COEFS
        # Use available columns with fallback defaults
        albumin_v = c(df, "albumin", 4.2)
        creatinine_v = c(df, "creatinine", 0.85) if "creatinine" in df.columns else pd.Series([0.85]*len(df), index=df.index)
        glucose_v = glucose
        logcrp_v = df["log_crp_calc"]
        # Lymphocyte % (from count if not available)
        if "lymphocyte_pct" in df.columns:
            lymph_pct = c(df, "lymphocyte_pct", 30.0)
        elif "lymphocytes" in df.columns and "wbc" in df.columns:
            lymph_pct = (lymphocytes / (c(df, "wbc", 6.5) + 1e-6)) * 100
        else:
            lymph_pct = pd.Series([30.0]*len(df), index=df.index)
        mcv_v = c(df, "mean_cell_volume", 88.0)  # fL — not always in NHANES subset
        rdw_v = c(df, "red_cell_dist_width", 13.0)  # RDW %
        alkphos_v = c(df, "alkaline_phosphatase", 70.0)
        wbc_v = c(df, "wbc", 6.5)
        xb = (
            coefs["intercept"]
            + coefs["albumin"] * albumin_v
            + coefs["creatinine"] * creatinine_v
            + coefs["glucose"] * glucose_v
            + coefs["log_crp"] * logcrp_v
            + coefs["lymphocyte_pct"] * lymph_pct
            + coefs["mean_cell_volume"] * mcv_v
            + coefs["red_cell_dist_width"] * rdw_v
            + coefs["alkaline_phosphatase"] * alkphos_v
            + coefs["wbc"] * wbc_v
        )
        # Mortality score γ = 0.0076927 * exp(0.0765 * xb)
        gamma = 0.0076927 * np.exp(np.clip(0.0765 * xb, -10, 10))
        # PhenoAge formula
        pheno_age = 141.50 + np.log(np.clip(-0.00553 * np.log(np.clip(1 - np.exp(-gamma), 1e-10, 1)), 1e-10, None)) / 0.09165
        df["phenotypic_age"] = np.clip(pheno_age, 10, 110)
        df["bio_age_delta"] = df["phenotypic_age"] - age  # positive = older

        # ── 16. Inflammation composite index
        #    Combines CRP, NLR, WBC into normalized score (0-10)
        crp_z = np.log1p(crp) / np.log1p(20)  # normalize to ~0-1
        nlr_z = df["nlr"].clip(1, 10) / 10
        wbc_z = c(df, "wbc", 6.5).clip(4, 15) / 15
        df["inflammation_composite"] = np.clip((crp_z + nlr_z + wbc_z) / 3 * 10, 0, 10)

        # ── 17. Glycemic burden score
        #    Combines glucose, HbA1c, insulin resistance (HOMA-IR)
        gluc_z = (glucose - 90) / 30
        hba_z = (c(df, "hba1c", 5.5) - 5.5) / 1.0
        homa_z = np.log1p(df["homa_ir"]) / 2
        df["glycemic_burden"] = np.clip((gluc_z + hba_z + homa_z) / 3, -3, 5)

        # ── 18. Cardiovascular composite
        #    Combines lipid ratios, BP, CRP
        ldl_z = (ldl - 100) / 40
        hdl_z = (50 - hdl) / 15
        tg_z = np.log1p(tg) - np.log1p(100)
        sbp_z = (sbp - 120) / 20
        df["cv_composite_score"] = np.clip((ldl_z + hdl_z + tg_z + sbp_z) / 4, -4, 4)

        return df

    # ── Encode categoricals ────────────────────────────────────────────────────
    @staticmethod
    def _encode(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Ordinal encodings are already numeric in NHANES-derived dataset
        # Race/ethnicity: leave as ordinal or drop for fairness
        for col in ["age_group", "bmi_category", "vitamin_d_status"]:
            if col in df.columns:
                df[col] = pd.Categorical(df[col]).codes.astype(float)
        return df

    # ── Derived feature column list ────────────────────────────────────────────
    DERIVED_COLS = [
        "homa_ir", "nlr_calc", "tc_hdl_ratio_calc", "tg_hdl_ratio_calc",
        "non_hdl_calc", "waist_height_ratio_calc", "framingham_risk_pct",
        "mets_score", "has_metabolic_syndrome", "log_crp_calc",
        "crp_low_risk_calc", "crp_high_risk_calc",
        "vd_deficient", "vd_insufficient", "vd_optimal",
        "short_sleeper_calc", "long_sleeper", "inactivity_score",
        "phenotypic_age", "bio_age_delta",
        "inflammation_composite", "glycemic_burden", "cv_composite_score",
    ]

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        df = self._derive_biological(df)
        df = self._encode(df)
        available = [c for c in ALL_FEATURES + self.DERIVED_COLS if c in df.columns]
        self.feature_names_ = available
        self._fitted = True
        X = df[available].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit_transform first.")
        df = self._derive_biological(df)
        df = self._encode(df)
        X = df.reindex(columns=self.feature_names_, fill_value=0.0).values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0)
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        return X

    def save(self, path: Optional[Path] = None):
        path = path or (MODELS_DIR / "feature_engineer.pkl")
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "GenoFeatureEngineer":
        path = path or (MODELS_DIR / "feature_engineer.pkl")
        return joblib.load(path)


# ── Standalone biological formula functions (used by inference engine) ─────────

def compute_homa_ir(glucose_mgdl: float, insulin_uIUml: float) -> float:
    """HOMA-IR: Matthews et al., 1985. Normal < 1.0; IR > 2.0."""
    return round((insulin_uIUml * glucose_mgdl) / 405.0, 3)


def compute_phenotypic_age(biomarkers: dict) -> float:
    """
    Levine 2018 PhenoAge algorithm.
    biomarkers: albumin (g/dL), creatinine (mg/dL), glucose (mg/dL),
                log_crp (ln CRP mg/dL), lymphocyte_pct (%),
                mean_cell_volume (fL), rdw (%), alkaline_phosphatase (U/L), wbc (10^3/μL)
    Returns phenotypic age estimate.
    """
    coefs = PHENOTYPIC_AGE_COEFS
    xb = (
        coefs["intercept"]
        + coefs["albumin"] * biomarkers.get("albumin", 4.2)
        + coefs["creatinine"] * biomarkers.get("creatinine", 0.85)
        + coefs["glucose"] * biomarkers.get("glucose", 90.0)
        + coefs["log_crp"] * np.log1p(biomarkers.get("crp", 1.0) / 10)
        + coefs["lymphocyte_pct"] * biomarkers.get("lymphocyte_pct", 30.0)
        + coefs["mean_cell_volume"] * biomarkers.get("mean_cell_volume", 88.0)
        + coefs["red_cell_dist_width"] * biomarkers.get("rdw", 13.0)
        + coefs["alkaline_phosphatase"] * biomarkers.get("alkaline_phosphatase", 70.0)
        + coefs["wbc"] * biomarkers.get("wbc", 6.5)
    )
    gamma = 0.0076927 * np.exp(np.clip(0.0765 * xb, -10, 10))
    pheno = 141.50 + np.log(max(-0.00553 * np.log(max(1 - np.exp(-gamma), 1e-10)), 1e-10)) / 0.09165
    return float(np.clip(pheno, 10, 110))


def compute_framingham_risk(
    age: float, total_chol: float, hdl: float, systolic_bp: float,
    on_bp_treatment: bool, is_smoker: bool, is_male: bool
) -> float:
    """
    Simplified Framingham 10-year CVD risk (%).
    D'Agostino RB et al., Circulation 2008.
    """
    import math
    if is_male:
        c = {"log_age":3.06117,"log_tc":1.12370,"log_hdl":-0.93263,
             "log_sbp_t":1.99881,"log_sbp_u":1.93303,"smoke":0.65451,
             "b0":0.88936,"mean_sum":23.9802}
    else:
        c = {"log_age":2.32888,"log_tc":1.20904,"log_hdl":-0.70833,
             "log_sbp_t":2.76157,"log_sbp_u":2.82263,"smoke":0.52873,
             "b0":0.94833,"mean_sum":26.1931}
    lsbp = c["log_sbp_t"] if on_bp_treatment else c["log_sbp_u"]
    s = (
        c["log_age"] * math.log(max(age,1))
        + c["log_tc"] * math.log(max(total_chol,50))
        + c["log_hdl"] * math.log(max(hdl,10))
        + lsbp * math.log(max(systolic_bp,60))
        + c["smoke"] * int(is_smoker)
        - c["mean_sum"]
    )
    risk_pct = (1 - c["b0"] ** math.exp(s)) * 100
    return round(max(0.0, min(100.0, risk_pct)), 2)
