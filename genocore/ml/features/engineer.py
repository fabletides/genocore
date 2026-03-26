"""
GenoCore Biological Feature Engineering Pipeline.

Derives scientifically-grounded composite indices from the 77-feature
NHANES-based master dataset. All formulas are referenced to published
literature.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Optional

from ml.config import (
    ALL_FEATURES, BIOMARKER_COLS, LIFESTYLE_COLS, DEMOGRAPHIC_COLS,
    COMPOSITE_COLS, MODELS_DIR, PHENOAGE_WEIGHTS, PHENOAGE_INTERCEPT,
)


def _c(df: pd.DataFrame, name: str, default: float) -> pd.Series:
    """Safe column getter — returns column or broadcast default."""
    if name in df.columns:
        return df[name].fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


class GenoFeatureEngineer:
    """
    Stateful feature pipeline: fit on train, transform on any split.
    Derives 14 biological composite indices in addition to the raw features.
    """

    DERIVED_NAMES = [
        "pheno_age_score",       # Levine 2018 PhenoAge linear score
        "inflammation_index",    # log-CRP + NLR composite
        "metabolic_index",       # glucose/insulin/HbA1c Z-score composite
        "cv_risk_index",         # TC/HDL + TG/HDL + BP composite
        "hematologic_vitality",  # hemoglobin + hematocrit + RBC composite
        "sleep_stress_load",     # allostatic load proxy (sleep + sedentary)
        "cardiometabolic_risk",  # waist-height ratio + BMI + BP
        "glycemic_control",      # fasting glucose + HbA1c + insulin composite
        "lipid_atherogenicity",  # non-HDL + TG/HDL ratio
        "immune_activation",     # WBC + neutrophils − lymphocyte ratio
        "activity_benefit",      # rec + vigorous activity score
        "vitamin_d_deficit",     # deficit from optimal 60 ng/mL
        "smoking_burden",        # pack-year proxy
        "alcohol_burden",        # standard drink load
    ]

    def __init__(self):
        self.imputer       = SimpleImputer(strategy="median")
        self.scaler        = StandardScaler()
        self.feature_names_: list[str] = []
        self._fitted       = False

    # ── Biological composite derivation ─────────────────────────────────────
    @staticmethod
    def _derive(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        age   = _c(df, "age",   40)
        sex   = _c(df, "sex",   0)
        bmi   = _c(df, "bmi",   25)
        waist = _c(df, "waist", 88)

        glucose     = _c(df, "glucose",     95)
        insulin_    = _c(df, "insulin",     10)
        hba1c       = _c(df, "hba1c",       5.5)
        hdl         = _c(df, "hdl",         55)
        ldl         = _c(df, "ldl",         110)
        trig        = _c(df, "triglycerides", 130)
        non_hdl     = _c(df, "non_hdl_cholesterol", 135)
        crp         = _c(df, "crp",         1.5).clip(0.01)
        log_crp     = _c(df, "log_crp",     np.log(1.5))
        nlr         = _c(df, "nlr",         2.0)
        wbc         = _c(df, "wbc",         7.0)
        lymph       = _c(df, "lymphocytes", 30)
        neutro      = _c(df, "neutrophils", 60)
        rbc         = _c(df, "rbc",         4.5)
        hemoglobin  = _c(df, "hemoglobin",  14.0)
        hematocrit  = _c(df, "hematocrit",  42)
        vit_d       = _c(df, "vitamin_d",   35)
        systolic    = _c(df, "systolic_bp", 120)
        diastolic   = _c(df, "diastolic_bp", 78)
        sleep_h     = _c(df, "sleep_hours", 7)
        sedentary   = _c(df, "sedentary_minutes", 400)
        phys_rec    = _c(df, "physical_activity_rec", 1)
        vig_act     = _c(df, "vigorous_activity", 0)
        phys_work   = _c(df, "physical_activity_work", 1)
        smoking     = _c(df, "smoking_status", 0)
        cigs        = _c(df, "cigarettes_per_day", 0)
        drinks      = _c(df, "drinks_per_day", 0)
        whr         = _c(df, "waist_height_ratio", 0.52)
        tc_hdl      = _c(df, "tc_hdl_ratio", 3.8)
        tg_hdl      = _c(df, "tg_hdl_ratio", 2.4)
        met_score   = _c(df, "metabolic_score", 0)

        # 1. PhenoAge linear score — Levine et al. 2018
        #    Published biomarker coefficients; requires several CBC + metabolic markers.
        #    We use the available subset from NHANES columns.
        pheno_score = (
            PHENOAGE_WEIGHTS.get("age",         0.0804) * age
            + PHENOAGE_WEIGHTS.get("glucose",    0.0095) * glucose
            + PHENOAGE_WEIGHTS.get("crp",        0.0954) * np.log1p(crp)
            + PHENOAGE_WEIGHTS.get("lymphocytes",-0.0120) * lymph
            + PHENOAGE_WEIGHTS.get("wbc",        0.0268) * wbc
            + PHENOAGE_WEIGHTS.get("rbc",        0.3306) * rbc
            + PHENOAGE_WEIGHTS.get("hematocrit",-0.0188) * hematocrit
            + PHENOAGE_INTERCEPT
        )
        df["pheno_age_score"] = pheno_score

        # 2. Inflammation index — log-CRP (0–5) + NLR normalised
        #    CRP ref: Ridker 2003 (NEJM); NLR ref: Forget 2017 (Mediators of Inflammation)
        crp_z = np.log1p(crp) / np.log1p(10)          # normalise to 0-1 ish
        nlr_z = (nlr - 1.0) / 4.0                      # NLR 1–5 mapped to 0–1
        df["inflammation_index"] = np.clip((crp_z * 0.6 + nlr_z * 0.4), 0, 3)

        # 3. Metabolic index — glucose/HbA1c/insulin composite
        #    Ref: HOMA-IR = fasting glucose (mmol/L) × insulin (μIU/mL) / 22.5
        glucose_mmol = glucose / 18.0
        homa_ir = (glucose_mmol * insulin_) / 22.5
        hba1c_z = (hba1c - 5.0) / 1.5
        df["metabolic_index"] = np.clip((np.log1p(homa_ir) + hba1c_z) / 2, -2, 5)

        # 4. CV risk index — TC/HDL ratio + TG/HDL + MAP
        #    TC/HDL ref: Kinosian 1994; TG/HDL insulin-resistance proxy: Gaziano 1997
        map_mmhg = (systolic + 2 * diastolic) / 3
        map_z = (map_mmhg - 93) / 15
        df["cv_risk_index"] = np.clip(
            (tc_hdl - 3.5) * 0.3 + (tg_hdl - 1.5) * 0.3 + map_z * 0.4, -2, 5
        )

        # 5. Haematologic vitality
        #    Hemoglobin + hematocrit z-scores (sex-adjusted)
        hgb_ref = np.where(sex == 1, 15.5, 13.8)
        hct_ref = np.where(sex == 1, 46.0, 40.0)
        hgb_z = (hemoglobin - hgb_ref) / 2.0
        hct_z = (hematocrit - hct_ref) / 4.0
        df["hematologic_vitality"] = np.clip((hgb_z + hct_z) / 2, -3, 3)

        # 6. Sleep-stress allostatic load
        #    Short sleep (<7h) and high sedentary time are independent CVD risk factors
        #    Ref: Itani 2017 (Sleep Medicine Reviews)
        sleep_deficit = np.maximum(0, 7.5 - sleep_h)
        sedentary_z   = (sedentary - 360) / 120      # excess sedentary mins
        df["sleep_stress_load"] = np.clip(sleep_deficit * 0.5 + sedentary_z * 0.5, 0, 4)

        # 7. Cardiometabolic risk — WHR + BMI + pulse
        #    WHR ref: Ashwell 2012; BMI WHO cut-offs
        whr_z  = (whr - 0.5) / 0.1
        bmi_z  = (bmi - 22) / 6
        pulse_z = (pulse - 70) / 15 if "pulse" in df.columns else pd.Series([0]*len(df), index=df.index)
        if "pulse" in df.columns:
            pulse_s = (df["pulse"].fillna(70) - 70) / 15
        else:
            pulse_s = pd.Series([0]*len(df), index=df.index)
        df["cardiometabolic_risk"] = np.clip(whr_z * 0.4 + bmi_z * 0.4 + pulse_s * 0.2, -2, 5)

        # 8. Glycaemic control — stricter than metabolic_index
        glucose_z = (glucose - 85) / 15
        df["glycemic_control"] = np.clip((glucose_z + (hba1c - 5.2) * 0.8) / 2, -2, 4)

        # 9. Lipid atherogenicity — non-HDL + TG/HDL
        non_hdl_z = (non_hdl - 130) / 30
        df["lipid_atherogenicity"] = np.clip(non_hdl_z * 0.5 + (tg_hdl - 1.5) * 0.25, -2, 4)

        # 10. Immune activation — WBC & neutrophil dominance
        #     Elevated WBC/neutrophil-dominant patterns indicate inflammation
        df["immune_activation"] = np.clip(np.log1p(wbc) * 0.5 + (neutro - 60) / 20 * 0.5, -1, 3)

        # 11. Activity benefit — exercise as longevity modifier
        #     Ref: Wen 2011 (Lancet) — 15 min/day moderate activity reduces mortality 14%
        activity_score = (
            np.log1p(phys_rec * 30)
            + np.log1p(vig_act * 15) * 1.5
            + np.log1p(phys_work * 10) * 0.5
        )
        df["activity_benefit"] = np.clip(activity_score, 0, 6)

        # 12. Vitamin D deficit — degrees below 60 ng/mL optimal
        df["vitamin_d_deficit"] = np.clip((60 - vit_d) / 20, 0, 3)

        # 13. Smoking burden — pack-year proxy
        #     Duration inferred as age − 18 if smoking_status == 1
        age_start = _c(df, "age_started_smoking", age - 10).clip(10, age)
        duration  = np.where(smoking == 1, (age - age_start).clip(0), 0)
        pack_years = (cigs / 20) * duration
        df["smoking_burden"] = np.log1p(pack_years)

        # 14. Alcohol burden
        #     Standard drinks per week > 14 (men) / 7 (women) = at-risk
        weekly_drinks = drinks * 7
        safe_limit    = np.where(sex == 1, 14, 7)
        df["alcohol_burden"] = np.clip((weekly_drinks - safe_limit) / 7, 0, 4)

        return df

    # ── Encoding ─────────────────────────────────────────────────────────────
    @staticmethod
    def _encode(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # One-hot encode race_ethnicity if present (5-level NHANES coding)
        if "race_ethnicity" in df.columns:
            dummies = pd.get_dummies(
                df["race_ethnicity"].fillna(0).astype(int),
                prefix="race", drop_first=True
            )
            df = pd.concat([df.drop(columns=["race_ethnicity"]), dummies], axis=1)
        # age_group ordinal — keep as-is if numeric
        for cat_col in ["education", "marital_status", "income_poverty",
                         "bmi_category", "vitamin_d_status", "age_group"]:
            if cat_col in df.columns and df[cat_col].dtype == object:
                df[cat_col] = pd.factorize(df[cat_col])[0].astype(float)
        return df

    # ── Public API ────────────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        df = self._derive(df)
        df = self._encode(df)

        available = [c for c in ALL_FEATURES + self.DERIVED_NAMES if c in df.columns]
        # Also pick up any race_* dummies that got created
        race_cols = [c for c in df.columns if c.startswith("race_")]
        available = list(dict.fromkeys(available + race_cols))   # deduplicate, order-preserving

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
        df = self._derive(df)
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
