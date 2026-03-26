"""
Synthetic dataset generator for GenoCore.
Mimics NHANES distributions for biomarkers, lifestyle, demographics, genetics.
Run: python -m ml.data.generate_dataset
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 5000


def _clip(arr, lo, hi): return np.clip(arr, lo, hi)


def generate():
    age = RNG.integers(22, 82, N).astype(float)
    sex = RNG.choice([0, 1], N)  # 0=F, 1=M
    bmi = _clip(RNG.normal(27.5, 5.5, N), 16, 55)
    smoking = RNG.choice([0, 1, 2], N, p=[0.55, 0.20, 0.25])  # 0=never,1=former,2=current
    alcohol = _clip(RNG.exponential(4, N), 0, 50)
    sleep = _clip(RNG.normal(7.0, 1.2, N), 3, 12)
    exercise = _clip(RNG.integers(0, 8, N).astype(float), 0, 7)
    stress = _clip(RNG.normal(5, 2.2, N), 1, 10)
    diet = _clip(RNG.normal(6, 2, N), 1, 10)
    hydration = _clip(RNG.normal(2.0, 0.5, N), 0.5, 5.0)

    # Biomarkers correlated with lifestyle/demographics
    crp = _clip(
        RNG.lognormal(0.1, 0.9, N) + 0.4 * (bmi - 25) / 10 + 0.6 * smoking
        - 0.3 * exercise + 0.3 * stress, 0.1, 30
    )
    glucose = _clip(
        RNG.normal(90, 14, N) + 0.8 * (bmi - 25) - 0.4 * exercise
        + 0.6 * (age - 40) / 10, 60, 300
    )
    hba1c = _clip(glucose / 28 + RNG.normal(0, 0.2, N), 4.0, 13.0)
    chol_total = _clip(RNG.normal(190, 38, N) + 0.4 * age, 100, 350)
    chol_hdl = _clip(
        RNG.normal(55, 14, N) - 10 * (sex == 1) + exercise * 2
        - smoking * 5 - 0.3 * bmi, 20, 120
    )
    chol_ldl = _clip(chol_total - chol_hdl - RNG.uniform(10, 50, N), 30, 270)
    triglycerides = _clip(
        RNG.lognormal(4.8, 0.5, N) + 20 * alcohol / 10 + 10 * bmi / 25, 30, 800
    )
    vitamin_d = _clip(
        RNG.normal(35, 14, N) - 0.2 * age + 5 * (sex == 0) - 3 * (smoking > 0)
        + 3 * diet, 5, 100
    )
    vitamin_b12 = _clip(RNG.normal(400, 150, N) - 0.5 * age, 100, 1200)
    ferritin = _clip(
        RNG.lognormal(4.0, 0.8, N) + 30 * (sex == 1), 5, 600
    )
    tsh = _clip(RNG.lognormal(0.5, 0.6, N), 0.1, 15)
    testosterone = _clip(
        RNG.normal(500, 180, N) * (0.15 + 0.85 * (sex == 1))
        + (sex == 0) * RNG.normal(50, 15, N)
        - (age - 30) * 3, 5, 1200
    )
    dhea_s = _clip(RNG.normal(200, 100, N) - 2 * (age - 30), 20, 700)
    igf1 = _clip(RNG.normal(160, 55, N) - 0.5 * (age - 30), 30, 500)
    homocysteine = _clip(
        RNG.normal(10, 3.5, N) + 0.1 * age + 0.5 * (sex == 1), 3, 50
    )
    insulin = _clip(
        RNG.lognormal(2.3, 0.6, N) + 0.5 * (bmi - 25), 1, 200
    )
    uric_acid = _clip(
        RNG.normal(5.5, 1.4, N) + 0.8 * (sex == 1) + 0.3 * alcohol / 5, 2, 14
    )
    albumin = _clip(RNG.normal(4.2, 0.4, N) - 0.01 * age, 2.5, 5.5)

    # Genetics (simplified PRS)
    prs_cvd = _clip(RNG.normal(0, 1, N), -4, 4)
    prs_t2d = _clip(RNG.normal(0, 1, N) + 0.1 * bmi / 25, -4, 4)
    prs_alzheimer = _clip(RNG.normal(0, 1, N), -4, 4)
    mthfr = RNG.choice([0, 1, 2], N, p=[0.45, 0.44, 0.11])
    vdr = RNG.choice([0, 1, 2], N, p=[0.35, 0.45, 0.20])

    # Synthetic nutrient dosage targets (rule-based + noise, clamped to safety)
    vit_d3 = _clip(
        np.where(vitamin_d < 30, 5000, np.where(vitamin_d < 50, 3000, 2000))
        + RNG.normal(0, 300, N), 1000, 10000
    )
    omega3_epa = _clip(np.where(crp > 2, 2500, 1800) + RNG.normal(0, 200, N), 500, 5000)
    omega3_dha = _clip(omega3_epa * 0.65 + RNG.normal(0, 100, N), 300, 3000)
    magnesium = _clip(
        np.where(stress > 6, 500, np.where(sleep < 6.5, 450, 350))
        + RNG.normal(0, 40, N), 100, 800
    )
    vit_k2 = _clip(np.full(N, 180) + RNG.normal(0, 20, N), 50, 1000)
    vit_b12 = _clip(
        np.where(vitamin_b12 < 300, 1500, 800) + RNG.normal(0, 100, N), 200, 2000
    )
    folate = _clip(
        np.where(mthfr > 0, 800, 400) + RNG.normal(0, 50, N), 100, 1000
    )
    zinc = _clip(np.full(N, 20) + RNG.normal(0, 3, N), 5, 40)
    selenium = _clip(np.full(N, 150) + RNG.normal(0, 20, N), 50, 400)
    coq10 = _clip(
        np.where(age > 50, 400, 200) + RNG.normal(0, 50, N), 50, 1200
    )
    nad_prec = _clip(
        np.where(age > 45, 750, 500) + RNG.normal(0, 100, N), 100, 2000
    )
    berberine = _clip(
        np.where(glucose > 100, 1200, 500) + RNG.normal(0, 100, N), 0, 1500
    )
    ashwagandha = _clip(
        np.where(stress > 6, 800, 400) + RNG.normal(0, 80, N), 0, 1200
    )
    ala = _clip(np.full(N, 600) + RNG.normal(0, 80, N), 100, 1800)
    curcumin = _clip(
        np.where(crp > 1.5, 1500, 800) + RNG.normal(0, 100, N), 100, 3000
    )
    resveratrol = _clip(np.full(N, 500) + RNG.normal(0, 60, N), 100, 1000)
    quercetin = _clip(np.full(N, 500) + RNG.normal(0, 60, N), 100, 1500)
    vit_c = _clip(np.full(N, 1000) + RNG.normal(0, 100, N), 200, 2000)
    vit_e = _clip(np.full(N, 400) + RNG.normal(0, 40, N), 100, 1000)
    iron = _clip(
        np.where(ferritin < 30, 25, np.where(ferritin > 200, 0, 18))
        + RNG.normal(0, 3, N), 0, 45
    )
    iodine = _clip(np.full(N, 200) + RNG.normal(0, 25, N), 50, 1100)
    boron = _clip(np.full(N, 3) + RNG.normal(0, 0.5, N), 0, 20)
    l_thean = _clip(np.full(N, 200) + RNG.normal(0, 25, N), 50, 600)
    phosph_s = _clip(np.full(N, 300) + RNG.normal(0, 30, N), 50, 800)
    lithium_o = _clip(np.full(N, 5) + RNG.normal(0, 1, N), 0, 20)

    # Risk labels (surrogate, not clinical)
    diabetes_risk = (
        (glucose > 100).astype(int) + (hba1c > 5.7).astype(int)
        + (bmi > 30).astype(int) + (prs_t2d > 1).astype(int)
    ) >= 2
    cv_risk = (
        (chol_ldl > 130).astype(int) + (chol_hdl < 40).astype(int)
        + (triglycerides > 150).astype(int) + (prs_cvd > 1).astype(int)
        + (smoking > 0).astype(int)
    ) >= 3
    inflammation_risk = (crp > 3).astype(int)
    metabolic_risk = (
        (glucose > 100).astype(int) + (triglycerides > 150).astype(int)
        + (chol_hdl < 40).astype(int) + (bmi > 30).astype(int)
    ) >= 3
    cognitive_risk = (
        (homocysteine > 15).astype(int) + (vitamin_b12 < 300).astype(int)
        + (prs_alzheimer > 1.5).astype(int) + (age > 65).astype(int)
    ) >= 2

    df = pd.DataFrame({
        "age": age, "sex": sex, "bmi": bmi,
        "crp": crp, "glucose": glucose, "hba1c": hba1c,
        "cholesterol_total": chol_total, "cholesterol_hdl": chol_hdl,
        "cholesterol_ldl": chol_ldl, "triglycerides": triglycerides,
        "vitamin_d": vitamin_d, "vitamin_b12": vitamin_b12, "ferritin": ferritin,
        "tsh": tsh, "testosterone": testosterone, "dhea_s": dhea_s,
        "igf1": igf1, "homocysteine": homocysteine, "insulin": insulin,
        "uric_acid": uric_acid, "albumin": albumin,
        "sleep_hours": sleep, "exercise_days_per_week": exercise,
        "stress_level": stress, "alcohol_units_per_week": alcohol,
        "smoking_status": smoking, "diet_quality_score": diet,
        "hydration_liters": hydration,
        "prs_cvd": prs_cvd, "prs_t2d": prs_t2d, "prs_alzheimer": prs_alzheimer,
        "mthfr_status": mthfr, "vdr_status": vdr,
        # Dosage targets
        "vitamin_d3_iu": vit_d3, "omega3_epa_mg": omega3_epa,
        "omega3_dha_mg": omega3_dha, "magnesium_mg": magnesium,
        "vitamin_k2_mcg": vit_k2, "vitamin_b12_mcg": vit_b12,
        "folate_mcg": folate, "zinc_mg": zinc, "selenium_mcg": selenium,
        "coq10_mg": coq10, "nad_precursor_mg": nad_prec, "berberine_mg": berberine,
        "ashwagandha_mg": ashwagandha, "ala_mg": ala, "curcumin_mg": curcumin,
        "resveratrol_mg": resveratrol, "quercetin_mg": quercetin,
        "vitamin_c_mg": vit_c, "vitamin_e_iu": vit_e, "iron_mg": iron,
        "iodine_mcg": iodine, "boron_mg": boron, "l_theanine_mg": l_thean,
        "phosphatidylserine_mg": phosph_s, "lithium_orotate_mg": lithium_o,
        # Risk labels
        "diabetes_risk": diabetes_risk.astype(int),
        "cardiovascular_risk": cv_risk.astype(int),
        "inflammation_risk": inflammation_risk.astype(int),
        "metabolic_risk": metabolic_risk.astype(int),
        "cognitive_risk": cognitive_risk.astype(int),
    })
    return df


if __name__ == "__main__":
    out = Path(__file__).parent / "genocore_master_dataset.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Dataset saved: {out} — {len(df)} rows × {len(df.columns)} cols")
    print(df.describe().round(2).to_string())
