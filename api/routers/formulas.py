"""formulas router"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
import json
import logging
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, Formula, FormulaStatus, BiomarkerLog, UserProfile

router = APIRouter()
log = logging.getLogger("genocore.formulas")

class FormulaIn(BaseModel):
    dosages: dict
    reasoning: Optional[dict] = None
    formula_score: Optional[int] = None
    adjustment_reason: Optional[str] = None

@router.post("/generate")
def generate_formula(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Generate formula from latest user data using ML dosage model."""
    from api.routers.ml import _build_from_user, _check_models
    _check_models()
    from ml.inference.engine import predict_dosage
    inp = _build_from_user(user, db)
    result = predict_dosage(inp)
    db.query(Formula).filter(
        Formula.user_id == user.id, Formula.status == FormulaStatus.active
    ).update({"status": FormulaStatus.archived})
    existing_count = db.query(Formula).filter(Formula.user_id == user.id).count()
    formula = Formula(
        user_id=user.id, version=existing_count + 1,
        dosages=result["dosage"], safety_warnings=result.get("safety_warnings", []),
        formula_score=result.get("formula_score"), ml_model_version="1.0",
        status=FormulaStatus.active,
    )
    db.add(formula); db.commit(); db.refresh(formula)
    return {"id": formula.id, "version": formula.version, "dosages": formula.dosages,
            "formula_score": formula.formula_score, "safety_warnings": formula.safety_warnings,
            "disclaimer": result.get("disclaimer")}

@router.get("/active")
def active_formula(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    f = db.query(Formula).filter(Formula.user_id == user.id, Formula.status == FormulaStatus.active).first()
    if not f: raise HTTPException(404, "No active formula. Call POST /generate first.")
    return {"id": f.id, "version": f.version, "dosages": f.dosages,
            "formula_score": f.formula_score, "created_at": f.created_at.isoformat()}

@router.get("/history")
def formula_history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    formulas = db.query(Formula).filter(Formula.user_id == user.id).order_by(Formula.created_at.desc()).all()
    return [{"id": f.id, "version": f.version, "status": f.status.value,
             "formula_score": f.formula_score, "created_at": f.created_at.isoformat()} for f in formulas]


@router.post("/effects")
def formula_effects(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """
    Generate Gemini-powered personalized predicted effects for each nutrient
    in the user's active formula based on actual biomarker values.
    Falls back to rule-based computation if Gemini is not configured.
    """
    from ml.utils.gemini_client import ask_formula, _is_formula_configured

    # Get active formula dosages
    f = db.query(Formula).filter(
        Formula.user_id == user.id, Formula.status == FormulaStatus.active
    ).first()
    dosages: dict = f.dosages if f else {}

    # Get latest biomarkers
    bm_row = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id)
        .order_by(BiomarkerLog.timestamp.desc())
        .first()
    )
    BM_FIELDS = [
        "crp", "glucose", "hba1c", "cholesterol_total", "cholesterol_hdl",
        "cholesterol_ldl", "triglycerides", "vitamin_d", "vitamin_b12",
        "ferritin", "tsh", "testosterone", "homocysteine", "insulin",
        "albumin", "uric_acid",
    ]
    bm: dict = {}
    if bm_row:
        bm = {f: getattr(bm_row, f) for f in BM_FIELDS if getattr(bm_row, f) is not None}

    # Get profile
    prof_row = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    profile = {}
    if prof_row:
        profile = {
            "age": prof_row.age, "sex": prof_row.sex,
            "mthfr_status": prof_row.mthfr_status, "vdr_status": prof_row.vdr_status,
        }

    if not dosages:
        return {"effects": {}, "gemini_powered": False}

    # ── Try Gemini (uses GEMINI_KEY_FORMULA_1 / _2 with auto-rotation) ─────────
    if _is_formula_configured():
        unit_for = lambda k: "IU" if "iu" in k else "mcg" if "mcg" in k else "mg"
        nutrient_lines = "\n".join(
            f"  {k}: {round(v)} {unit_for(k)}" for k, v in dosages.items()
        )
        bm_str = " | ".join(f"{k}: {v}" for k, v in bm.items()) if bm else "not available"
        age = profile.get("age", "unknown")
        sex_label = "female" if profile.get("sex") == 0 else "male"
        mthfr = profile.get("mthfr_status", 0)

        prompt = (
            f"Patient: age {age}, {sex_label}, MTHFR status {mthfr}.\n"
            f"Latest biomarkers: {bm_str}\n\n"
            f"Active supplement formula:\n{nutrient_lines}\n\n"
            "For EACH supplement key above, generate:\n"
            "  - impact: a 1-line predicted effect referencing actual biomarker numbers "
            "(e.g. '↑ Vitamin D from 32→60+ ng/mL target, improving immune function'). "
            "Max 80 characters.\n"
            "  - why: a 1-sentence clinical reason tied to the patient's specific values. "
            "Max 100 characters.\n\n"
            "Return ONLY a raw JSON object (no markdown, no backticks, no explanation):\n"
            '{"supplement_key": {"impact": "...", "why": "..."}, ...}\n'
            "Keys must match exactly the supplement keys listed above."
        )

        try:
            raw = ask_formula(prompt)
            if raw:
                effects = _parse_effects_json(raw)
                if effects and len(effects) >= len(dosages) // 2:
                    return {"effects": effects, "gemini_powered": True}
                log.warning("Gemini effects parse returned too few entries, using fallback")
        except Exception as e:
            log.warning(f"Gemini formula effects call failed: {e}, using fallback")

    # ── Rule-based fallback ────────────────────────────────────────────────────
    effects = _rule_effects(dosages, bm, profile)
    return {"effects": effects, "gemini_powered": False}


def _parse_effects_json(raw: str) -> dict | None:
    """Extract JSON object from Gemini response, tolerating markdown fences."""
    raw = raw.strip()
    for fence in ("```json", "```JSON", "```"):
        if raw.startswith(fence):
            raw = raw[len(fence):]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start : end + 1])
        if isinstance(data, dict):
            return {
                k: v for k, v in data.items()
                if isinstance(v, dict) and ("impact" in v or "why" in v)
            } or None
    except json.JSONDecodeError:
        pass
    return None


# ── Per-nutrient rule-based fallback ──────────────────────────────────────────
def _rule_effects(dosages: dict, bm: dict, profile: dict) -> dict:
    out: dict = {}

    vd  = bm.get("vitamin_d")
    crp = bm.get("crp")
    glc = bm.get("glucose")
    hba = bm.get("hba1c")
    hdl = bm.get("cholesterol_hdl")
    ldl = bm.get("cholesterol_ldl")
    tg  = bm.get("triglycerides")
    b12 = bm.get("vitamin_b12")
    hcy = bm.get("homocysteine")
    fer = bm.get("ferritin")
    tsh = bm.get("tsh")
    tst = bm.get("testosterone")
    ins = bm.get("insulin")
    age = profile.get("age", 38)
    mthfr = profile.get("mthfr_status", 0)

    rules: dict[str, tuple[str, str]] = {}

    # Vitamin D3
    if "vitamin_d3_iu" in dosages:
        if vd and vd < 30:
            rules["vitamin_d3_iu"] = (
                f"↑ Vitamin D from {vd}→60+ ng/mL — immune & bone restoration",
                f"Deficient at {vd} ng/mL; target ≥60 ng/mL for immune optimisation",
            )
        elif vd and vd < 50:
            rules["vitamin_d3_iu"] = (
                f"↑ Vitamin D {vd}→60 ng/mL — immune function, mood, bone density",
                f"Suboptimal at {vd} ng/mL; supplementing to reach 60+ ng/mL target",
            )
        else:
            rules["vitamin_d3_iu"] = (
                "Maintain Vitamin D at optimal range — immune & longevity support",
                "Vitamin D in range; maintaining for VDR-pathway activation",
            )

    # Omega-3 EPA
    if "omega3_epa_mg" in dosages:
        if crp and crp > 2.0:
            rules["omega3_epa_mg"] = (
                f"Est. −20–30% CRP reduction from {crp}→<1.0 mg/L over 3 months",
                f"Elevated hsCRP {crp} mg/L signals systemic inflammation — EPA targets it",
            )
        elif crp and crp > 1.0:
            rules["omega3_epa_mg"] = (
                f"Est. −15% CRP reduction from {crp}→<1.0 mg/L, cardiovascular protection",
                f"Borderline hsCRP {crp} mg/L; EPA/DHA reduces inflammatory markers",
            )
        else:
            rules["omega3_epa_mg"] = (
                "Anti-inflammatory maintenance — cardiovascular & brain protection",
                "Preventive EPA dosing for sustained cardiovascular health",
            )

    # Omega-3 DHA
    if "omega3_dha_mg" in dosages:
        rules["omega3_dha_mg"] = (
            "Cognitive protection, mood stabilisation, retinal health support",
            "DHA is primary structural fat in brain — neuroprotective baseline",
        )

    # Magnesium glycinate
    if "magnesium_glycinate_mg" in dosages:
        rules["magnesium_glycinate_mg"] = (
            "↑ Sleep quality, −cortisol response, ATP synthesis support",
            "Magnesium cofactor in 300+ enzymatic reactions; deficiency impairs sleep",
        )

    # Vitamin K2
    if "vitamin_k2_mk7_mcg" in dosages:
        rules["vitamin_k2_mk7_mcg"] = (
            "Directs calcium to bone, prevents arterial calcification",
            "K2 activates matrix GLA-protein — prevents Ca²⁺ deposits in vessels",
        )

    # B12
    if "vitamin_b12_mcg" in dosages:
        if mthfr:
            rules["vitamin_b12_mcg"] = (
                "↑ Methylation ~35% — MTHFR variant requires methylcobalamin form",
                f"MTHFR status {mthfr}: standard cyanocobalamin poorly converted; methylated form needed",
            )
        elif b12 and b12 < 400:
            rules["vitamin_b12_mcg"] = (
                f"↑ B12 from {b12}→600+ pg/mL — energy, nerve function, methylation",
                f"B12 {b12} pg/mL below optimal 600 pg/mL; risk of fatigue and neuropathy",
            )
        else:
            rules["vitamin_b12_mcg"] = (
                "Maintain B12 for energy, nerve protection, methylation efficiency",
                "B12 in range; maintaining for neurological and methylation pathways",
            )

    # Folate 5-MTHF
    if "folate_5mthf_mcg" in dosages:
        if hcy and hcy > 12:
            rules["folate_5mthf_mcg"] = (
                f"Target homocysteine {hcy}→<10 μmol/L — cognitive & cardiovascular",
                f"Elevated Hcy {hcy} μmol/L; 5-MTHF is rate-limiting cofactor for reduction",
            )
        elif mthfr:
            rules["folate_5mthf_mcg"] = (
                "Active methylfolate bypasses MTHFR block — DNA repair, methylation",
                "MTHFR reduces folic-acid conversion; 5-MTHF provides pre-activated form",
            )
        else:
            rules["folate_5mthf_mcg"] = (
                "DNA repair, methylation cycle support, homocysteine regulation",
                "Folate essential for 1-carbon metabolism and DNA synthesis",
            )

    # Zinc
    if "zinc_bisglycinate_mg" in dosages:
        if tst and tst < 400:
            rules["zinc_bisglycinate_mg"] = (
                f"↑ Testosterone support from {tst}→optimal range, immune function",
                f"Testosterone {tst} ng/dL; zinc is cofactor for testosterone synthesis",
            )
        else:
            rules["zinc_bisglycinate_mg"] = (
                "Immune defence, testosterone maintenance, wound healing",
                "Zinc cofactor for 300+ enzymes including immune and hormonal pathways",
            )

    # Selenium
    if "selenium_selenomethionine_mcg" in dosages:
        if tsh and (tsh < 0.5 or tsh > 4.5):
            rules["selenium_selenomethionine_mcg"] = (
                f"Thyroid optimisation (TSH {tsh} mIU/L), antioxidant protection",
                f"TSH {tsh} outside 0.5–4.5 range; selenium essential for T4→T3 conversion",
            )
        else:
            rules["selenium_selenomethionine_mcg"] = (
                "Thyroid enzyme cofactor, GPx antioxidant activation, heavy metal binding",
                "Selenoprotein P required for thyroid peroxidase and glutathione system",
            )

    # CoQ10
    if "coq10_ubiquinol_mg" in dosages:
        rules["coq10_ubiquinol_mg"] = (
            f"↑ Mitochondrial ATP production — age-related depletion at {age} (est. −{min(60,max(10,age-25))}%)",
            f"CoQ10 declines ~1% per year after 25; at age {age}, supplementing restores electron transport",
        )

    # NAD+
    if "nad_niacin_mg" in dosages:
        rules["nad_niacin_mg"] = (
            f"Est. −1–2 yr BioAge over 12 months — NAD+ restores at age {age}",
            f"NAD+ declines ~50% by age 50; NMN precursor restores sirtuin activity",
        )

    # Berberine
    if "berberine_mg" in dosages:
        if glc and glc > 100:
            rules["berberine_mg"] = (
                f"↓ Glucose {glc}→<100 mg/dL, −15% insulin resistance over 90 days",
                f"Fasting glucose {glc} mg/dL elevated; berberine activates AMPK pathway",
            )
        elif hba and hba > 5.7:
            rules["berberine_mg"] = (
                f"↓ HbA1c {hba}→<5.7% — AMPK activation, insulin sensitisation",
                f"HbA1c {hba}% borderline; berberine equals metformin effect in studies",
            )
        else:
            rules["berberine_mg"] = (
                "Metabolic maintenance — AMPK activation, lipid & glucose regulation",
                "Berberine sustains metabolic health via AMPK and gut microbiome pathways",
            )

    # Curcumin
    if "curcumin_phytosome_mg" in dosages:
        if crp and crp > 1.5:
            rules["curcumin_phytosome_mg"] = (
                f"Est. −{min(40,round((crp-1)*12))}% CRP reduction from {crp} mg/L, NF-κB inhibition",
                f"CRP {crp} mg/L; curcumin phytosome inhibits NF-κB at 10× better absorption",
            )
        else:
            rules["curcumin_phytosome_mg"] = (
                "NF-κB & COX-2 inhibition — anti-inflammatory, neuroprotective",
                "Curcumin modulates 20+ inflammatory pathways without side effects",
            )

    # Resveratrol
    if "resveratrol_mg" in dosages:
        rules["resveratrol_mg"] = (
            "SIRT1 activation — longevity pathway, cardiovascular, glucose uptake",
            "Resveratrol activates sirtuins mimicking caloric restriction effects",
        )

    # Vitamin C
    if "vitamin_c_mg" in dosages:
        rules["vitamin_c_mg"] = (
            "Collagen synthesis, immune priming, LDL oxidation protection",
            "Vitamin C is rate-limiting cofactor for collagen and L-carnitine synthesis",
        )

    # Iron
    if "iron_bisglycinate_mg" in dosages:
        if fer and fer < 30:
            rules["iron_bisglycinate_mg"] = (
                f"Restore ferritin {fer}→50–80 ng/mL — energy, haemoglobin, cognition",
                f"Ferritin {fer} ng/mL depleted; bisglycinate form maximises absorption, minimises GI",
            )
        else:
            rules["iron_bisglycinate_mg"] = (
                "Haemoglobin synthesis, oxygen transport, cognitive function support",
                "Iron included based on profile assessment for oxygen delivery",
            )

    # Ashwagandha
    if "ashwagandha_ksm66_mg" in dosages:
        rules["ashwagandha_ksm66_mg"] = (
            "↓ Cortisol ~15–25%, ↑ testosterone, ↑ VO₂max — adaptogenic HPA support",
            "KSM-66 extract reduces HPA axis over-activation shown in 3 RCTs",
        )

    # L-Theanine
    if "l_theanine_mg" in dosages:
        rules["l_theanine_mg"] = (
            "↑ Alpha waves, focused calm — synergistic with caffeine for productivity",
            "L-theanine upregulates GABA and alpha-wave activity without sedation",
        )

    # Quercetin
    if "quercetin_mg" in dosages:
        rules["quercetin_mg"] = (
            "Senolytic activity, mast cell stabilisation, antiviral immune priming",
            "Quercetin selectively clears senescent cells and stabilises mast cells",
        )

    # Phosphatidylserine
    if "phosphatidylserine_mg" in dosages:
        rules["phosphatidylserine_mg"] = (
            "↑ Working memory, ↓ cortisol post-exercise, neuronal membrane repair",
            "PS is primary phospholipid in synaptic membranes; age-related decline targeted",
        )

    # Alpha-lipoic acid
    if "alpha_lipoic_acid_mg" in dosages:
        if ins and ins > 15:
            rules["alpha_lipoic_acid_mg"] = (
                f"↑ Insulin sensitivity (insulin {ins}→<10 μIU/mL), neuroprotection",
                f"Insulin {ins} μIU/mL elevated; ALA improves GLUT4 translocation",
            )
        else:
            rules["alpha_lipoic_acid_mg"] = (
                "Universal antioxidant — glucose metabolism, neuroprotection, GSH recycling",
                "ALA is both fat and water-soluble; recycles Vitamins C, E and glutathione",
            )

    # Build final dict with defaults for any keys not covered by rules
    effects: dict = {}
    for k in dosages:
        if k in rules:
            effects[k] = {"impact": rules[k][0], "why": rules[k][1]}
        else:
            # Generic fallback for uncovered nutrients
            name = k.replace("_mg","").replace("_mcg","").replace("_iu","").replace("_"," ").title()
            effects[k] = {
                "impact": f"{name} — targeted based on your biomarker profile",
                "why": "Included based on ML dosage model analysis of your latest results",
            }

    return effects
