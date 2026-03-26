"""
GenoCore PDF Lab Report Parser.
Extracts biomarker values from uploaded lab PDF files using
pypdf text extraction + regex pattern matching against known lab formats.
Supports: standard lab panels, Quest, LabCorp, NHS, and generic formats.
Russian-language lab reports are fully supported (Cyrillic names, ммоль/л → mg/dL
conversions, comma decimal separators, Russian date formats, and major CIS lab brands).
"""
from __future__ import annotations
import re
import io
import logging
from pathlib import Path
from typing import Optional
import unicodedata

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

log = logging.getLogger("genocore.pdf")

# ── Conversion factors ─────────────────────────────────────────────────────────
# Used when Russian labs report in SI units (mmol/L) but the DB stores mg/dL equivalents.
MMOL_GLUCOSE    = 18.016   # mmol/L → mg/dL
MMOL_CHOL       = 38.67    # mmol/L → mg/dL  (cholesterol, HDL, LDL)
MMOL_TRIG       = 88.57    # mmol/L → mg/dL  (triglycerides)
MMOL_URIC       = 16.81    # mmol/L → mg/dL  (uric acid)
NMOL_TEST       = 28.84    # nmol/L → ng/dL  (testosterone)
UMOL_DHEAS      = 36.44    # μmol/L → μg/dL  (DHEA-S)
GL_ALB          = 0.1      # g/L    → g/dL   (albumin)
NMOL_VITD       = 0.401    # nmol/L → ng/mL  (vitamin D)


# ── Biomarker extraction rules ─────────────────────────────────────────────────
# Each entry: (db_field, [(regex_pattern, unit_factor), ...])
# Patterns are tried in order; the first match within bounds wins.
# Russian-specific patterns include Cyrillic names and SI-unit conversion factors.
# The regex captures a numeric group that may use ',' as the decimal separator.
BIOMARKER_PATTERNS: list[tuple[str, list[tuple[str, float]]]] = [

    # ── CRP / hsCRP ──────────────────────────────────────────────────────────
    ("crp", [
        # Russian: С-реактивный белок / СРБ — reported in mg/L (same as English)
        (r"(?:с[- ]?реактивный белок|срб|hscrp рус)[^\d\n,]{0,35}?([\d.,]+)\s*(?:мг/л|мг/дл|mg/l)?", 1.0),
        # English
        (r"(?:hs-?crp|c[- ]?reactive protein|high.sensitivity crp)[^\d]*?([\d.,]+)\s*(?:mg/l|mg/dl)?", 1.0),
        (r"crp[^\d\n,]{0,30}?([\d.,]+)\s*(?:mg/l|mg/dl|мг/л)?", 1.0),
    ]),

    # ── Glucose ──────────────────────────────────────────────────────────────
    ("glucose", [
        # Russian mmol/L → mg/dL
        (r"глюкоз[аы][^\d\n,]{0,30}?([\d.,]+)\s*ммоль/л", MMOL_GLUCOSE),
        (r"(?:глюкоз[аы]|glucose)[^\d\n,]{0,25}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_GLUCOSE),
        # English mg/dL
        (r"(?:fasting )?glucose[^\d\n,]{0,25}?([\d.,]+)\s*(?:mg/dl|mmol/l)?", 1.0),
        (r"blood glucose[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        (r"glucose,? ?(?:fasting|plasma|serum)?[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        # Russian without unit (fallback — value likely already mg/dL or will fail bounds)
        (r"глюкоз[аы][^\d\n,]{0,30}?([\d.,]+)", 1.0),
    ]),

    # ── HbA1c ────────────────────────────────────────────────────────────────
    ("hba1c", [
        # Russian
        (r"(?:гликированный гемоглобин|гликогемоглобин|hba1c|hb ?a1c)[^\d\n,]{0,25}?([\d.,]+)\s*%?", 1.0),
        # English
        (r"(?:hba1c|hemoglobin a1c|glycated haemoglobin|hb ?a1c)[^\d\n,]{0,20}?([\d.,]+)\s*%?", 1.0),
        (r"a1c[^\d\n,]{0,15}?([\d.,]+)", 1.0),
    ]),

    # ── Total Cholesterol ─────────────────────────────────────────────────────
    ("cholesterol_total", [
        # Russian mmol/L → mg/dL
        (r"холестерин[^\d\n,]{0,10}(?:общий|total)?[^\d\n,]{0,20}?([\d.,]+)\s*ммоль/л", MMOL_CHOL),
        (r"общий холестерин[^\d\n,]{0,20}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_CHOL),
        # English
        (r"(?:total )?cholesterol,? ?(?:total)?[^\d\n,]{0,20}?([\d.,]+)\s*(?:mg/dl|mmol/l)?", 1.0),
        (r"chol(?:esterol)?[^\d\n,]{0,15}?([\d.,]+)", 1.0),
        # Russian fallback
        (r"холестерин общий[^\d\n,]{0,20}?([\d.,]+)", MMOL_CHOL),
    ]),

    # ── HDL ──────────────────────────────────────────────────────────────────
    ("cholesterol_hdl", [
        # Russian mmol/L → mg/dL
        (r"(?:лпвп|хс-лпвп|холестерин лпвп|hdl)[^\d\n,]{0,25}?([\d.,]+)\s*ммоль/л", MMOL_CHOL),
        (r"(?:лпвп|хс лпвп)[^\d\n,]{0,20}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_CHOL),
        # English
        (r"(?:hdl[- ]?(?:cholesterol|chol)?|high.density)[^\d\n,]{0,25}?([\d.,]+)", 1.0),
        (r"hdl[^\d\n,]{0,10}?([\d.,]+)", 1.0),
        # Russian fallback
        (r"(?:лпвп|хс-лпвп)[^\d\n,]{0,20}?([\d.,]+)", MMOL_CHOL),
    ]),

    # ── LDL ──────────────────────────────────────────────────────────────────
    ("cholesterol_ldl", [
        # Russian mmol/L → mg/dL
        (r"(?:лпнп|хс-лпнп|холестерин лпнп|ldl)[^\d\n,]{0,25}?([\d.,]+)\s*ммоль/л", MMOL_CHOL),
        (r"(?:лпнп|хс лпнп)[^\d\n,]{0,20}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_CHOL),
        # English
        (r"(?:ldl[- ]?(?:cholesterol|chol)?|low.density)[^\d\n,]{0,25}?([\d.,]+)", 1.0),
        (r"ldl[^\d\n,]{0,10}?([\d.,]+)", 1.0),
        # Russian fallback
        (r"(?:лпнп|хс-лпнп)[^\d\n,]{0,20}?([\d.,]+)", MMOL_CHOL),
    ]),

    # ── Triglycerides ─────────────────────────────────────────────────────────
    ("triglycerides", [
        # Russian mmol/L → mg/dL
        (r"триглицерид[ыа][^\d\n,]{0,20}?([\d.,]+)\s*ммоль/л", MMOL_TRIG),
        (r"(?:триглицерид[ыа]|triglycerides?)[^\d\n,]{0,20}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_TRIG),
        # English
        (r"triglycerides?[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        (r"trig(?:lycerides?)?[^\d\n,]{0,15}?([\d.,]+)", 1.0),
        # Russian fallback
        (r"триглицерид[ыа][^\d\n,]{0,20}?([\d.,]+)", MMOL_TRIG),
    ]),

    # ── Vitamin D ─────────────────────────────────────────────────────────────
    ("vitamin_d", [
        # Russian: explicit nmol/L after the value — highest priority
        # Matches "Витамин D (25-OH)  32,0  нмоль/л" — skips the (25-OH) label
        (r"витамин\s*d[^=\n]{0,40}?\s([\d.,]{2,6})\s*нмоль/л", NMOL_VITD),
        (r"25[\s-]*(?:oh|он)[\s-]*(?:витамин\s*d|d3?)[^=\n]{0,30}?\s([\d.,]{2,6})\s*нмоль/л", NMOL_VITD),
        # Russian ng/mL (same as DB unit) — explicit unit required
        (r"витамин\s*d[^=\n]{0,40}?\s([\d.,]{2,6})\s*нг/мл", 1.0),
        (r"25[\s-]*(?:oh|он)[\s-]*(?:витамин\s*d|d3?)[^=\n]{0,30}?\s([\d.,]{2,6})\s*нг/мл", 1.0),
        # English nmol/L → ng/mL
        (r"(?:25-?oh[- ]?(?:vitamin ?)?d|vitamin ?d[,\s]+25[- ]?oh|25-hydroxyvitamin)[^\d\n,]{0,30}?([\d.,]+)\s*nmol/l", NMOL_VITD),
        # English ng/mL
        (r"(?:25-?oh[- ]?(?:vitamin ?)?d|vitamin ?d[,\s]+25[- ]?oh|25-hydroxyvitamin)[^\d\n,]{0,30}?([\d.,]+)", 1.0),
        (r"vit(?:amin)? ?d[^\d\n,]{0,20}?([\d.,]+)\s*(?:ng/ml|nmol/l)?", 1.0),
    ]),

    # ── Vitamin B12 ───────────────────────────────────────────────────────────
    ("vitamin_b12", [
        # Russian pg/mL = same unit
        (r"(?:витамин b-?12|витамин b12|кобаламин)[^\d\n,]{0,25}?([\d.,]+)\s*(?:пг/мл|pg/ml)?", 1.0),
        # English
        (r"(?:vitamin ?b-?12|b12|cobalamin|cyanocobalamin)[^\d\n,]{0,25}?([\d.,]+)\s*(?:pg/ml|pmol/l)?", 1.0),
        (r"b-?12[^\d\n,]{0,15}?([\d.,]+)", 1.0),
    ]),

    # ── Ferritin ──────────────────────────────────────────────────────────────
    ("ferritin", [
        # Russian ng/mL = same unit
        (r"ферритин[^\d\n,]{0,20}?([\d.,]+)\s*(?:нг/мл|мкг/л|ng/ml|μg/l)?", 1.0),
        # English
        (r"ferritin[^\d\n,]{0,20}?([\d.,]+)\s*(?:ng/ml|μg/l|ug/l)?", 1.0),
    ]),

    # ── TSH ───────────────────────────────────────────────────────────────────
    ("tsh", [
        # Russian: ТТГ / тиреотропный гормон — same unit (мкМЕ/мл = μIU/mL)
        (r"(?:ттг|тиреотропный гормон)[^\d\n,]{0,25}?([\d.,]+)\s*(?:мкме/мл|мме/л|мЕд/л|мku/ml)?", 1.0),
        # English
        (r"(?:tsh|thyroid stimulating hormone|thyrotropin)[^\d\n,]{0,25}?([\d.,]+)\s*(?:miu/l|uiu/ml|μiu/ml)?", 1.0),
    ]),

    # ── Testosterone ──────────────────────────────────────────────────────────
    ("testosterone", [
        # Russian nmol/L → ng/dL
        (r"тестостерон[^\d\n,]{0,20}?([\d.,]+)\s*нмоль/л", NMOL_TEST),
        (r"(?:тестостерон|testosterone)[^\d\n,]{0,20}?([\d.,]+)\s*(?:нмоль/л|nmol/l)", NMOL_TEST),
        # Russian/English ng/mL (same as DB ng/dL range — kept as-is, bounds handle it)
        (r"тестостерон[^\d\n,]{0,20}?([\d.,]+)\s*(?:нг/мл|ng/ml)", 1.0),
        # English ng/dL
        (r"testosterone[^\d\n,]{0,20}?([\d.,]+)\s*(?:ng/dl|ng/ml|nmol/l)?", 1.0),
        (r"total testosterone[^\d\n,]{0,20}?([\d.,]+)", 1.0),
    ]),

    # ── DHEA-S ────────────────────────────────────────────────────────────────
    ("dhea_s", [
        # Russian μmol/L → μg/dL
        (r"(?:дгэа-?с(?:ульфат)?|дэа-с)[^\d\n,]{0,25}?([\d.,]+)\s*мкмоль/л", UMOL_DHEAS),
        (r"(?:дгэа|dhea)[^\d\n,]{0,20}?([\d.,]+)\s*(?:мкмоль/л|umol/l|μmol/l)", UMOL_DHEAS),
        # Russian μg/dL (same unit)
        (r"(?:дгэа-?с|дэа-с)[^\d\n,]{0,25}?([\d.,]+)\s*(?:мкг/дл|μg/dl)", 1.0),
        # English
        (r"(?:dhea-?s(?:ulfate)?|dehydroepiandrosterone)[^\d\n,]{0,25}?([\d.,]+)\s*(?:μg/dl|ug/dl|nmol/l)?", 1.0),
    ]),

    # ── IGF-1 ─────────────────────────────────────────────────────────────────
    ("igf1", [
        # Russian ng/mL = same unit
        (r"(?:ифр-?1|инсулиноподобный фактор роста)[^\d\n,]{0,30}?([\d.,]+)\s*(?:нг/мл|ng/ml)?", 1.0),
        # English
        (r"(?:igf-?1|insulin.like growth factor)[^\d\n,]{0,25}?([\d.,]+)\s*(?:ng/ml|μg/l)?", 1.0),
    ]),

    # ── Homocysteine ──────────────────────────────────────────────────────────
    ("homocysteine", [
        # Russian μmol/L = same unit
        (r"гомоцистеин[^\d\n,]{0,20}?([\d.,]+)\s*(?:мкмоль/л|μmol/l|umol/l)?", 1.0),
        # English
        (r"homocysteine[^\d\n,]{0,20}?([\d.,]+)\s*(?:μmol/l|umol/l)?", 1.0),
    ]),

    # ── Insulin ───────────────────────────────────────────────────────────────
    ("insulin", [
        # Russian μIU/mL = same unit
        (r"инсулин[^\d\n,]{0,20}?([\d.,]+)\s*(?:мкме/мл|мku/ml|мкед/мл)?", 1.0),
        # English
        (r"(?:fasting )?insulin[^\d\n,]{0,20}?([\d.,]+)\s*(?:μiu/ml|uiu/ml|pmol/l)?", 1.0),
    ]),

    # ── Uric acid ─────────────────────────────────────────────────────────────
    ("uric_acid", [
        # Russian mmol/L → mg/dL
        (r"мочевая кислота[^\d\n,]{0,20}?([\d.,]+)\s*ммоль/л", MMOL_URIC),
        (r"(?:мочевая кислота|uric acid)[^\d\n,]{0,20}?([\d.,]+)\s*(?:ммоль/л|mmol/l)", MMOL_URIC),
        # Russian μmol/L → mg/dL (μmol/L × 0.01681)
        (r"мочевая кислота[^\d\n,]{0,20}?([\d.,]+)\s*мкмоль/л", 0.01681),
        # English mg/dL
        (r"uric acid[^\d\n,]{0,20}?([\d.,]+)\s*(?:mg/dl|μmol/l)?", 1.0),
    ]),

    # ── Albumin ───────────────────────────────────────────────────────────────
    ("albumin", [
        # Russian g/L → g/dL
        (r"альбумин[^\d\n,]{0,20}?([\d.,]+)\s*г/л", GL_ALB),
        (r"(?:альбумин|albumin)[^\d\n,]{0,20}?([\d.,]+)\s*(?:г/л|g/l)", GL_ALB),
        # Russian/English g/dL
        (r"(?:альбумин|albumin)[^\d\n,]{0,20}?([\d.,]+)\s*(?:г/дл|g/dl)", 1.0),
        # English fallback
        (r"albumin[^\d\n,]{0,20}?([\d.,]+)\s*(?:g/dl|g/l)?", 1.0),
    ]),

    # ── HRV / Heart rate ──────────────────────────────────────────────────────
    ("hrv_ms", [
        (r"(?:hrv|heart rate variability|вариабельность сердечного ритма)[^\d\n,]{0,25}?([\d.,]+)\s*(?:ms|мс)?", 1.0),
    ]),

    # ── Resting heart rate ────────────────────────────────────────────────────
    ("resting_hr", [
        (r"(?:resting (?:heart )?(?:rate|hr)|пульс в покое|частота пульса в покое)[^\d\n,]{0,20}?([\d.,]+)\s*(?:bpm|уд/мин)?", 1.0),
        (r"resting (?:heart )?(?:rate|hr)[^\d\n,]{0,15}?([\d.,]+)\s*(?:bpm)?", 1.0),
    ]),

    # ── Hemoglobin ────────────────────────────────────────────────────────────
    ("hemoglobin", [
        # Russian g/dL or g/L
        (r"гемоглобин[^\d\n,]{0,20}?([\d.,]+)\s*г/л", GL_ALB),   # g/L → g/dL
        (r"(?:гемоглобин|hemoglobin)[^\d\n,]{0,20}?([\d.,]+)\s*(?:г/дл|g/dl)", 1.0),
        (r"hemoglobin[^\d\n,]{0,20}?([\d.,]+)\s*(?:g/dl|g/l)?", 1.0),
        (r"гемоглобин[^\d\n,]{0,20}?([\d.,]+)", 1.0),
    ]),

    # ── WBC (Leukocytes) ──────────────────────────────────────────────────────
    ("wbc", [
        # Russian ×10⁹/л = ×10³/μL (same numeric value)
        (r"лейкоцит[ыа][^\d\n,]{0,20}?([\d.,]+)\s*(?:×\s*10[⁹9]/л|\*10\^9/л|10\^9/л)?", 1.0),
        (r"wbc[^\d\n,]{0,15}?([\d.,]+)\s*(?:10[³3]/[μu]l|×10[³3])?", 1.0),
        (r"white blood cells?[^\d\n,]{0,20}?([\d.,]+)", 1.0),
    ]),

    # ── Neutrophils ───────────────────────────────────────────────────────────
    ("neutrophils", [
        # Russian (absolute count)
        (r"нейтрофил[ыа][^\d\n,]{0,30}?абс[^\d\n,]{0,15}?([\d.,]+)", 1.0),
        (r"нейтрофил[ыа][^\d\n,]{0,20}?([\d.,]+)\s*(?:×\s*10[⁹9]/л)?", 1.0),
        (r"neutrophils?[^\d\n,]{0,25}?([\d.,]+)", 1.0),
    ]),

    # ── Lymphocytes ───────────────────────────────────────────────────────────
    ("lymphocytes", [
        # Russian (absolute count)
        (r"лимфоцит[ыа][^\d\n,]{0,30}?абс[^\d\n,]{0,15}?([\d.,]+)", 1.0),
        (r"лимфоцит[ыа][^\d\n,]{0,20}?([\d.,]+)\s*(?:×\s*10[⁹9]/л)?", 1.0),
        (r"lymphocytes?[^\d\n,]{0,25}?([\d.,]+)", 1.0),
    ]),

    # ── RBC (Erythrocytes) ────────────────────────────────────────────────────
    ("rbc", [
        # Russian ×10¹²/л = ×10⁶/μL (same numeric value)
        (r"эритроцит[ыа][^\d\n,]{0,20}?([\d.,]+)\s*(?:×\s*10[¹1][²2]/л)?", 1.0),
        (r"rbc[^\d\n,]{0,15}?([\d.,]+)", 1.0),
        (r"red blood cells?[^\d\n,]{0,20}?([\d.,]+)", 1.0),
    ]),

    # ── Platelets ─────────────────────────────────────────────────────────────
    ("platelets", [
        # Russian ×10⁹/л = ×10³/μL
        (r"тромбоцит[ыа][^\d\n,]{0,20}?([\d.,]+)\s*(?:×\s*10[⁹9]/л)?", 1.0),
        (r"platelets?[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        (r"plt[^\d\n,]{0,10}?([\d.,]+)", 1.0),
    ]),

    # ── Hematocrit ────────────────────────────────────────────────────────────
    ("hematocrit", [
        (r"гематокрит[^\d\n,]{0,20}?([\d.,]+)\s*%?", 1.0),
        (r"hematocrit[^\d\n,]{0,20}?([\d.,]+)\s*%?", 1.0),
        (r"hct[^\d\n,]{0,10}?([\d.,]+)", 1.0),
    ]),

    # ── Systolic BP ───────────────────────────────────────────────────────────
    ("systolic_bp", [
        # Russian: АД систолическое / АД сист
        (r"(?:ад сист(?:олическое)?|систолическое (?:ад|давление))[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        (r"systolic[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        # BP format "120/80" — capture systolic
        (r"(?:ад|blood pressure|bp)[^\d\n,]{0,15}?([\d]{2,3})/[\d]{2,3}", 1.0),
    ]),

    # ── Diastolic BP ──────────────────────────────────────────────────────────
    ("diastolic_bp", [
        (r"(?:ад диаст(?:олическое)?|диастолическое (?:ад|давление))[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        (r"diastolic[^\d\n,]{0,20}?([\d.,]+)", 1.0),
        # BP format "120/80" — capture diastolic
        (r"(?:ад|blood pressure|bp)[^\d\n,]{0,15}?[\d]{2,3}/([\d]{2,3})", 1.0),
    ]),
]

# ── Safety bounds for extracted values (sanity filter) ─────────────────────────
# All values in DB-native units (mg/dL for metabolic markers, etc.)
BIOMARKER_BOUNDS: dict[str, tuple[float, float]] = {
    "crp":            (0,    200),
    "glucose":        (40,   600),
    "hba1c":          (3,    20),
    "cholesterol_total": (50, 600),
    "cholesterol_hdl":   (10, 200),
    "cholesterol_ldl":   (10, 500),
    "triglycerides":  (20,  3000),
    "vitamin_d":      (2,   200),
    "vitamin_b12":    (50,  2000),
    "ferritin":       (1,   5000),
    "tsh":            (0.01, 100),
    "testosterone":   (1,   2000),
    "dhea_s":         (5,   1500),
    "igf1":           (10,  1000),
    "homocysteine":   (2,   200),
    "insulin":        (0.5, 300),
    "uric_acid":      (1,   25),
    "albumin":        (1,   8),
    "hrv_ms":         (1,   300),
    "resting_hr":     (25,  220),
    "hemoglobin":     (5,   25),
    "wbc":            (1,   100),
    "neutrophils":    (0.5, 20),
    "lymphocytes":    (0.2, 15),
    "rbc":            (2,   8),
    "platelets":      (20,  1500),
    "hematocrit":     (10,  65),
    "systolic_bp":    (60,  250),
    "diastolic_bp":   (30,  160),
}


def _extract_text_pypdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF using pypdf."""
    if not HAS_PYPDF:
        return ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n".join(pages)
    except Exception as e:
        log.warning(f"pypdf extraction failed: {e}")
        return ""


def _extract_text_pdfplumber(pdf_bytes: bytes) -> str:
    """Extract text from PDF using pdfplumber (better for tables)."""
    if not HAS_PDFPLUMBER:
        return ""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages = []
            for page in pdf.pages:
                text = page.extract_text() or ""
                # Also extract tables
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        if row:
                            text += "\n" + " ".join(str(c or "") for c in row)
                pages.append(text)
        return "\n".join(pages)
    except Exception as e:
        log.warning(f"pdfplumber extraction failed: {e}")
        return ""


def _normalize_text(text: str) -> str:
    """Normalize whitespace and unicode for consistent parsing.

    Uses NFKC so that:
    - Latin ligatures (ﬁ → fi) and superscripts are normalised.
    - Cyrillic characters remain in fully-composed form (no stray combining marks).
    Decimal commas used by Russian labs are preserved here and resolved
    per-match inside _parse_biomarkers.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.lower()


def _is_russian(text: str) -> bool:
    """Return True if the text contains a significant amount of Cyrillic characters."""
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    return cyrillic > 20


def _parse_value(raw: str, factor: float) -> Optional[float]:
    """Convert a raw matched string (possibly with Russian comma decimal) to float."""
    cleaned = raw.strip().replace(",", ".")
    # Guard against thousand-separator artefacts like "1.234.5"
    if cleaned.count(".") > 1:
        # Keep only the last dot as decimal separator
        parts = cleaned.rsplit(".", 1)
        cleaned = parts[0].replace(".", "") + "." + parts[1]
    try:
        return float(cleaned) * factor
    except ValueError:
        return None


def _parse_biomarkers(text: str) -> dict[str, float]:
    """Apply regex patterns to extract biomarker values from lab text."""
    results: dict[str, float] = {}
    for field, pattern_list in BIOMARKER_PATTERNS:
        if field in results:
            continue  # already found from a higher-priority entry
        for pattern, factor in pattern_list:
            try:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for raw_match in matches:
                    val = _parse_value(raw_match, factor)
                    if val is None:
                        continue
                    lo, hi = BIOMARKER_BOUNDS.get(field, (0, 99999))
                    if lo <= val <= hi:
                        results[field] = round(val, 2)
                        break
                if field in results:
                    break  # skip remaining patterns for this field
            except re.error:
                log.debug(f"Invalid regex for field {field}: {pattern}")
                continue
    return results


def _extract_patient_info(text: str) -> dict:
    """Extract patient name, report date, and lab name from the report.

    Handles both English and Russian date formats and lab names.
    """
    info: dict = {}

    # ── Date ────────────────────────────────────────────────────────────────
    date_match = re.search(
        r"(?:"
        # English: Date: 01/15/2024 or 2024-01-15
        r"(?:date|collected|received|reported)[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})"
        r"|"
        # Russian: Дата: 15.01.2024 or 15/01/2024
        r"(?:дата|выдан|принят|выполнен)[:\s]+(\d{1,2}[./]\d{1,2}[./]\d{2,4})"
        r"|"
        # Bare ISO date
        r"(\d{4}-\d{2}-\d{2})"
        r")",
        text, re.IGNORECASE
    )
    if date_match:
        info["report_date"] = next(g for g in date_match.groups() if g)

    # ── Patient name ─────────────────────────────────────────────────────────
    # English: "Patient: John Smith"
    name_en = re.search(
        r"(?:patient|name)[:\s]+([A-Z][a-z]+ [A-Z][a-z]+)",
        text, re.IGNORECASE
    )
    if name_en:
        info["patient_name"] = name_en.group(1)
    else:
        # Russian: "Пациент: Иванов Иван Иванович" or "ФИО: ..."
        name_ru = re.search(
            r"(?:пациент|фио|ф\.и\.о)[:\s]+([\u0400-\u04ff][^\n]{3,50})",
            text, re.IGNORECASE
        )
        if name_ru:
            info["patient_name"] = name_ru.group(1).strip()

    # ── Lab name ──────────────────────────────────────────────────────────────
    known_labs_en = [
        "Quest Diagnostics", "LabCorp", "BioReference", "NHS", "Mayo Clinic",
        "ARUP Laboratories", "Sonic Healthcare", "Eurofins",
    ]
    known_labs_ru = [
        "Инвитро", "Гемотест", "КДЛ", "Хеликс", "Ситилаб", "Лаборатория Буткалюка",
        "Медси", "Юнилаб", "Ассута", "ЦНИИ эпидемиологии",
    ]
    text_lower = text.lower()
    for lab in known_labs_en + known_labs_ru:
        if lab.lower() in text_lower:
            info["lab_name"] = lab
            break

    return info


def parse_lab_pdf(pdf_bytes: bytes) -> dict:
    """
    Main entry point: parse a lab report PDF and extract biomarker values.

    Supports English and Russian language lab reports.
    Russian-specific handling:
      - Cyrillic biomarker names matched via dedicated regex patterns.
      - mmol/L values converted to mg/dL where required (glucose ×18.016,
        cholesterol ×38.67, triglycerides ×88.57, uric acid ×16.81, etc.).
      - Comma decimal separators (e.g. "5,4") resolved per captured group.
      - Russian date formats (DD.MM.YYYY) and lab names recognised.

    Returns::

        {
            "biomarkers": {field: value, ...},
            "patient_info": {...},
            "raw_text_preview": "first 600 chars...",
            "extraction_method": "pdfplumber|pypdf",
            "fields_found": 12,
            "confidence": "high|medium|low",
            "language": "ru|en|unknown",
        }
    """
    # Try pdfplumber first (better table handling), fall back to pypdf
    text = _extract_text_pdfplumber(pdf_bytes)
    method = "pdfplumber"
    if len(text.strip()) < 50:
        text = _extract_text_pypdf(pdf_bytes)
        method = "pypdf"

    if not text.strip():
        return {
            "error": (
                "Could not extract text from PDF. "
                "The file may be image-only (scanned). "
                "Please upload a text-based lab report."
            ),
            "biomarkers": {},
            "fields_found": 0,
        }

    language = "ru" if _is_russian(text) else "en"
    normalized = _normalize_text(text)
    biomarkers = _parse_biomarkers(normalized)
    patient_info = _extract_patient_info(text)

    n = len(biomarkers)
    confidence = "high" if n >= 6 else "medium" if n >= 3 else "low"

    return {
        "biomarkers": biomarkers,
        "patient_info": patient_info,
        "raw_text_preview": text[:600].strip(),
        "extraction_method": method,
        "fields_found": n,
        "confidence": confidence,
        "language": language,
        "message": (
            f"Extracted {n} biomarker value(s)"
            + (f" from {'Russian' if language == 'ru' else 'English'} report" if language != "unknown" else "")
            + ". "
            + (
                "Review and correct any values before saving."
                if n > 0 else
                "No standard biomarker values found — please enter values manually."
            )
        ),
    }


def parse_lab_pdf_path(path: str | Path) -> dict:
    """Parse from a file path."""
    data = Path(path).read_bytes()
    return parse_lab_pdf(data)
