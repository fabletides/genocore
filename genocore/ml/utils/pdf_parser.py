"""
GenoCore PDF Lab Report Parser.
Extracts biomarker values from uploaded lab PDF files using
pypdf text extraction + regex pattern matching against known lab formats.
Supports: standard lab panels, Quest, LabCorp, NHS, and generic formats.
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

# ── Biomarker extraction rules ─────────────────────────────────────────────────
# Each entry: (db_field, [regex_patterns], unit_conversion_factor)
# Patterns match: "marker name ... value" with optional units
BIOMARKER_PATTERNS: list[tuple[str, list[str], float]] = [
    # CRP / hsCRP
    ("crp", [
        r"(?:hs-?crp|c[- ]?reactive protein|high.sensitivity crp)[^\d]*?([\d.]+)\s*(?:mg/l|mg/dl|mg/L)?",
        r"crp[^\d\n]{0,30}?([\d.]+)\s*(?:mg/l|mg/dl)?",
    ], 1.0),

    # Glucose
    ("glucose", [
        r"(?:fasting )?glucose[^\d\n]{0,25}?([\d.]+)\s*(?:mg/dl|mmol/l)?",
        r"blood glucose[^\d\n]{0,20}?([\d.]+)",
        r"glucose,? ?(?:fasting|plasma|serum)?[^\d\n]{0,20}?([\d.]+)",
    ], 1.0),

    # HbA1c
    ("hba1c", [
        r"(?:hba1c|hemoglobin a1c|glycated haemoglobin|hb ?a1c)[^\d\n]{0,20}?([\d.]+)\s*%?",
        r"a1c[^\d\n]{0,15}?([\d.]+)",
    ], 1.0),

    # Total Cholesterol
    ("cholesterol_total", [
        r"(?:total )?cholesterol,? ?(?:total)?[^\d\n]{0,20}?([\d.]+)\s*(?:mg/dl|mmol/l)?",
        r"chol(?:esterol)?[^\d\n]{0,15}?([\d.]+)",
    ], 1.0),

    # HDL
    ("cholesterol_hdl", [
        r"(?:hdl[- ]?(?:cholesterol|chol)?|high.density)[^\d\n]{0,25}?([\d.]+)",
        r"hdl[^\d\n]{0,10}?([\d.]+)",
    ], 1.0),

    # LDL
    ("cholesterol_ldl", [
        r"(?:ldl[- ]?(?:cholesterol|chol)?|low.density)[^\d\n]{0,25}?([\d.]+)",
        r"ldl[^\d\n]{0,10}?([\d.]+)",
    ], 1.0),

    # Triglycerides
    ("triglycerides", [
        r"triglycerides?[^\d\n]{0,20}?([\d.]+)",
        r"trig(?:lycerides?)?[^\d\n]{0,15}?([\d.]+)",
    ], 1.0),

    # Vitamin D
    ("vitamin_d", [
        r"(?:25-?oh[- ]?(?:vitamin ?)?d|vitamin ?d[,\s]+25[- ]?oh|25-hydroxyvitamin)[^\d\n]{0,30}?([\d.]+)",
        r"vit(?:amin)? ?d[^\d\n]{0,20}?([\d.]+)\s*(?:ng/ml|nmol/l)?",
    ], 1.0),

    # Vitamin B12
    ("vitamin_b12", [
        r"(?:vitamin ?b-?12|b12|cobalamin|cyanocobalamin)[^\d\n]{0,25}?([\d.]+)\s*(?:pg/ml|pmol/l)?",
        r"b-?12[^\d\n]{0,15}?([\d.]+)",
    ], 1.0),

    # Ferritin
    ("ferritin", [
        r"ferritin[^\d\n]{0,20}?([\d.]+)\s*(?:ng/ml|μg/l|ug/l)?",
    ], 1.0),

    # TSH
    ("tsh", [
        r"(?:tsh|thyroid stimulating hormone|thyrotropin)[^\d\n]{0,25}?([\d.]+)\s*(?:miu/l|uiu/ml|μiu/ml)?",
    ], 1.0),

    # Testosterone
    ("testosterone", [
        r"testosterone[^\d\n]{0,20}?([\d.]+)\s*(?:ng/dl|ng/ml|nmol/l)?",
        r"total testosterone[^\d\n]{0,20}?([\d.]+)",
    ], 1.0),

    # DHEA-S
    ("dhea_s", [
        r"(?:dhea-?s(?:ulfate)?|dehydroepiandrosterone)[^\d\n]{0,25}?([\d.]+)\s*(?:μg/dl|ug/dl|nmol/l)?",
    ], 1.0),

    # IGF-1
    ("igf1", [
        r"(?:igf-?1|insulin.like growth factor)[^\d\n]{0,25}?([\d.]+)\s*(?:ng/ml|μg/l)?",
    ], 1.0),

    # Homocysteine
    ("homocysteine", [
        r"homocysteine[^\d\n]{0,20}?([\d.]+)\s*(?:μmol/l|umol/l)?",
    ], 1.0),

    # Insulin
    ("insulin", [
        r"(?:fasting )?insulin[^\d\n]{0,20}?([\d.]+)\s*(?:μiu/ml|uiu/ml|pmol/l)?",
    ], 1.0),

    # Uric acid
    ("uric_acid", [
        r"uric acid[^\d\n]{0,20}?([\d.]+)\s*(?:mg/dl|μmol/l)?",
    ], 1.0),

    # Albumin
    ("albumin", [
        r"albumin[^\d\n]{0,20}?([\d.]+)\s*(?:g/dl|g/l)?",
    ], 1.0),

    # HRV / Heart rate
    ("hrv_ms", [
        r"(?:hrv|heart rate variability)[^\d\n]{0,20}?([\d.]+)\s*(?:ms)?",
    ], 1.0),

    # Resting heart rate
    ("resting_hr", [
        r"resting (?:heart )?(?:rate|hr)[^\d\n]{0,15}?([\d.]+)\s*(?:bpm)?",
    ], 1.0),
]

# ── Safety bounds for extracted values (sanity filter) ─────────────────────────
BIOMARKER_BOUNDS = {
    "crp": (0, 200),
    "glucose": (40, 600),
    "hba1c": (3, 20),
    "cholesterol_total": (50, 600),
    "cholesterol_hdl": (10, 200),
    "cholesterol_ldl": (10, 500),
    "triglycerides": (20, 3000),
    "vitamin_d": (2, 200),
    "vitamin_b12": (50, 2000),
    "ferritin": (1, 5000),
    "tsh": (0.01, 100),
    "testosterone": (1, 2000),
    "dhea_s": (5, 1500),
    "igf1": (10, 1000),
    "homocysteine": (2, 200),
    "insulin": (0.5, 300),
    "uric_acid": (1, 25),
    "albumin": (1, 8),
    "hrv_ms": (1, 300),
    "resting_hr": (25, 220),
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
    """Normalize whitespace and unicode for consistent parsing."""
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.lower()


def _parse_biomarkers(text: str) -> dict[str, float]:
    """Apply regex patterns to extract biomarker values from lab text."""
    results = {}
    for field, patterns, factor in BIOMARKER_PATTERNS:
        for pattern in patterns:
            try:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    # Take first plausible numeric match
                    for match in matches:
                        try:
                            val = float(match) * factor
                            lo, hi = BIOMARKER_BOUNDS.get(field, (0, 99999))
                            if lo <= val <= hi:
                                results[field] = round(val, 2)
                                break
                        except ValueError:
                            continue
                if field in results:
                    break  # Found it, skip remaining patterns for this field
            except re.error:
                continue
    return results


def _extract_patient_info(text: str) -> dict:
    """Try to extract patient name, date, lab name from report."""
    info = {}
    # Date patterns
    date_match = re.search(
        r"(?:date|collected|received|reported)[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
        text, re.IGNORECASE
    )
    if date_match:
        info["report_date"] = date_match.group(1)

    # Patient name
    name_match = re.search(
        r"(?:patient|name)[:\s]+([A-Z][a-z]+ [A-Z][a-z]+)",
        text, re.IGNORECASE
    )
    if name_match:
        info["patient_name"] = name_match.group(1)

    # Lab name
    for lab in ["Quest Diagnostics", "LabCorp", "BioReference", "NHS", "Mayo Clinic",
                "ARUP Laboratories", "Sonic Healthcare", "Eurofins"]:
        if lab.lower() in text.lower():
            info["lab_name"] = lab
            break

    return info


def parse_lab_pdf(pdf_bytes: bytes) -> dict:
    """
    Main entry point: parse a lab report PDF and extract biomarker values.

    Returns:
        {
            "biomarkers": {field: value, ...},
            "patient_info": {...},
            "raw_text_preview": "first 500 chars...",
            "extraction_method": "pdfplumber|pypdf",
            "fields_found": 12,
            "confidence": "high|medium|low"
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
            "error": "Could not extract text from PDF. File may be image-only (scanned). Please upload a text-based lab report.",
            "biomarkers": {},
            "fields_found": 0,
        }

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
        "message": (
            f"Extracted {n} biomarker value(s). " +
            ("Review and correct any values before saving." if n > 0 else
             "No standard biomarker values found — please enter values manually.")
        ),
    }


def parse_lab_pdf_path(path: str | Path) -> dict:
    """Parse from a file path."""
    data = Path(path).read_bytes()
    return parse_lab_pdf(data)
