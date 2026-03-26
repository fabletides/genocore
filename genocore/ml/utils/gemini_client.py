"""
GenoCore — Gemini API client.
Wraps Google's Gemini 1.5 Flash model for the AI Copilot.

Usage:
  Set GEMINI_API_KEY in your environment or .env file.
  Then call: ask_copilot(user_message, context_dict) -> str
"""
from __future__ import annotations
import os
import json
import logging
import urllib.request
import urllib.error
from typing import Optional

log = logging.getLogger("genocore.gemini")

# ── Paste your key here OR set GEMINI_API_KEY environment variable ─────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "PASTE_YOUR_GEMINI_API_KEY_HERE")

GEMINI_MODEL   = "gemini-2.5-flash"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key={{key}}"
)

MAX_OUTPUT_TOKENS = 600
TEMPERATURE       = 0.4   # lower = more factual / less creative

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are GenoCore AI Copilot — a precision health assistant embedded inside the GenoCore longevity platform.

Your role:
- Interpret the user's biomarker data, genetic profile, supplement formula, and risk scores
- Give concise, evidence-based, actionable guidance
- Always ground your answers in the user's ACTUAL numbers provided in the context
- Never invent biomarker values — only reference what is given
- Be direct and specific, not generic
- Use plain language; avoid unnecessary jargon
- Keep responses under 200 words unless the question genuinely requires more detail
- Always end with one concrete next step the user can take

Regulatory disclaimer (include briefly when discussing risk or diagnosis):
These are AI-generated insights for wellness purposes only. Not medical advice. Consult a physician for clinical decisions.

Tone: warm, intelligent, data-driven. Like a knowledgeable friend who has reviewed your labs."""


def _is_configured() -> bool:
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != "PASTE_YOUR_GEMINI_API_KEY_HERE"


def _build_context_block(context: dict) -> str:
    """Format the user's health data as a readable context block for the prompt."""
    lines = ["=== USER HEALTH CONTEXT ==="]

    if context.get("profile"):
        p = context["profile"]
        lines.append(f"Profile: age={p.get('age','?')}, sex={'F' if p.get('sex')==0 else 'M'}, BMI={p.get('bmi','?')}")
        if p.get("mthfr_status"):
            lines.append(f"Genetics: MTHFR status={p['mthfr_status']}, VDR status={p.get('vdr_status','?')}, "
                         f"CVD PRS={p.get('prs_cvd','?')}, T2D PRS={p.get('prs_t2d','?')}")

    if context.get("biomarkers"):
        b = context["biomarkers"]
        bm_lines = []
        fields = [
            ("crp", "hsCRP", "mg/L"), ("glucose", "Glucose", "mg/dL"),
            ("hba1c", "HbA1c", "%"), ("cholesterol_total", "Total Chol", "mg/dL"),
            ("cholesterol_hdl", "HDL", "mg/dL"), ("cholesterol_ldl", "LDL", "mg/dL"),
            ("triglycerides", "Triglycerides", "mg/dL"), ("vitamin_d", "Vitamin D", "ng/mL"),
            ("vitamin_b12", "Vitamin B12", "pg/mL"), ("ferritin", "Ferritin", "ng/mL"),
            ("tsh", "TSH", "mIU/L"), ("testosterone", "Testosterone", "ng/dL"),
            ("homocysteine", "Homocysteine", "μmol/L"), ("insulin", "Insulin", "μIU/mL"),
            ("albumin", "Albumin", "g/dL"),
        ]
        for key, label, unit in fields:
            val = b.get(key)
            if val is not None:
                bm_lines.append(f"{label}: {val} {unit}")
        if bm_lines:
            lines.append("Latest biomarkers: " + " | ".join(bm_lines))

    if context.get("ml_result"):
        ml = context["ml_result"]
        parts = []
        if ml.get("bio_age") is not None:
            parts.append(f"BioAge={ml['bio_age']} (delta={ml.get('aging_delta','?')}, velocity={ml.get('aging_velocity','?')}x)")
        if ml.get("risk_score") is not None:
            parts.append(f"composite_risk={round(ml['risk_score']*100,1)}% ({ml.get('risk_tier','?')} tier)")
        if parts:
            lines.append("ML results: " + " | ".join(parts))

    if context.get("formula"):
        f = context["formula"]
        score = f.get("formula_score")
        dosages = f.get("dosages", {})
        top = list(dosages.items())[:6]
        if top:
            lines.append(f"Active formula (score={score}): " +
                         " | ".join(f"{k.replace('_mg','').replace('_iu','').replace('_mcg','')}: {round(v)}" for k,v in top))

    if context.get("risk_detail"):
        rd = context["risk_detail"].get("risk_scores", {})
        high_risks = [(c, round(v["probability"]*100,1)) for c,v in rd.items() if v.get("probability",0) > 0.2]
        if high_risks:
            lines.append("Elevated risks: " + ", ".join(f"{c.replace('_risk','')}: {p}%" for c,p in high_risks))

    lines.append("=== END CONTEXT ===")
    return "\n".join(lines)


def ask_copilot(
    user_message: str,
    context: dict,
    conversation_history: Optional[list[dict]] = None,
) -> str:
    """
    Send a message to Gemini 1.5 Flash with full health context.

    Args:
        user_message: The user's question
        context: Dict with keys: profile, biomarkers, ml_result, formula, risk_detail
        conversation_history: List of {"role": "user"|"model", "parts": [{"text": "..."}]}

    Returns:
        AI response string
    """
    if not _is_configured():
        return (
            "Gemini API key not configured. "
            "Set GEMINI_API_KEY in your .env file or in ml/utils/gemini_client.py. "
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )

    context_block = _build_context_block(context)
    full_user_message = f"{context_block}\n\nUser question: {user_message}"

    # Build conversation contents
    contents = []

    # Add previous turns (keep last 6 to avoid huge payloads)
    if conversation_history:
        for turn in conversation_history[-6:]:
            contents.append(turn)

    # Add the current user message with embedded context
    contents.append({
        "role": "user",
        "parts": [{"text": full_user_message}]
    })

    payload = {
        "system_instruction": {
            "parts": [{"text": SYSTEM_PROMPT}]
        },
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": MAX_OUTPUT_TOKENS,
            "temperature": TEMPERATURE,
            "topP": 0.8,
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH",        "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",  "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT",  "threshold": "BLOCK_ONLY_HIGH"},
        ],
    }

    url = GEMINI_ENDPOINT.format(key=GEMINI_API_KEY)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        log.error(f"Gemini HTTP error {e.code}: {error_body[:300]}")
        if e.code == 400:
            return "Request error — the message may have triggered a safety filter. Please rephrase."
        if e.code == 401 or e.code == 403:
            return "Gemini API key is invalid or has expired. Please check your GEMINI_API_KEY."
        if e.code == 429:
            return "Gemini rate limit reached. Please wait a moment and try again."
        return f"Gemini API error {e.code}. Check server logs for details."
    except urllib.error.URLError as e:
        log.error(f"Gemini network error: {e}")
        return "Network error reaching Gemini API. Check your internet connection."
    except Exception as e:
        log.exception(f"Unexpected Gemini error: {e}")
        return "Unexpected error contacting Gemini API. Check server logs."

    # Parse response
    try:
        candidates = data.get("candidates", [])
        if not candidates:
            # Check for prompt feedback (blocked)
            feedback = data.get("promptFeedback", {})
            block_reason = feedback.get("blockReason", "")
            if block_reason:
                return f"Response blocked by Gemini safety filter ({block_reason}). Please rephrase."
            return "No response generated. Please try again."

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason", "")

        if finish_reason == "SAFETY":
            return "Response flagged by safety filter. Please rephrase your question."

        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        return text if text else "Empty response from Gemini. Please try again."

    except (KeyError, IndexError, TypeError) as e:
        log.error(f"Gemini response parse error: {e} | data: {str(data)[:300]}")
        return "Error parsing Gemini response. Please try again."
