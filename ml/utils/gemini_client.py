"""
GenoCore — Gemini API client.
Three separate keys to prevent rate-limit conflicts between Formula and Copilot.

Configure in .env:
  GEMINI_KEY_COPILOT    — AI Copilot chat (POST /api/copilot/chat)
  GEMINI_KEY_FORMULA_1  — Formula effects, primary key
  GEMINI_KEY_FORMULA_2  — Formula effects, fallback key (auto-rotated on 429/quota)
  GEMINI_API_KEY        — Legacy single key (used if the above are not set)
"""
from __future__ import annotations
import os
import json
import logging
import threading
import urllib.request
import urllib.error
from typing import Optional

log = logging.getLogger("genocore.gemini")

# ── Model & endpoint ─────────────────────────────────────────────────────────
GEMINI_MODEL    = "gemini-2.5-flash"
_ENDPOINT       = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key={{key}}"
)
_PLACEHOLDER    = "PASTE_YOUR_GEMINI_API_KEY_HERE"

# ── Load keys (specific keys take priority; legacy key is the fallback) ───────
_legacy          = os.getenv("GEMINI_API_KEY", _PLACEHOLDER)
COPILOT_KEY      = os.getenv("GEMINI_KEY_COPILOT",   _legacy)
FORMULA_KEY_1    = os.getenv("GEMINI_KEY_FORMULA_1",  _legacy)
FORMULA_KEY_2    = os.getenv("GEMINI_KEY_FORMULA_2",  FORMULA_KEY_1)   # defaults to key 1

# ── Validation ───────────────────────────────────────────────────────────────
def _valid(key: str) -> bool:
    return bool(key) and key != _PLACEHOLDER and len(key) > 15

def _is_configured() -> bool:
    """Legacy check used by copilot.py — True if any key is set."""
    return _valid(COPILOT_KEY) or _valid(FORMULA_KEY_1)

def _is_copilot_configured() -> bool:
    return _valid(COPILOT_KEY)

def _is_formula_configured() -> bool:
    return _valid(FORMULA_KEY_1) or _valid(FORMULA_KEY_2)

# ── Formula key rotation (round-robins KEY_1 ↔ KEY_2 on each call) ───────────
_flock  = threading.Lock()
_fidx   = 0

def _next_formula_key() -> Optional[str]:
    """Return the next formula key, cycling between KEY_1 and KEY_2."""
    global _fidx
    keys = [k for k in [FORMULA_KEY_1, FORMULA_KEY_2] if _valid(k)]
    if not keys:
        return None
    with _flock:
        key  = keys[_fidx % len(keys)]
        _fidx = (_fidx + 1) % len(keys)
    return key

# ── System prompt (Copilot) ───────────────────────────────────────────────────
_COPILOT_SYSTEM = """You are GenoCore AI Copilot — a precision health assistant embedded inside the GenoCore longevity platform.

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


# ── Low-level HTTP helper ─────────────────────────────────────────────────────
def _call(
    api_key: str,
    contents: list,
    max_tokens: int = 600,
    system: Optional[str] = None,
) -> Optional[str]:
    """
    Single Gemini API call.
    Returns response text on success.
    Returns None on 429 / 503 (quota/rate-limit) — caller should retry with another key.
    Raises ValueError on auth errors (401/403).
    Raises on all other errors.
    """
    payload: dict = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": 0.3,
            "topP": 0.8,
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT",       "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH",       "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
        ],
    }
    if system:
        payload["system_instruction"] = {"parts": [{"text": system}]}

    url  = _ENDPOINT.format(key=api_key)
    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:200]
        if e.code in (429, 503):
            log.warning(f"Gemini quota/rate-limit on key ...{api_key[-6:]}: {err_body}")
            return None          # signal caller to try next key
        if e.code in (401, 403):
            raise ValueError(f"Gemini key ...{api_key[-6:]} is invalid or expired (HTTP {e.code})")
        if e.code == 400:
            log.error(f"Gemini 400 bad request: {err_body}")
            raise RuntimeError("Gemini rejected the request (400). Prompt may be too long.")
        raise RuntimeError(f"Gemini HTTP {e.code}: {err_body}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Network error reaching Gemini: {e}")

    candidates = data.get("candidates", [])
    if not candidates:
        feedback = data.get("promptFeedback", {}).get("blockReason", "")
        if feedback:
            raise RuntimeError(f"Gemini blocked response: {feedback}")
        return None

    parts = candidates[0].get("content", {}).get("parts", [])
    text  = "".join(p.get("text", "") for p in parts).strip()
    return text if text else None


# ── Context builder (shared) ──────────────────────────────────────────────────
def _build_context_block(context: dict) -> str:
    lines = ["=== USER HEALTH CONTEXT ==="]

    if context.get("profile"):
        p = context["profile"]
        lines.append(f"Profile: age={p.get('age','?')}, sex={'F' if p.get('sex')==0 else 'M'}, BMI={p.get('bmi','?')}")
        if p.get("mthfr_status"):
            lines.append(
                f"Genetics: MTHFR={p['mthfr_status']}, VDR={p.get('vdr_status','?')}, "
                f"CVD_PRS={p.get('prs_cvd','?')}, T2D_PRS={p.get('prs_t2d','?')}"
            )

    if context.get("biomarkers"):
        b = context["biomarkers"]
        bm_lines = []
        for key, label, unit in [
            ("crp","hsCRP","mg/L"), ("glucose","Glucose","mg/dL"),
            ("hba1c","HbA1c","%"), ("cholesterol_total","TotalChol","mg/dL"),
            ("cholesterol_hdl","HDL","mg/dL"), ("cholesterol_ldl","LDL","mg/dL"),
            ("triglycerides","TG","mg/dL"), ("vitamin_d","VitD","ng/mL"),
            ("vitamin_b12","B12","pg/mL"), ("ferritin","Ferritin","ng/mL"),
            ("tsh","TSH","mIU/L"), ("testosterone","Testo","ng/dL"),
            ("homocysteine","Hcy","μmol/L"), ("insulin","Insulin","μIU/mL"),
            ("albumin","Albumin","g/dL"),
        ]:
            val = b.get(key)
            if val is not None:
                bm_lines.append(f"{label}:{val}{unit}")
        if bm_lines:
            lines.append("Biomarkers: " + " | ".join(bm_lines))

    if context.get("ml_result"):
        ml = context["ml_result"]
        parts = []
        if ml.get("bio_age") is not None:
            parts.append(f"BioAge={ml['bio_age']} (Δ={ml.get('aging_delta','?')}, vel={ml.get('aging_velocity','?')}×)")
        if ml.get("risk_score") is not None:
            parts.append(f"risk={round(ml['risk_score']*100,1)}% ({ml.get('risk_tier','?')})")
        if parts:
            lines.append("ML: " + " | ".join(parts))

    if context.get("formula"):
        f = context["formula"]
        dosages = f.get("dosages", {})
        top = list(dosages.items())[:6]
        if top:
            lines.append(
                f"Formula(score={f.get('formula_score')}): " +
                " | ".join(f"{k.replace('_mg','').replace('_iu','').replace('_mcg','')}: {round(v)}" for k, v in top)
            )

    if context.get("risk_detail"):
        rd = context["risk_detail"].get("risk_scores", {})
        high = [(c, round(v["probability"]*100,1)) for c, v in rd.items() if v.get("probability",0) > 0.2]
        if high:
            lines.append("High risks: " + ", ".join(f"{c.replace('_risk','')}: {p}%" for c, p in high))

    lines.append("=== END CONTEXT ===")
    return "\n".join(lines)


# ── Public: AI Copilot ────────────────────────────────────────────────────────
def ask_copilot(
    user_message: str,
    context: dict,
    conversation_history: Optional[list[dict]] = None,
) -> str:
    """Chat endpoint — uses GEMINI_KEY_COPILOT."""
    if not _valid(COPILOT_KEY):
        return (
            "Gemini Copilot key not configured. "
            "Set GEMINI_KEY_COPILOT in your .env file. "
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )

    ctx_block    = _build_context_block(context)
    full_message = f"{ctx_block}\n\nUser question: {user_message}"

    contents = []
    if conversation_history:
        contents.extend(conversation_history[-6:])
    contents.append({"role": "user", "parts": [{"text": full_message}]})

    try:
        text = _call(COPILOT_KEY, contents, max_tokens=600, system=_COPILOT_SYSTEM)
        return text or "No response from Gemini. Please try again."
    except ValueError as e:
        return str(e)
    except RuntimeError as e:
        log.error(f"Copilot call failed: {e}")
        return f"Gemini error: {e}"
    except Exception as e:
        log.exception(f"Unexpected copilot error: {e}")
        return "Unexpected error contacting Gemini. Check server logs."


# ── Public: Formula effects ───────────────────────────────────────────────────
def ask_formula(prompt: str) -> Optional[str]:
    """
    Formula effects endpoint — uses GEMINI_KEY_FORMULA_1 / FORMULA_KEY_2.
    Automatically retries with the other key on 429 / quota exhaustion.
    Returns raw text or None if both keys fail.
    """
    if not _is_formula_configured():
        log.warning("No formula Gemini keys configured.")
        return None

    contents = [{"role": "user", "parts": [{"text": prompt}]}]

    # Try up to 3 times, rotating keys on rate-limit
    keys_tried: set[str] = set()
    for attempt in range(3):
        key = _next_formula_key()
        if key is None or key in keys_tried:
            break
        keys_tried.add(key)

        try:
            text = _call(key, contents, max_tokens=2000)
            if text:
                log.info(f"Formula Gemini OK on key ...{key[-6:]} (attempt {attempt+1})")
                return text
        except ValueError as e:
            log.error(f"Formula key ...{key[-6:]} auth error: {e}")
            continue
        except RuntimeError as e:
            log.error(f"Formula key ...{key[-6:]} call failed: {e}")
            return None
        except Exception as e:
            log.exception(f"Unexpected formula Gemini error: {e}")
            return None
        # _call returned None → quota/rate-limit, try next key
        log.info(f"Formula key ...{key[-6:]} rate-limited, rotating to next key")

    log.warning("All formula Gemini keys exhausted or rate-limited.")
    return None
