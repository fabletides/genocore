"""
AI Copilot router — backed by Google Gemini 1.5 Flash.
POST /api/copilot/chat    — contextual Q&A with full health data injected
GET  /api/copilot/insights — AI-ranked actionable insights (also Gemini-powered)
"""
from __future__ import annotations
import json
import logging
from typing import Optional, List

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, BiomarkerLog, MLResult, UserProfile
from ml.utils.gemini_client import ask_copilot, _is_configured, _is_copilot_configured

router = APIRouter()
log = logging.getLogger("genocore.copilot")

DISCLAIMER = (
    "AI-generated guidance for wellness purposes only. "
    "Not medical advice. Consult a licensed physician for clinical decisions."
)


class ChatMessage(BaseModel):
    role: str
    content: str

class CopilotIn(BaseModel):
    message: str
    conversation_history: Optional[List[ChatMessage]] = []
    include_biomarker_context: bool = True


def _build_user_context(user: User, db: Session) -> dict:
    context: dict = {}

    prof = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    if prof:
        context["profile"] = {
            "age": prof.age, "sex": prof.sex, "bmi": prof.bmi,
            "mthfr_status": prof.mthfr_status, "vdr_status": prof.vdr_status,
            "prs_cvd": prof.prs_cvd, "prs_t2d": prof.prs_t2d,
            "prs_alzheimer": prof.prs_alzheimer,
        }

    bm = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id)
        .order_by(BiomarkerLog.timestamp.desc())
        .first()
    )
    if bm:
        context["biomarkers"] = {
            col: getattr(bm, col)
            for col in [
                "crp", "glucose", "hba1c", "cholesterol_total", "cholesterol_hdl",
                "cholesterol_ldl", "triglycerides", "vitamin_d", "vitamin_b12",
                "ferritin", "tsh", "testosterone", "dhea_s", "igf1",
                "homocysteine", "insulin", "uric_acid", "albumin",
            ]
            if getattr(bm, col) is not None
        }

    for result_type in ("all", "aging", "risk"):
        mr = (
            db.query(MLResult)
            .filter(MLResult.user_id == user.id, MLResult.result_type == result_type)
            .order_by(MLResult.computed_at.desc())
            .first()
        )
        if mr and mr.result_payload:
            if result_type == "all":
                context["ml_result"] = mr.result_payload
                context["formula"] = {
                    "formula_score": mr.result_payload.get("dosage_detail", {}).get("formula_score"),
                    "dosages": mr.result_payload.get("dosage", {}),
                }
                context["risk_detail"] = mr.result_payload.get("risk_detail", {})
            elif result_type == "aging" and "ml_result" not in context:
                context["ml_result"] = mr.result_payload
            elif result_type == "risk" and "risk_detail" not in context:
                context["risk_detail"] = mr.result_payload

    return context


def _history_to_gemini(history: List[ChatMessage]) -> list[dict]:
    result = []
    for msg in history:
        gemini_role = "user" if msg.role == "user" else "model"
        result.append({"role": gemini_role, "parts": [{"text": msg.content}]})
    return result


@router.post("/chat")
def chat(
    body: CopilotIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    context = _build_user_context(user, db) if body.include_biomarker_context else {}
    gemini_history = _history_to_gemini(body.conversation_history or [])
    response = ask_copilot(
        user_message=body.message,
        context=context,
        conversation_history=gemini_history,
    )
    return {
        "response": response,
        "gemini_powered": _is_copilot_configured(),
        "user": user.full_name or user.email,
        "disclaimer": DISCLAIMER,
    }


@router.get("/insights")
def get_insights(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    context = _build_user_context(user, db)
    bm = context.get("biomarkers", {})

    if _is_copilot_configured():
        prompt = (
            "Based on this user's health data, generate exactly 3 actionable insights. "
            "Format your response as a JSON array with this exact structure — no markdown, no backticks, just raw JSON:\n"
            '[{"priority":"high|medium|low","category":"string","title":"string",'
            '"action":"string (1 sentence, specific and actionable)",'
            '"projected_impact":"string (estimated % improvement or health benefit)"}]\n'
            "Focus on the most impactful changes. Be specific about doses, frequencies, and expected outcomes."
        )
        raw = ask_copilot(prompt, context)
        insights = _parse_insights_json(raw)
        if insights:
            return {"insights": insights, "gemini_powered": True, "disclaimer": DISCLAIMER}

    # Rule-based fallback
    insights = []
    if bm.get("vitamin_d") and bm["vitamin_d"] < 40:
        insights.append({"priority":"high","category":"Nutrient","title":f"Vitamin D critically low — {bm['vitamin_d']} ng/mL","action":"Increase Vitamin D3 to 5,000 IU/day with K2 200mcg. Take with largest meal for best absorption.","projected_impact":"Est. +8% immune function, −12% cancer risk proxy over 6 months."})
    if bm.get("crp") and bm["crp"] > 1.5:
        insights.append({"priority":"high","category":"Inflammation","title":f"Elevated hsCRP — {bm['crp']} mg/L","action":"Increase Omega-3 EPA to 2,500mg/day. Add curcumin phytosome 1,500mg. Reduce refined carbohydrates.","projected_impact":"Est. −18% cardiovascular risk if CRP normalises to <1.0 mg/L."})
    if bm.get("glucose") and bm["glucose"] > 100:
        insights.append({"priority":"medium","category":"Metabolic","title":f"Fasting glucose elevated — {bm['glucose']} mg/dL","action":"Add berberine 1,000–1,500mg/day with meals. Increase Zone 2 exercise to 3× per week.","projected_impact":"Est. −0.3% HbA1c and −15% insulin resistance over 3 months."})
    if bm.get("homocysteine") and bm["homocysteine"] > 12:
        insights.append({"priority":"medium","category":"Methylation","title":f"Elevated homocysteine — {bm['homocysteine']} μmol/L","action":"Increase methylated B12 to 1,500mcg and folate (5-MTHF) to 800mcg daily.","projected_impact":"Est. −20% cognitive decline risk if homocysteine normalises."})
    if not insights:
        insights.append({"priority":"low","category":"Lifestyle","title":"Optimise sleep for biological age reduction","action":"Target 7.5h consistent sleep. Add magnesium glycinate 400mg 30 min before bed.","projected_impact":"Est. −0.5 year biological age improvement over 90 days."})

    return {"insights": insights[:3], "gemini_powered": False, "disclaimer": DISCLAIMER}


def _parse_insights_json(raw: str) -> list | None:
    raw = raw.strip()
    for fence in ("```json", "```JSON", "```"):
        if raw.startswith(fence):
            raw = raw[len(fence):]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start:end + 1])
        if isinstance(data, list):
            valid = [i for i in data if {"priority","title","action"}.issubset(i.keys())]
            return valid or None
    except json.JSONDecodeError:
        pass
    return None
