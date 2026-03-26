"""Biomarkers router — CRUD + time-series retrieval."""
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, BiomarkerLog

router = APIRouter()

BIOMARKER_FIELDS = [
    "crp","glucose","hba1c","cholesterol_total","cholesterol_hdl","cholesterol_ldl",
    "triglycerides","vitamin_d","vitamin_b12","ferritin","tsh","testosterone",
    "dhea_s","igf1","homocysteine","insulin","uric_acid","albumin",
    "hrv_ms","resting_hr","glucose_cgm_avg",
]

class BiomarkerIn(BaseModel):
    source: Optional[str] = "manual"
    crp: Optional[float] = None; glucose: Optional[float] = None
    hba1c: Optional[float] = None; cholesterol_total: Optional[float] = None
    cholesterol_hdl: Optional[float] = None; cholesterol_ldl: Optional[float] = None
    triglycerides: Optional[float] = None; vitamin_d: Optional[float] = None
    vitamin_b12: Optional[float] = None; ferritin: Optional[float] = None
    tsh: Optional[float] = None; testosterone: Optional[float] = None
    dhea_s: Optional[float] = None; igf1: Optional[float] = None
    homocysteine: Optional[float] = None; insulin: Optional[float] = None
    uric_acid: Optional[float] = None; albumin: Optional[float] = None
    hrv_ms: Optional[float] = None; resting_hr: Optional[float] = None
    glucose_cgm_avg: Optional[float] = None; notes: Optional[str] = None
    extra: Optional[dict] = None

@router.post("/", status_code=201)
def log_biomarkers(body: BiomarkerIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    entry = BiomarkerLog(user_id=user.id, **body.model_dump())
    db.add(entry); db.commit(); db.refresh(entry)
    return {"id": entry.id, "timestamp": entry.timestamp.isoformat()}

@router.get("/")
def list_biomarkers(
    limit: int = Query(50, le=500),
    offset: int = 0,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    logs = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id)
        .order_by(BiomarkerLog.timestamp.desc())
        .offset(offset).limit(limit).all()
    )
    return [{
        "id": l.id,
        "timestamp": l.timestamp.isoformat(),
        "source": l.source,
        **{f: getattr(l, f) for f in BIOMARKER_FIELDS if getattr(l, f) is not None},
    } for l in logs]

@router.get("/latest")
def latest_biomarkers(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    l = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id)
        .order_by(BiomarkerLog.timestamp.desc())
        .first()
    )
    if not l: raise HTTPException(404, "No biomarker data found")
    return {
        "id": l.id, "timestamp": l.timestamp.isoformat(),
        **{f: getattr(l, f) for f in BIOMARKER_FIELDS if getattr(l, f) is not None},
    }

@router.delete("/{log_id}")
def delete_log(log_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    l = db.query(BiomarkerLog).filter(BiomarkerLog.id == log_id, BiomarkerLog.user_id == user.id).first()
    if not l: raise HTTPException(404, "Log not found")
    db.delete(l); db.commit()
    return {"message": "Deleted"}
