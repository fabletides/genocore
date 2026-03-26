"""
PDF Lab Report Upload Router.
POST /api/pdf/upload  — upload PDF, extract biomarkers, return structured data
POST /api/pdf/confirm — save extracted biomarkers to DB after user review
"""
from __future__ import annotations
import os
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Form
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, BiomarkerLog
from ml.utils.pdf_parser import parse_lab_pdf

router = APIRouter()
log = logging.getLogger("genocore.pdf_api")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads/lab_reports"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


class ConfirmPayload(BaseModel):
    biomarkers: dict
    source_file: Optional[str] = None
    notes: Optional[str] = None


@router.post("/upload")
async def upload_lab_pdf(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Upload a PDF lab report.
    Returns extracted biomarker values for user review before saving.
    """
    # Validate file type
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")

    # Read and size-check
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, f"File too large. Maximum size is {MAX_FILE_SIZE // 1024 // 1024}MB.")
    if len(content) < 100:
        raise HTTPException(400, "File appears to be empty or corrupt.")

    # Save to disk
    safe_name = f"{user.id}_{uuid.uuid4().hex[:8]}_{filename}"
    save_path = UPLOAD_DIR / safe_name
    save_path.write_bytes(content)
    log.info(f"PDF uploaded: {safe_name} by user {user.id}")

    # Parse biomarkers
    result = parse_lab_pdf(content)
    result["file_path"] = str(save_path)
    result["original_filename"] = filename
    result["file_size_kb"] = round(len(content) / 1024, 1)

    return result


@router.post("/confirm")
def confirm_biomarkers(
    payload: ConfirmPayload,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Save reviewed/corrected biomarker values from a PDF upload to the database.
    User can edit values before confirming.
    """
    bm_data = payload.biomarkers

    # Build BiomarkerLog entry
    allowed_fields = {
        "crp", "glucose", "hba1c", "cholesterol_total", "cholesterol_hdl",
        "cholesterol_ldl", "triglycerides", "vitamin_d", "vitamin_b12",
        "ferritin", "tsh", "testosterone", "dhea_s", "igf1", "homocysteine",
        "insulin", "uric_acid", "albumin", "hrv_ms", "resting_hr",
    }

    entry_kwargs = {"user_id": user.id, "source": "lab_pdf"}
    if payload.source_file:
        entry_kwargs["lab_report_path"] = payload.source_file
    if payload.notes:
        entry_kwargs["notes"] = payload.notes

    for field in allowed_fields:
        val = bm_data.get(field)
        if val is not None:
            try:
                entry_kwargs[field] = float(val)
            except (ValueError, TypeError):
                pass

    entry = BiomarkerLog(**entry_kwargs)
    db.add(entry)
    db.commit()
    db.refresh(entry)

    saved_fields = [f for f in allowed_fields if f in entry_kwargs and entry_kwargs[f] is not None]

    return {
        "id": entry.id,
        "timestamp": entry.timestamp.isoformat(),
        "saved_fields": saved_fields,
        "fields_count": len(saved_fields),
        "message": f"Saved {len(saved_fields)} biomarker value(s) from lab report.",
    }


@router.get("/history")
def upload_history(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List biomarker logs that came from PDF uploads."""
    logs = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id, BiomarkerLog.source == "lab_pdf")
        .order_by(BiomarkerLog.timestamp.desc())
        .limit(20)
        .all()
    )
    return [
        {
            "id": l.id,
            "timestamp": l.timestamp.isoformat(),
            "lab_report_path": l.lab_report_path,
            "notes": l.notes,
            "fields": {
                f: getattr(l, f)
                for f in ["crp", "glucose", "vitamin_d", "hba1c", "cholesterol_ldl", "ferritin"]
                if getattr(l, f) is not None
            },
        }
        for l in logs
    ]
