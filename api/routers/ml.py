"""
ML Engine Router — all AI inference endpoints.
/api/ml/dosage, /forecast, /risk, /aging, /digital_twin, /what_if, /all
"""
from __future__ import annotations
from typing import Optional
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, MLResult, BiomarkerLog, LifestyleLog, UserProfile

router = APIRouter()

DISCLAIMER = (
    "⚠️ GenoCore AI outputs are risk modeling tools, not medical diagnoses. "
    "Always consult a licensed physician before making clinical decisions."
)


# ── Input Schema ───────────────────────────────────────────────────────────────

class MLInput(BaseModel):
    # Demographics
    age: float = Field(40, ge=18, le=100)
    sex: int = Field(0, ge=0, le=1)
    bmi: float = Field(25.0, ge=10, le=70)
    # Biomarkers
    crp: Optional[float] = None
    glucose: Optional[float] = None
    hba1c: Optional[float] = None
    cholesterol_total: Optional[float] = None
    cholesterol_hdl: Optional[float] = None
    cholesterol_ldl: Optional[float] = None
    triglycerides: Optional[float] = None
    vitamin_d: Optional[float] = None
    vitamin_b12: Optional[float] = None
    ferritin: Optional[float] = None
    tsh: Optional[float] = None
    testosterone: Optional[float] = None
    dhea_s: Optional[float] = None
    igf1: Optional[float] = None
    homocysteine: Optional[float] = None
    insulin: Optional[float] = None
    uric_acid: Optional[float] = None
    albumin: Optional[float] = None
    # Lifestyle
    sleep_hours: Optional[float] = 7.0
    exercise_days_per_week: Optional[float] = 3.0
    stress_level: Optional[float] = 5.0
    alcohol_units_per_week: Optional[float] = 2.0
    smoking_status: Optional[int] = 0
    diet_quality_score: Optional[float] = 6.0
    hydration_liters: Optional[float] = 2.0
    # Genetics
    prs_cvd: Optional[float] = 0.0
    prs_t2d: Optional[float] = 0.0
    prs_alzheimer: Optional[float] = 0.0
    mthfr_status: Optional[int] = 0
    vdr_status: Optional[int] = 0


class WhatIfInput(BaseModel):
    base_data: MLInput
    scenario_delta: dict  # e.g. {"sleep_hours": 1.0, "exercise_days_per_week": 2}


# ── Helper: build input from user's latest data ────────────────────────────────

def _build_from_user(user: User, db: Session) -> dict:
    """Construct ML input from user's latest biomarker + lifestyle logs."""
    bm = (
        db.query(BiomarkerLog)
        .filter(BiomarkerLog.user_id == user.id)
        .order_by(BiomarkerLog.timestamp.desc())
        .first()
    )
    ls = (
        db.query(LifestyleLog)
        .filter(LifestyleLog.user_id == user.id)
        .order_by(LifestyleLog.date.desc())
        .first()
    )
    prof = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()

    data = {}
    if prof:
        data.update({
            "age": prof.age or 40, "sex": prof.sex or 0, "bmi": prof.bmi or 25,
            "prs_cvd": prof.prs_cvd or 0, "prs_t2d": prof.prs_t2d or 0,
            "prs_alzheimer": prof.prs_alzheimer or 0,
            "mthfr_status": prof.mthfr_status or 0, "vdr_status": prof.vdr_status or 0,
        })
    if bm:
        for col in ["crp", "glucose", "hba1c", "cholesterol_total", "cholesterol_hdl",
                    "cholesterol_ldl", "triglycerides", "vitamin_d", "vitamin_b12",
                    "ferritin", "tsh", "testosterone", "dhea_s", "igf1",
                    "homocysteine", "insulin", "uric_acid", "albumin"]:
            v = getattr(bm, col, None)
            if v is not None:
                data[col] = v
    if ls:
        for col in ["sleep_hours", "exercise_days_per_week", "stress_level",
                    "alcohol_units", "smoking_status", "diet_quality_score", "hydration_liters"]:
            v = getattr(ls, col, None)
            if v is not None:
                key = "alcohol_units_per_week" if col == "alcohol_units" else col
                data[key] = v
    return data


def _check_models():
    from ml.inference.engine import _registry
    if not _registry.is_ready():
        raise HTTPException(
            503,
            "ML models not loaded. Run: python -m ml.train  then restart the server."
        )


def _cache_result(user_id: str, result_type: str, payload: dict, inp: dict, db: Session):
    from datetime import timedelta
    mr = MLResult(
        user_id=user_id,
        result_type=result_type,
        input_snapshot=inp,
        result_payload=payload,
        model_version="1.0",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    db.add(mr); db.commit()


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/dosage")
def predict_dosage(
    body: Optional[MLInput] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import predict_dosage as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp)
    result["disclaimer"] = DISCLAIMER
    _cache_result(user.id, "dosage", result, inp, db)
    return result


@router.post("/forecast")
def predict_forecast(
    body: Optional[MLInput] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import predict_forecast as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp)
    result["disclaimer"] = DISCLAIMER
    return result


@router.post("/risk")
def predict_risk(
    body: Optional[MLInput] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import predict_risk as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp)
    result["disclaimer"] = DISCLAIMER
    _cache_result(user.id, "risk", result, inp, db)
    return result


@router.post("/aging")
def predict_aging(
    body: Optional[MLInput] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import predict_bio_age as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp)
    result["disclaimer"] = DISCLAIMER
    _cache_result(user.id, "aging", result, inp, db)
    return result


@router.post("/digital_twin")
def predict_twin(
    body: Optional[MLInput] = None,
    n_trajectories: int = 5000,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import predict_digital_twin as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp, n_trajectories=min(n_trajectories, 10000))
    result["disclaimer"] = DISCLAIMER
    return result


@router.post("/what_if")
def what_if(
    body: WhatIfInput,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_models()
    from ml.inference.engine import what_if_simulation as _sim
    base = body.base_data.model_dump()
    result = _sim(base, body.scenario_delta)
    result["disclaimer"] = DISCLAIMER
    return result


@router.post("/all")
def predict_all_endpoint(
    body: Optional[MLInput] = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Full inference: dosage + forecast + risk + aging in one call."""
    _check_models()
    from ml.inference.engine import predict_all as _pred
    inp = body.model_dump() if body else _build_from_user(user, db)
    result = _pred(inp)
    result["disclaimer"] = DISCLAIMER
    _cache_result(user.id, "all", result, inp, db)
    return result


@router.get("/results/latest")
def latest_results(
    result_type: str = "all",
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return cached ML results for the current user."""
    mr = (
        db.query(MLResult)
        .filter(MLResult.user_id == user.id, MLResult.result_type == result_type)
        .order_by(MLResult.computed_at.desc())
        .first()
    )
    if not mr:
        raise HTTPException(404, "No cached results found. Run /api/ml/all first.")
    return {
        "computed_at": mr.computed_at.isoformat(),
        "result_type": mr.result_type,
        "result": mr.result_payload,
    }


# ── Dataset Upload + Retrain ───────────────────────────────────────────────────

from fastapi import UploadFile, File, BackgroundTasks
import io
import threading

_training_status: dict = {"status": "idle", "message": "", "progress": 0}
_training_lock = threading.Lock()


@router.get("/training/status")
def training_status(user: User = Depends(get_current_user)):
    """Poll training progress."""
    return _training_status


@router.post("/train")
async def upload_and_train(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    no_tune: bool = True,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Upload a CSV dataset and retrain all ML models.
    Accepts genocore_master_dataset.csv format (77 features).
    Training runs in background — poll /api/ml/training/status.
    """
    global _training_status
    with _training_lock:
        if _training_status["status"] == "running":
            raise HTTPException(409, "Training already in progress. Poll /api/ml/training/status.")

    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted.")

    contents = await file.read()
    if len(contents) > 200 * 1024 * 1024:  # 200 MB hard limit
        raise HTTPException(413, "File too large. Max 200 MB.")

    # Save to data directory
    from ml.config import DATA_DIR
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = DATA_DIR / "genocore_master_dataset.csv"
    with open(upload_path, "wb") as f:
        f.write(contents)

    def _train_bg(csv_path, tune_flag):
        global _training_status
        try:
            _training_status = {"status": "running", "message": "Initializing training pipeline...", "progress": 5}
            from ml.train import run_training
            _training_status["message"] = "Running feature engineering..."
            _training_status["progress"] = 20
            meta = run_training(csv_path=csv_path, tune=tune_flag)
            _training_status = {
                "status": "complete",
                "message": f"Training complete — {meta['training_samples']:,} samples, "
                           f"aging R²={meta['metrics']['aging'].get('r2', 0):.3f}",
                "progress": 100,
                "metrics": meta["metrics"],
            }
            # Reload models into inference registry
            from ml.inference.engine import _registry
            _registry.reload()
        except Exception as e:
            _training_status = {"status": "error", "message": str(e), "progress": 0}

    background_tasks.add_task(_train_bg, upload_path, not no_tune)
    _training_status = {"status": "queued", "message": "Dataset received. Training queued.", "progress": 2}
    return {"message": "Dataset uploaded. Training started in background.", "file": file.filename}
