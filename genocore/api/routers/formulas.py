"""formulas router"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, Formula, FormulaVersion, FormulaStatus

router = APIRouter()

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
    # Deactivate previous active formula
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
