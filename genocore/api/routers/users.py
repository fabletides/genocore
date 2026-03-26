"""users router"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, UserProfile

router = APIRouter()

class ProfileIn(BaseModel):
    age: Optional[float] = None; sex: Optional[int] = None
    height_cm: Optional[float] = None; weight_kg: Optional[float] = None
    prs_cvd: Optional[float] = None; prs_t2d: Optional[float] = None
    prs_alzheimer: Optional[float] = None; mthfr_status: Optional[int] = None
    vdr_status: Optional[int] = None; conditions: Optional[list] = None
    medications: Optional[list] = None; goals: Optional[list] = None

@router.get("/profile")
def get_profile(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    prof = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    if not prof: raise HTTPException(404, "Profile not found")
    return {k: getattr(prof, k) for k in ProfileIn.model_fields if hasattr(prof, k)}

@router.put("/profile")
def update_profile(body: ProfileIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    prof = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    if not prof:
        prof = UserProfile(user_id=user.id); db.add(prof)
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(prof, k, v)
    if prof.weight_kg and prof.height_cm:
        prof.bmi = round(prof.weight_kg / (prof.height_cm / 100) ** 2, 1)
    prof.onboarding_complete = True
    db.commit()
    return {"message": "Profile updated", "bmi": prof.bmi}

@router.delete("/me")
def delete_account(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user.is_active = False; db.commit()
    return {"message": "Account deactivated"}
