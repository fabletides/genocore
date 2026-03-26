"""subscriptions router"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, Subscription, SubscriptionTier

router = APIRouter()

TIER_PRICES = {"starter": 4900, "pro": 9900, "clinical": 19900}  # cents

class SubscribeIn(BaseModel):
    tier: str = "starter"
    stripe_payment_method_id: Optional[str] = None

@router.post("/subscribe")
def subscribe(body: SubscribeIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if body.tier not in TIER_PRICES:
        raise HTTPException(400, f"Invalid tier. Choose from: {list(TIER_PRICES.keys())}")
    existing = db.query(Subscription).filter(Subscription.user_id == user.id, Subscription.status == "active").first()
    if existing:
        existing.tier = SubscriptionTier(body.tier)
        existing.current_period_end = datetime.now(timezone.utc) + timedelta(days=30)
        db.commit()
        return {"message": "Subscription updated", "tier": body.tier}
    now = datetime.now(timezone.utc)
    sub = Subscription(
        user_id=user.id, tier=SubscriptionTier(body.tier), status="active",
        current_period_start=now, current_period_end=now + timedelta(days=30),
        next_refill_date=now + timedelta(days=30),
    )
    db.add(sub); db.commit()
    return {"message": "Subscribed", "tier": body.tier, "next_refill": sub.next_refill_date.isoformat()}

@router.get("/status")
def subscription_status(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sub = db.query(Subscription).filter(Subscription.user_id == user.id, Subscription.status == "active").first()
    if not sub:
        return {"status": "none", "tier": None, "features": ["basic_dashboard"]}
    features = {
        "starter": ["dashboard", "formula_basic", "risk_overview"],
        "pro": ["dashboard", "formula_full", "digital_twin", "what_if", "ai_copilot", "risk_full"],
        "clinical": ["dashboard", "formula_full", "digital_twin", "what_if", "ai_copilot",
                     "risk_full", "cox_survival", "clinician_dashboard", "research_export"],
    }
    return {
        "status": sub.status, "tier": sub.tier.value,
        "period_end": sub.current_period_end.isoformat(),
        "next_refill": sub.next_refill_date.isoformat() if sub.next_refill_date else None,
        "features": features.get(sub.tier.value, []),
    }

@router.post("/cancel")
def cancel(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sub = db.query(Subscription).filter(Subscription.user_id == user.id, Subscription.status == "active").first()
    if sub: sub.status = "cancelled"; db.commit()
    return {"message": "Subscription cancelled"}
