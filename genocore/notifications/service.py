"""
GenoCore Notification Service.
Smart alerts, formula change notifications, refill logic, predictive nudges.
Runs as internal background tasks via FastAPI startup or celery worker.
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

log = logging.getLogger("genocore.notifications")

NUDGE_TEMPLATES = {
    "low_vitamin_d": {
        "title": "Vitamin D Alert",
        "body": "Your Vitamin D is trending below 30 ng/mL. Your formula has been adjusted to 5,000 IU/day.",
        "type": "alert",
        "priority": "high",
    },
    "high_crp": {
        "title": "Inflammation Spike Detected",
        "body": "Your CRP is elevated. Adding curcumin 1,500mg and increasing Omega-3 to 2,500mg in your formula.",
        "type": "alert",
        "priority": "high",
    },
    "refill_due": {
        "title": "Smart Refill Ready",
        "body": "Based on your adherence rate, your next formula refill is due. Review and confirm shipment.",
        "type": "refill",
        "priority": "normal",
    },
    "formula_updated": {
        "title": "Formula Updated by AI",
        "body": "Your supplement formula has been adjusted based on your latest biomarker data.",
        "type": "insight",
        "priority": "normal",
    },
    "bioage_improved": {
        "title": "Biological Age Improved! 🎯",
        "body": "Your biological age decreased this month. Keep up the great work!",
        "type": "achievement",
        "priority": "normal",
    },
    "streak_milestone": {
        "title": "Streak Milestone 🔥",
        "body": "You've maintained a 21-day supplement adherence streak. +200 XP awarded.",
        "type": "achievement",
        "priority": "normal",
    },
    "risk_trajectory_warning": {
        "title": "Health Trajectory Alert",
        "body": "Your metabolic risk trajectory is increasing. AI recommends reviewing your lifestyle inputs.",
        "type": "alert",
        "priority": "high",
    },
    "weekly_checkin": {
        "title": "Weekly Health Check-In",
        "body": "Time for your weekly symptom and lifestyle check-in. Help GenoCore AI refine your recommendations.",
        "type": "checkin",
        "priority": "low",
    },
}


def _create_notif(db, user_id: str, template_key: str, extra_body: str = ""):
    """Create a notification record in the DB."""
    from db.models import Notification
    tpl = NUDGE_TEMPLATES.get(template_key)
    if not tpl:
        return
    n = Notification(
        user_id=user_id,
        title=tpl["title"],
        body=tpl["body"] + (f" {extra_body}" if extra_body else ""),
        notification_type=tpl["type"],
        priority=tpl["priority"],
    )
    db.add(n)
    db.commit()
    log.info(f"Notification created: user={user_id} type={template_key}")


class SmartNotificationEngine:
    """
    Analyses user's latest biomarker data and ML results,
    then creates targeted notifications.
    """

    def run_for_user(self, user_id: str, db) -> list[str]:
        """
        Run full notification analysis for a user.
        Returns list of triggered notification keys.
        """
        from db.models import BiomarkerLog, MLResult, Subscription

        triggered = []

        # ── Biomarker-based alerts ─────────────────────────────────────────────
        bm = (
            db.query(BiomarkerLog)
            .filter(BiomarkerLog.user_id == user_id)
            .order_by(BiomarkerLog.timestamp.desc())
            .first()
        )
        if bm:
            if bm.vitamin_d is not None and bm.vitamin_d < 30:
                _create_notif(db, user_id, "low_vitamin_d",
                              f"(current: {bm.vitamin_d:.1f} ng/mL)")
                triggered.append("low_vitamin_d")

            if bm.crp is not None and bm.crp > 3.0:
                _create_notif(db, user_id, "high_crp",
                              f"(current: {bm.crp:.1f} mg/L)")
                triggered.append("high_crp")

        # ── ML result-based alerts ─────────────────────────────────────────────
        ml_r = (
            db.query(MLResult)
            .filter(MLResult.user_id == user_id, MLResult.result_type == "risk")
            .order_by(MLResult.computed_at.desc())
            .first()
        )
        if ml_r and ml_r.result_payload:
            risk = ml_r.result_payload.get("composite_risk_score", 0)
            if risk > 0.5:
                _create_notif(db, user_id, "risk_trajectory_warning",
                              f"(composite score: {risk:.0%})")
                triggered.append("risk_trajectory_warning")

        # ── Refill check ───────────────────────────────────────────────────────
        sub = (
            db.query(Subscription)
            .filter(Subscription.user_id == user_id, Subscription.status == "active")
            .first()
        )
        if sub and sub.next_refill_date:
            days_until = (sub.next_refill_date - datetime.now(timezone.utc)).days
            if 0 <= days_until <= 8:
                _create_notif(db, user_id, "refill_due",
                              f"({days_until} days remaining)")
                triggered.append("refill_due")

        return triggered

    def send_weekly_checkin(self, user_id: str, db):
        _create_notif(db, user_id, "weekly_checkin")

    def send_achievement(self, user_id: str, template_key: str, db):
        _create_notif(db, user_id, template_key)


# Singleton
smart_notif = SmartNotificationEngine()


def run_notification_sweep(db):
    """
    Run smart notifications for all active users.
    Call from a background task / scheduler.
    """
    from db.models import User
    users = db.query(User).filter(User.is_active == True).all()
    log.info(f"Running notification sweep for {len(users)} users")
    for user in users:
        try:
            smart_notif.run_for_user(user.id, db)
        except Exception as e:
            log.error(f"Notification error for user {user.id}: {e}")
