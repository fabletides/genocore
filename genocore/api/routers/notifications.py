"""notifications router"""
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session
from api.deps import get_db
from api.routers.auth import get_current_user
from db.models import User, Notification

router = APIRouter()

class NotifIn(BaseModel):
    title: str; body: str
    notification_type: Optional[str] = "insight"
    priority: Optional[str] = "normal"
    action_url: Optional[str] = None

@router.get("/")
def list_notifications(
    unread_only: bool = False, limit: int = Query(50, le=200),
    user: User = Depends(get_current_user), db: Session = Depends(get_db),
):
    q = db.query(Notification).filter(Notification.user_id == user.id)
    if unread_only: q = q.filter(Notification.read == False)
    notifs = q.order_by(Notification.created_at.desc()).limit(limit).all()
    return [{"id": n.id, "title": n.title, "body": n.body,
             "type": n.notification_type, "priority": n.priority,
             "read": n.read, "created_at": n.created_at.isoformat()} for n in notifs]

@router.post("/mark-read/{notif_id}")
def mark_read(notif_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    n = db.query(Notification).filter(Notification.id == notif_id, Notification.user_id == user.id).first()
    if n: n.read = True; db.commit()
    return {"message": "Marked as read"}

@router.post("/mark-all-read")
def mark_all_read(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.query(Notification).filter(Notification.user_id == user.id).update({"read": True})
    db.commit()
    return {"message": "All marked as read"}

@router.delete("/{notif_id}")
def delete_notif(notif_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    n = db.query(Notification).filter(Notification.id == notif_id, Notification.user_id == user.id).first()
    if n: db.delete(n); db.commit()
    return {"message": "Deleted"}

def create_notification(user_id: str, title: str, body: str, ntype: str = "insight", db: Session = None):
    """Internal helper for creating system notifications."""
    if db:
        n = Notification(user_id=user_id, title=title, body=body, notification_type=ntype)
        db.add(n); db.commit()
