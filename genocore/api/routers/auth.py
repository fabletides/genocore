"""Auth router — JWT + refresh tokens + MFA skeleton."""
from __future__ import annotations
import os, hashlib, secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from db.models import User, RefreshToken, UserProfile, UserRole
from api.deps import get_db

router = APIRouter()
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

SECRET_KEY = os.getenv("SECRET_KEY", "genocore-dev-secret-change-in-production")
ALGORITHM = "HS256"
ACCESS_TTL = int(os.getenv("ACCESS_TOKEN_TTL_MIN", "30"))
REFRESH_TTL = int(os.getenv("REFRESH_TOKEN_TTL_DAYS", "30"))


# ── Token helpers ──────────────────────────────────────────────────────────────

def _make_access(sub: str, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TTL)
    return jwt.encode({"sub": sub, "role": role, "exp": exp}, SECRET_KEY, algorithm=ALGORITHM)


def _make_refresh() -> tuple[str, str]:
    raw = secrets.token_urlsafe(48)
    hashed = hashlib.sha256(raw.encode()).hexdigest()
    return raw, hashed


def _verify_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")


# ── Current user dependency ────────────────────────────────────────────────────

async def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    payload = _verify_token(token)
    user = db.query(User).filter(User.id == payload["sub"], User.is_active == True).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


async def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role not in (UserRole.admin, UserRole.clinician):
        raise HTTPException(status_code=403, detail="Insufficient permissions")
    return user


# ── Schemas ────────────────────────────────────────────────────────────────────

class RegisterIn(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = ACCESS_TTL * 60


class RefreshIn(BaseModel):
    refresh_token: str


class PasswordChangeIn(BaseModel):
    current_password: str
    new_password: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/register", status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == body.email).first():
        raise HTTPException(400, "Email already registered")
    user = User(
        email=body.email,
        hashed_password=pwd_ctx.hash(body.password),
        full_name=body.full_name,
    )
    db.add(user)
    db.flush()
    db.add(UserProfile(user_id=user.id))
    db.commit()
    return {"id": user.id, "email": user.email, "message": "Registration successful"}


@router.post("/login", response_model=TokenOut)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == form.username, User.is_active == True).first()
    if not user or not pwd_ctx.verify(form.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    access = _make_access(user.id, user.role.value)
    raw, hashed = _make_refresh()
    rt = RefreshToken(
        user_id=user.id,
        token_hash=hashed,
        expires_at=datetime.now(timezone.utc) + timedelta(days=REFRESH_TTL),
    )
    db.add(rt); db.commit()
    return TokenOut(access_token=access, refresh_token=raw)


@router.post("/refresh", response_model=TokenOut)
def refresh(body: RefreshIn, db: Session = Depends(get_db)):
    hashed = hashlib.sha256(body.refresh_token.encode()).hexdigest()
    rt = db.query(RefreshToken).filter(
        RefreshToken.token_hash == hashed,
        RefreshToken.revoked == False,
        RefreshToken.expires_at > datetime.now(timezone.utc),
    ).first()
    if not rt:
        raise HTTPException(401, "Invalid or expired refresh token")
    user = db.query(User).filter(User.id == rt.user_id, User.is_active == True).first()
    if not user:
        raise HTTPException(401, "User not found")
    rt.revoked = True
    access = _make_access(user.id, user.role.value)
    raw, hashed_new = _make_refresh()
    db.add(RefreshToken(
        user_id=user.id, token_hash=hashed_new,
        expires_at=datetime.now(timezone.utc) + timedelta(days=REFRESH_TTL),
    ))
    db.commit()
    return TokenOut(access_token=access, refresh_token=raw)


@router.post("/logout")
def logout(body: RefreshIn, db: Session = Depends(get_db)):
    hashed = hashlib.sha256(body.refresh_token.encode()).hexdigest()
    rt = db.query(RefreshToken).filter(RefreshToken.token_hash == hashed).first()
    if rt:
        rt.revoked = True; db.commit()
    return {"message": "Logged out"}


@router.post("/change-password")
def change_password(
    body: PasswordChangeIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not pwd_ctx.verify(body.current_password, user.hashed_password):
        raise HTTPException(400, "Current password incorrect")
    user.hashed_password = pwd_ctx.hash(body.new_password)
    db.commit()
    return {"message": "Password updated"}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role.value,
        "is_verified": user.is_verified,
        "mfa_enabled": user.mfa_enabled,
        "created_at": user.created_at.isoformat(),
    }
