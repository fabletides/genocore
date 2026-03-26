"""
GenoCore Database Models — SQLAlchemy ORM.
PostgreSQL + TimescaleDB for time-series biomarker data.
"""
from __future__ import annotations
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Column, String, Float, Integer, Boolean, DateTime, Text,
    ForeignKey, JSON, Index, Enum as SAEnum, create_engine, event,
)
import os as _os
_DB_URL = _os.environ.get('DATABASE_URL', 'sqlite')
if 'postgresql' in _DB_URL or 'postgres' in _DB_URL:
    try:
        from sqlalchemy.dialects.postgresql import JSONB
    except ImportError:
        from sqlalchemy import JSON as JSONB
else:
    from sqlalchemy import JSON as JSONB
from sqlalchemy.orm import declarative_base, relationship, Session
from sqlalchemy.sql import func
import enum

Base = declarative_base()


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ── Enums ──────────────────────────────────────────────────────────────────────

class UserRole(str, enum.Enum):
    user = "user"
    clinician = "clinician"
    researcher = "researcher"
    admin = "admin"


class SubscriptionTier(str, enum.Enum):
    starter = "starter"
    pro = "pro"
    clinical = "clinical"


class FormulaStatus(str, enum.Enum):
    draft = "draft"
    active = "active"
    archived = "archived"


# ── Users & Auth ───────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    role = Column(SAEnum(UserRole), default=UserRole.user, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    is_verified = Column(Boolean, default=False, nullable=False)
    mfa_secret = Column(String(64), nullable=True)
    mfa_enabled = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Relationships
    profile = relationship("UserProfile", back_populates="user", uselist=False, cascade="all,delete")
    biomarker_logs = relationship("BiomarkerLog", back_populates="user", cascade="all,delete")
    formulas = relationship("Formula", back_populates="user", cascade="all,delete")
    subscriptions = relationship("Subscription", back_populates="user", cascade="all,delete")
    lifestyle_logs = relationship("LifestyleLog", back_populates="user", cascade="all,delete")
    symptom_logs = relationship("SymptomLog", back_populates="user", cascade="all,delete")
    notifications = relationship("Notification", back_populates="user", cascade="all,delete")
    ml_results = relationship("MLResult", back_populates="user", cascade="all,delete")
    refresh_tokens = relationship("RefreshToken", back_populates="user", cascade="all,delete")


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"
    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    token_hash = Column(String(128), unique=True, nullable=False, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_now)
    revoked = Column(Boolean, default=False)
    user = relationship("User", back_populates="refresh_tokens")


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    age = Column(Float)
    sex = Column(Integer)  # 0=F, 1=M
    height_cm = Column(Float)
    weight_kg = Column(Float)
    bmi = Column(Float)
    # Genetic
    genetic_file_path = Column(String(512))
    prs_cvd = Column(Float)
    prs_t2d = Column(Float)
    prs_alzheimer = Column(Float)
    mthfr_status = Column(Integer)
    vdr_status = Column(Float)
    snp_data = Column(JSONB)  # full SNP payload
    # Health history
    conditions = Column(JSONB)        # list of chronic conditions
    medications = Column(JSONB)       # current medications
    allergies = Column(JSONB)
    goals = Column(JSONB)             # health goals
    onboarding_complete = Column(Boolean, default=False)
    updated_at = Column(DateTime(timezone=True), default=_now, onupdate=_now)

    user = relationship("User", back_populates="profile")


# ── Biomarker Logs (TimescaleDB hypertable) ────────────────────────────────────

class BiomarkerLog(Base):
    __tablename__ = "biomarker_logs"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)
    source = Column(String(64))  # manual / lab_pdf / api / wearable

    # Core biomarkers
    crp = Column(Float); glucose = Column(Float); hba1c = Column(Float)
    cholesterol_total = Column(Float); cholesterol_hdl = Column(Float)
    cholesterol_ldl = Column(Float); triglycerides = Column(Float)
    vitamin_d = Column(Float); vitamin_b12 = Column(Float)
    ferritin = Column(Float); tsh = Column(Float)
    testosterone = Column(Float); dhea_s = Column(Float)
    igf1 = Column(Float); homocysteine = Column(Float)
    insulin = Column(Float); uric_acid = Column(Float)
    albumin = Column(Float)

    # Extended (wearable / CGM)
    hrv_ms = Column(Float); resting_hr = Column(Float)
    glucose_cgm_avg = Column(Float)
    extra = Column(JSONB)  # catch-all for additional biomarkers

    lab_report_path = Column(String(512))
    notes = Column(Text)

    user = relationship("User", back_populates="biomarker_logs")
    __table_args__ = (Index("ix_biomarker_user_time", "user_id", "timestamp"),)


# ── Lifestyle Logs ─────────────────────────────────────────────────────────────

class LifestyleLog(Base):
    __tablename__ = "lifestyle_logs"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    date = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)

    sleep_hours = Column(Float)
    sleep_quality = Column(Integer)      # 1-10
    exercise_days_per_week = Column(Integer)
    exercise_type = Column(String(128))
    stress_level = Column(Integer)       # 1-10
    alcohol_units = Column(Float)
    smoking_status = Column(Integer)     # 0/1/2
    diet_quality_score = Column(Float)
    hydration_liters = Column(Float)
    energy_level = Column(Integer)       # 1-10
    mood = Column(Integer)               # 1-10

    user = relationship("User", back_populates="lifestyle_logs")


# ── Symptom Logs ───────────────────────────────────────────────────────────────

class SymptomLog(Base):
    __tablename__ = "symptom_logs"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    date = Column(DateTime(timezone=True), default=_now, nullable=False)

    fatigue = Column(Integer)            # 0-10
    brain_fog = Column(Integer)
    inflammation_proxy = Column(Integer)
    mood_rating = Column(Integer)
    sleep_quality = Column(Integer)
    pain_level = Column(Integer)
    symptoms_json = Column(JSONB)        # free-form additional symptoms
    medications_taken = Column(JSONB)
    notes = Column(Text)

    user = relationship("User", back_populates="symptom_logs")


# ── Formulas ───────────────────────────────────────────────────────────────────

class Formula(Base):
    __tablename__ = "formulas"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(Integer, default=1, nullable=False)
    status = Column(SAEnum(FormulaStatus), default=FormulaStatus.active)
    created_at = Column(DateTime(timezone=True), default=_now)
    updated_at = Column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Nutrient dosages (JSON for flexibility)
    dosages = Column(JSONB, nullable=False)   # {nutrient: dose_mg}
    reasoning = Column(JSONB)                 # {nutrient: explanation}
    formula_score = Column(Integer)           # 0-100
    safety_warnings = Column(JSONB)
    ml_model_version = Column(String(64))
    biomarker_snapshot_id = Column(String, ForeignKey("biomarker_logs.id"))
    adjustment_reason = Column(Text)

    user = relationship("User", back_populates="formulas")
    versions = relationship("FormulaVersion", back_populates="formula", cascade="all,delete")


class FormulaVersion(Base):
    __tablename__ = "formula_versions"

    id = Column(String, primary_key=True, default=_uuid)
    formula_id = Column(String, ForeignKey("formulas.id", ondelete="CASCADE"), nullable=False)
    version = Column(Integer, nullable=False)
    dosages = Column(JSONB)
    reasoning = Column(JSONB)
    changed_at = Column(DateTime(timezone=True), default=_now)
    change_summary = Column(Text)

    formula = relationship("Formula", back_populates="versions")


# ── Subscriptions ──────────────────────────────────────────────────────────────

class Subscription(Base):
    __tablename__ = "subscriptions"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    tier = Column(SAEnum(SubscriptionTier), default=SubscriptionTier.starter)
    stripe_subscription_id = Column(String(128))
    stripe_customer_id = Column(String(128))
    status = Column(String(32), default="active")
    current_period_start = Column(DateTime(timezone=True))
    current_period_end = Column(DateTime(timezone=True))
    next_refill_date = Column(DateTime(timezone=True))
    refill_frequency_days = Column(Integer, default=30)
    created_at = Column(DateTime(timezone=True), default=_now)

    user = relationship("User", back_populates="subscriptions")


# ── ML Results Cache ───────────────────────────────────────────────────────────

class MLResult(Base):
    __tablename__ = "ml_results"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    computed_at = Column(DateTime(timezone=True), default=_now, nullable=False)
    result_type = Column(String(32), nullable=False)  # dosage/forecast/risk/aging/all
    input_snapshot = Column(JSONB)
    result_payload = Column(JSONB, nullable=False)
    model_version = Column(String(64))
    expires_at = Column(DateTime(timezone=True))

    user = relationship("User", back_populates="ml_results")
    __table_args__ = (Index("ix_ml_user_type", "user_id", "result_type"),)


# ── Notifications ──────────────────────────────────────────────────────────────

class Notification(Base):
    __tablename__ = "notifications"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=_now)
    title = Column(String(256), nullable=False)
    body = Column(Text, nullable=False)
    notification_type = Column(String(64))  # alert/refill/achievement/insight
    priority = Column(String(16), default="normal")
    read = Column(Boolean, default=False)
    action_url = Column(String(512))
    extra = Column(JSONB)

    user = relationship("User", back_populates="notifications")


# ── Database initialization ────────────────────────────────────────────────────

def create_timescale_hypertable(engine):
    """Attempt to create TimescaleDB hypertable on biomarker_logs."""
    try:
        with engine.connect() as conn:
            conn.execute(
                "SELECT create_hypertable('biomarker_logs','timestamp',"
                "if_not_exists=>TRUE, migrate_data=>TRUE);"
            )
            conn.commit()
    except Exception:
        pass  # Falls back to regular Postgres table if TimescaleDB not available


def init_db(database_url: str):
    engine = create_engine(database_url, pool_pre_ping=True, pool_size=10, max_overflow=20)
    Base.metadata.create_all(engine)
    create_timescale_hypertable(engine)
    return engine
