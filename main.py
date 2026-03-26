"""
GenoCore — Production FastAPI Monolith.
Single deployable server: auth, ML, API, notifications, static frontend.
"""
from __future__ import annotations
import os, json, logging
from contextlib import asynccontextmanager
from pathlib import Path

# ── Auto-load .env before anything reads os.getenv ────────────────────────────
_env = Path('.env')
if _env.exists():
    for _l in _env.read_text().splitlines():
        _l = _l.strip()
        if _l and not _l.startswith('#') and '=' in _l:
            _k, _, _v = _l.partition('=')
            os.environ.setdefault(_k.strip(), _v.strip())

from fastapi import FastAPI, Request, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from api.routers import auth, users, biomarkers, formulas, ml, copilot, notifications, subscriptions, pdf as pdf_router
from db.models import Base, init_db
from ml.inference.engine import init_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("genocore")

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./genocore.db")
SECRET_KEY = os.getenv("SECRET_KEY", "genocore-dev-secret-change-in-production-abc123")
MODELS_READY = Path("ml/models/metadata.json").exists()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("GenoCore starting up...")
    engine = init_db(DATABASE_URL)
    app.state.engine = engine
    app.state.SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    if MODELS_READY:
        try:
            init_models()
            log.info("ML models loaded ✓")
        except Exception as e:
            log.warning(f"ML models not loaded: {e}. Run: python -m ml.train")
    else:
        log.warning("ML models not found. Run: python -m ml.train first.")
    yield
    log.info("GenoCore shutting down.")


app = FastAPI(
    title="GenoCore API",
    description="AI-powered precision nutrition and longevity platform.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(auth.router,          prefix="/api/auth",          tags=["Auth"])
app.include_router(users.router,         prefix="/api/users",         tags=["Users"])
app.include_router(biomarkers.router,    prefix="/api/biomarkers",    tags=["Biomarkers"])
app.include_router(formulas.router,      prefix="/api/formulas",      tags=["Formulas"])
app.include_router(ml.router,            prefix="/api/ml",            tags=["ML Engine"])
app.include_router(copilot.router,       prefix="/api/copilot",       tags=["AI Copilot"])
app.include_router(notifications.router, prefix="/api/notifications", tags=["Notifications"])
app.include_router(subscriptions.router, prefix="/api/subscriptions", tags=["Subscriptions"])
app.include_router(pdf_router.router,   prefix="/api/pdf",           tags=["PDF Upload"])

# ── Static frontend ────────────────────────────────────────────────────────────
from fastapi.responses import FileResponse
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/health", include_in_schema=False)
async def health():
    return {
        "status": "ok",
        "models_ready": MODELS_READY,
        "database": DATABASE_URL.split("://")[0],
    }


@app.get("/", include_in_schema=False)
async def root():
    index = Path("static/index.html")
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"message": "GenoCore API — visit /docs for Swagger UI"})


@app.exception_handler(404)
async def not_found(request: Request, exc):
    return JSONResponse(status_code=404, content={"detail": "Endpoint not found"})


@app.exception_handler(500)
async def server_error(request: Request, exc):
    log.exception("Unhandled server error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
