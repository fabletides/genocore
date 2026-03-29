# GenoCore — AI-Powered Precision Nutrition & Longevity Platform
# MADE FOR INTERNATIONAL COMPETITION INFOMATRIX ASIA 2026

Production-grade monolithic FastAPI server with integrated ML engines, PostgreSQL/TimescaleDB, and full API.

## Quick Start (SQLite dev mode — zero external deps)

```bash
# 1. Clone and install
git clone <repo> genocore && cd genocore
pip install -r requirements.txt

# 2. Generate synthetic dataset and train all ML models
python -m ml.data.generate_dataset
python -m ml.train --no-tune        # fast (~2–3 min)
# or with Optuna hyperparameter tuning:
python -m ml.train                  # full (~15–30 min)

# 3. Start server
uvicorn main:app --reload --port 8000

# 4. Open Swagger UI
open http://localhost:8000/docs
```

## Docker (single container)

```bash
docker build -t genocore .
docker run -p 8000:8000 \
  -e DATABASE_URL=sqlite:///./genocore.db \
  -e SECRET_KEY=your-secret-here \
  genocore
```

## Docker Compose (PostgreSQL + TimescaleDB)

```bash
docker compose up --build
# API: http://localhost:8000/docs
# MLflow: docker compose --profile mlflow up → http://localhost:5000
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./genocore.db` | PostgreSQL or SQLite URL |
| `SECRET_KEY` | (dev default) | JWT signing secret — **CHANGE IN PRODUCTION** |
| `ACCESS_TOKEN_TTL_MIN` | `30` | Access token lifetime (minutes) |
| `REFRESH_TOKEN_TTL_DAYS` | `30` | Refresh token lifetime (days) |
| `SENTRY_DSN` | `` | Sentry error tracking DSN (optional) |

## API Reference

All endpoints documented at `/docs` (Swagger) and `/redoc`.

### Auth
| Method | Path | Description |
|---|---|---|
| POST | `/api/auth/register` | Create account |
| POST | `/api/auth/login` | Get JWT tokens |
| POST | `/api/auth/refresh` | Rotate refresh token |
| POST | `/api/auth/logout` | Revoke refresh token |
| GET | `/api/auth/me` | Current user info |

### ML Engine
| Method | Path | Description |
|---|---|---|
| POST | `/api/ml/all` | Full inference (dosage + forecast + risk + aging) |
| POST | `/api/ml/dosage` | 25-nutrient formula optimization |
| POST | `/api/ml/forecast` | 3-month biomarker forecast with CI |
| POST | `/api/ml/risk` | Disease risk probabilities (5 conditions) |
| POST | `/api/ml/aging` | Biological age + aging velocity |
| POST | `/api/ml/digital_twin` | Monte Carlo simulation (10k trajectories) |
| POST | `/api/ml/what_if` | Lifestyle scenario comparison |
| GET | `/api/ml/results/latest` | Cached results for current user |

### Biomarkers
| Method | Path | Description |
|---|---|---|
| POST | `/api/biomarkers/` | Log biomarker values |
| GET | `/api/biomarkers/` | List historical logs |
| GET | `/api/biomarkers/latest` | Most recent values |

### AI Copilot
| Method | Path | Description |
|---|---|---|
| POST | `/api/copilot/chat` | Context-aware health Q&A |
| GET | `/api/copilot/insights` | Top AI-ranked actionable insights |

### Formulas
| Method | Path | Description |
|---|---|---|
| POST | `/api/formulas/generate` | Generate personalized formula |
| GET | `/api/formulas/active` | Current active formula |
| GET | `/api/formulas/history` | All formula versions |

### Users & Subscriptions
| Method | Path | Description |
|---|---|---|
| GET/PUT | `/api/users/profile` | User profile & genetics |
| GET | `/api/subscriptions/status` | Plan + features |
| POST | `/api/subscriptions/subscribe` | Subscribe to tier |
| GET | `/api/notifications/` | Smart notifications |

## ML Training Pipeline

```bash
# Generate 5,000-row synthetic NHANES-based dataset
python -m ml.data.generate_dataset

# Train all four models (Aging, Risk, Dosage, Forecast)
python -m ml.train                # with Optuna (recommended)
python -m ml.train --no-tune     # fast, no hyperparameter search

# Models saved to ml/models/
ls ml/models/
# aging_model.pkl  risk_model.pkl  dosage_model.pkl  forecast_model.pkl
# feature_engineer.pkl  metadata.json
```

## Running Tests

```bash
pytest tests/ -v
# Covers: dataset, feature engineering, all 4 ML models,
#         inference engine, safety constraints, API endpoints
```

## Architecture

```
genocore/
├── main.py                    # FastAPI app entrypoint
├── ml/
│   ├── config.py              # Feature defs, safety limits, constants
│   ├── train.py               # Full training pipeline (run this)
│   ├── data/
│   │   └── generate_dataset.py   # Synthetic NHANES dataset generator
│   ├── features/
│   │   └── engineer.py        # Feature engineering pipeline
│   ├── models/
│   │   └── models.py          # All 4 ML models + DigitalTwin
│   └── inference/
│       └── engine.py          # Public predict_* functions
├── api/
│   ├── deps.py                # DB session dependency
│   └── routers/
│       ├── auth.py            # JWT auth, register, login, refresh
│       ├── users.py           # Profile management
│       ├── biomarkers.py      # Biomarker CRUD + time-series
│       ├── formulas.py        # Formula generation + versioning
│       ├── ml.py              # All ML inference endpoints
│       ├── copilot.py         # AI Copilot chat + insights
│       ├── notifications.py   # Smart notification CRUD
│       └── subscriptions.py   # Tier management
├── db/
│   └── models.py              # SQLAlchemy ORM (Users, Biomarkers, Formulas…)
├── notifications/
│   └── service.py             # Smart notification engine
├── tests/
│   └── test_full.py           # Full test suite (dataset → API)
├── docs/
│   └── ML_models.md           # ML technical reference
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .github/workflows/ci.yml
```

## Regulatory Notes

- All risk outputs carry mandatory disclaimer text (enforced at inference layer)
- Risk models use **surrogate population labels** — not clinical endpoints
- Dosage outputs are clamped to **NIH Tolerable Upper Intake Levels**
- Clinical escalation trigger (CRP > 3, risk > 60%) → "Consult physician" flag
- No PHI stored without user consent; genetic file paths are reference-only
- Not an FDA-registered medical device. Wellness use only.

## Production Checklist

- [ ] Change `SECRET_KEY` to `openssl rand -hex 32` output
- [ ] Set `DATABASE_URL` to real PostgreSQL with TimescaleDB
- [ ] Set `SENTRY_DSN` for error tracking
- [ ] Run `python -m ml.train` with full data before first deploy
- [ ] Enable HTTPS (nginx reverse proxy or cloud LB)
- [ ] Set `CORS` origins to your frontend domain only
- [ ] Configure backup for `ml/models/` directory
