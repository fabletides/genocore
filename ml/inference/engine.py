"""
GenoCore Inference Engine.
All prediction functions for backend integration.
Thread-safe: models loaded once at startup.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache
from typing import Any

from ml.config import MODELS_DIR, NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS
from ml.features.engineer import GenoFeatureEngineer
from ml.models.models import DosageModel, ForecastModel, RiskModel, AgingModel, DigitalTwin


# ── Singleton loader ───────────────────────────────────────────────────────────

class ModelRegistry:
    _instance: "ModelRegistry | None" = None
    _loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self):
        if self._loaded:
            return
        print("[GenoCore] Loading ML models...")
        self.fe = GenoFeatureEngineer.load()
        self.dosage = DosageModel.load()
        self.forecast = ForecastModel.load()
        self.risk = RiskModel.load()
        self.aging = AgingModel.load()
        self.twin = DigitalTwin(self.aging, self.risk)
        with open(MODELS_DIR / "metadata.json") as f:
            self.meta = json.load(f)
        self._loaded = True
        print("[GenoCore] Models ready ✓")

    def is_ready(self) -> bool:
        return self._loaded

    def reload(self):
        """Force reload all models (after retraining)."""
        self._loaded = False
        self.load()


_registry = ModelRegistry()


def init_models():
    """Call once at app startup."""
    _registry.load()


def _to_df(input_data: dict) -> pd.DataFrame:
    return pd.DataFrame([input_data])


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ── Public inference functions ─────────────────────────────────────────────────

def predict_dosage(input_data: dict) -> dict:
    """
    Predict personalized supplement dosages.
    input_data: dict with biomarkers, lifestyle, demographics, genetics
    Returns: dict of nutrient → dosage (within safety limits)
    """
    df = _to_df(input_data)
    X = _registry.fe.transform(df)
    dosages = _registry.dosage.predict(X)
    # Safety flag check
    warnings = []
    for nutrient, dose in dosages.items():
        hi = NUTRIENT_UPPER_LIMITS.get(nutrient, 9999)
        lo = NUTRIENT_LOWER_LIMITS.get(nutrient, 0)
        if dose >= hi * 0.95:
            warnings.append(f"{nutrient} near upper safety limit ({hi})")
    return {
        "dosage": dosages,
        "safety_warnings": warnings,
        "formula_score": _compute_formula_score(dosages),
        "disclaimer": (
            "AI-generated dosage recommendations. Not a medical prescription. "
            "Review with a licensed physician before use. Safety limits applied per NIH DRI."
        ),
    }


def predict_forecast(input_data: dict) -> dict:
    """
    3-month biomarker forecast with 90% confidence intervals.
    """
    df = _to_df(input_data)
    X = _registry.fe.transform(df)
    forecast = _registry.forecast.predict(X)
    return {
        "forecast_horizon": "3 months",
        "biomarkers": forecast,
        "confidence": "90%",
        "model": "XGBoost quantile regression",
        "disclaimer": (
            "Forecasts are probabilistic estimates. Not clinical predictions. "
            "Actual values depend on adherence, health events, and individual variation."
        ),
    }


def predict_risk(input_data: dict) -> dict:
    """
    Disease risk probabilities for 5 conditions + composite score.
    """
    df = _to_df(input_data)
    X = _registry.fe.transform(df)
    risks = _registry.risk.predict(X)
    composite = np.mean([v["probability"] for v in risks.values()])
    return {
        "risk_scores": risks,
        "composite_risk_score": round(float(composite), 3),
        "composite_tier": "low" if composite < 0.25 else ("medium" if composite < 0.5 else "high"),
        "model": "XGBoost + Cox PH surrogate labels",
        "disclaimer": (
            "Risk scores are AI-estimated probabilities based on biomarker and lifestyle patterns. "
            "These are NOT diagnoses. Consult a physician for clinical evaluation. "
            "Derived from population-level surrogate labels, not longitudinal clinical endpoints."
        ),
    }


def predict_bio_age(input_data: dict) -> dict:
    """
    Biological age estimation from biomarkers.
    """
    df = _to_df(input_data)
    chrono = _safe_float(input_data.get("age", 40))
    X = _registry.fe.transform(df)
    result = _registry.aging.predict(X, chrono)
    return {
        **result,
        "model": "LightGBM regression on biomarker composite",
        "disclaimer": (
            "Biological age is an AI estimate based on biomarker patterns relative to population norms. "
            "Not a clinical measurement. Individual variation and data quality affect accuracy."
        ),
    }


def predict_digital_twin(input_data: dict, n_trajectories: int = 5000) -> dict:
    """
    Monte Carlo Digital Twin simulation.
    """
    df = _to_df(input_data)
    chrono = _safe_float(input_data.get("age", 40))
    X = _registry.fe.transform(df)
    sim = _registry.twin.simulate(X, chrono, n=n_trajectories)
    return {
        **sim,
        "disclaimer": (
            "Digital Twin uses Monte Carlo simulation across lifestyle variation space. "
            "Probabilistic modeling only. Not clinical prognosis."
        ),
    }


def predict_all(input_data: dict) -> dict:
    """
    Full inference — all four models in one call.
    Used by the AI Copilot and dashboard endpoints.
    """
    dosage_result = predict_dosage(input_data)
    forecast_result = predict_forecast(input_data)
    risk_result = predict_risk(input_data)
    aging_result = predict_bio_age(input_data)

    return {
        "bio_age": aging_result["bio_age"],
        "aging_delta": aging_result["aging_delta"],
        "aging_velocity": aging_result["aging_velocity"],
        "risk_score": risk_result["composite_risk_score"],
        "risk_tier": risk_result["composite_tier"],
        "dosage": dosage_result["dosage"],
        "safety_warnings": dosage_result["safety_warnings"],
        "forecast": {k: v["predicted"] for k, v in forecast_result["biomarkers"].items()},
        "aging_detail": aging_result,
        "risk_detail": risk_result,
        "forecast_detail": forecast_result,
        "dosage_detail": dosage_result,
    }


def what_if_simulation(base_data: dict, scenario_delta: dict) -> dict:
    """
    What-if engine: apply lifestyle deltas, re-run full inference, compare.
    scenario_delta: e.g. {"sleep_hours": +1, "exercise_days_per_week": +2}
    """
    base_result = predict_all(base_data)
    scenario_data = {**base_data, **{k: base_data.get(k, 0) + v for k, v in scenario_delta.items()}}
    scenario_result = predict_all(scenario_data)
    return {
        "baseline": {
            "bio_age": base_result["bio_age"],
            "risk_score": base_result["risk_score"],
            "aging_delta": base_result["aging_delta"],
        },
        "scenario": {
            "bio_age": scenario_result["bio_age"],
            "risk_score": scenario_result["risk_score"],
            "aging_delta": scenario_result["aging_delta"],
        },
        "delta": {
            "bio_age": round(scenario_result["bio_age"] - base_result["bio_age"], 2),
            "risk_score": round(scenario_result["risk_score"] - base_result["risk_score"], 3),
            "aging_delta": round(scenario_result["aging_delta"] - base_result["aging_delta"], 2),
        },
        "scenario_applied": scenario_delta,
        "recommendation": _generate_what_if_recommendation(scenario_delta, base_result, scenario_result),
    }


def _compute_formula_score(dosages: dict) -> int:
    """Heuristic formula quality score 0-100 based on key nutrients being non-zero."""
    score = 0
    # Core nutrients — each worth 15 points
    core = ["vitamin_d3_iu", "omega3_epa_mg", "magnesium_glycinate_mg", "vitamin_b12_mcg", "coq10_ubiquinol_mg"]
    for n in core:
        if dosages.get(n, 0) > 0:
            score += 15
    # Supporting nutrients — 1 point each
    score = min(100, score + len([d for d in dosages.values() if d > 0]))
    return int(score)


def _generate_what_if_recommendation(delta: dict, base: dict, scenario: dict) -> str:
    improvements = []
    if scenario["bio_age"] < base["bio_age"]:
        improvements.append(f"biological age by {abs(scenario['bio_age'] - base['bio_age']):.1f} years")
    if scenario["risk_score"] < base["risk_score"]:
        improvements.append(f"composite disease risk by {abs(scenario['risk_score'] - base['risk_score']) * 100:.1f}%")
    if improvements:
        return f"This scenario is projected to improve {' and '.join(improvements)}."
    return "This scenario shows minimal projected benefit over baseline. Consider larger lifestyle changes."
