"""
GenoCore Test Suite.
Tests: dataset generation, feature engineering, all four ML models, inference engine, API endpoints.
Run: pytest tests/ -v
"""
import json
import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.generate_dataset import generate
from ml.features.engineer import GenoFeatureEngineer
from ml.config import NUTRIENT_TARGETS, RISK_CONDITIONS, BIOMARKER_COLS, MODELS_DIR


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def dataset():
    return generate()


@pytest.fixture(scope="session")
def feature_engineer(dataset):
    fe = GenoFeatureEngineer()
    fe.fit_transform(dataset)
    return fe


@pytest.fixture(scope="session")
def X_transformed(dataset, feature_engineer):
    return feature_engineer.fit_transform(dataset)


# ── Dataset Tests ──────────────────────────────────────────────────────────────

class TestDataset:
    def test_shape(self, dataset):
        assert len(dataset) == 5000
        assert len(dataset.columns) > 50

    def test_no_all_nan_cols(self, dataset):
        for col in dataset.columns:
            assert dataset[col].notna().sum() > 0, f"Column {col} is all NaN"

    def test_risk_labels_binary(self, dataset):
        for col in RISK_CONDITIONS:
            assert dataset[col].isin([0, 1]).all(), f"{col} is not binary"

    def test_risk_label_prevalence(self, dataset):
        for col in RISK_CONDITIONS:
            rate = dataset[col].mean()
            assert 0.01 < rate < 0.99, f"{col} has degenerate prevalence: {rate}"

    def test_biomarker_ranges(self, dataset):
        assert (dataset["crp"] >= 0).all()
        assert (dataset["vitamin_d"] >= 0).all()
        assert (dataset["age"] >= 22).all() and (dataset["age"] <= 82).all()

    def test_nutrient_safety_bounds(self, dataset):
        from ml.config import NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS
        for nutrient, hi in NUTRIENT_UPPER_LIMITS.items():
            if nutrient in dataset.columns:
                assert (dataset[nutrient] <= hi).all(), f"{nutrient} exceeds upper limit {hi}"
                assert (dataset[nutrient] >= 0).all(), f"{nutrient} has negative values"


# ── Feature Engineering Tests ──────────────────────────────────────────────────

class TestFeatureEngineer:
    def test_output_shape(self, dataset, X_transformed):
        assert X_transformed.shape[0] == len(dataset)
        assert X_transformed.shape[1] > 20

    def test_no_nan_output(self, X_transformed):
        assert not np.isnan(X_transformed).any(), "NaN in feature matrix"

    def test_no_inf_output(self, X_transformed):
        assert not np.isinf(X_transformed).any(), "Inf in feature matrix"

    def test_feature_names_set(self, feature_engineer):
        assert len(feature_engineer.feature_names_) > 20

    def test_transform_single_row(self, dataset, feature_engineer):
        single = dataset.iloc[[0]]
        X = feature_engineer.transform(single)
        assert X.shape[0] == 1
        assert not np.isnan(X).any()

    def test_derived_features_present(self, feature_engineer):
        derived = ["inflammation_index", "metabolic_score", "hormonal_vitality"]
        for feat in derived:
            assert feat in feature_engineer.feature_names_, f"Missing derived feature: {feat}"

    def test_scaling_range(self, X_transformed):
        # StandardScaler output should be roughly -5 to +5
        assert X_transformed.min() > -20
        assert X_transformed.max() < 20


# ── ML Model Tests (train tiny subsets for speed) ─────────────────────────────

class TestAgingModel:
    def test_train_and_predict(self, dataset):
        from ml.models.models import AgingModel
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:500])
        y = dataset["age"].values[:500].astype(np.float32)
        model = AgingModel()
        metrics = model.train(X, y, fe.feature_names_, tune=False)
        assert "rmse" in metrics
        assert metrics["rmse"] < 20   # sanity: should predict age within 20yr
        assert metrics["r2"] > 0.0
        # Inference
        X_single = fe.transform(dataset.iloc[[0]])
        result = model.predict(X_single, chronological_age=float(dataset.iloc[0]["age"]))
        assert "bio_age" in result
        assert 18 <= result["bio_age"] <= 110
        assert "aging_delta" in result
        assert "aging_velocity" in result

    def test_no_nan_output(self, dataset):
        from ml.models.models import AgingModel
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:200])
        y = dataset["age"].values[:200].astype(np.float32)
        m = AgingModel()
        m.train(X, y, fe.feature_names_, tune=False)
        for i in range(10):
            X_s = fe.transform(dataset.iloc[[i]])
            r = m.predict(X_s, float(dataset.iloc[i]["age"]))
            assert not np.isnan(r["bio_age"])


class TestRiskModel:
    def test_train_and_predict(self, dataset):
        from ml.models.models import RiskModel
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:500])
        y = dataset[RISK_CONDITIONS].values[:500].astype(int)
        model = RiskModel()
        metrics = model.train(X, y, fe.feature_names_)
        assert "auc_mean" in metrics
        assert 0.5 <= metrics["auc_mean"] <= 1.0   # better than random
        X_single = fe.transform(dataset.iloc[[0]])
        result = model.predict(X_single)
        assert len(result) == len(RISK_CONDITIONS)
        for cond, vals in result.items():
            assert 0 <= vals["probability"] <= 1
            assert vals["tier"] in ("low", "medium", "high")

    def test_probability_bounds(self, dataset):
        from ml.models.models import RiskModel
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:300])
        y = dataset[RISK_CONDITIONS].values[:300].astype(int)
        m = RiskModel()
        m.train(X, y, fe.feature_names_)
        for i in range(20):
            X_s = fe.transform(dataset.iloc[[i]])
            r = m.predict(X_s)
            for cond, vals in r.items():
                assert 0.0 <= vals["probability"] <= 1.0


class TestDosageModel:
    def test_train_and_predict(self, dataset):
        from ml.models.models import DosageModel
        from ml.config import NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:500])
        available = [t for t in NUTRIENT_TARGETS if t in dataset.columns]
        y = dataset[available].values[:500].astype(np.float32)
        model = DosageModel()
        model.targets = available
        metrics = model.train(X, y, fe.feature_names_, tune=False)
        assert "rmse_mean" in metrics
        assert metrics["r2"] > -1.0   # not catastrophically wrong
        X_single = fe.transform(dataset.iloc[[0]])
        result = model.predict(X_single)
        assert len(result) == len(available)
        for nutrient, dose in result.items():
            assert dose >= 0, f"Negative dose for {nutrient}"
            hi = NUTRIENT_UPPER_LIMITS.get(nutrient, 9999)
            assert dose <= hi, f"{nutrient} dose {dose} exceeds limit {hi}"

    def test_safety_clamping(self, dataset):
        from ml.models.models import DosageModel
        import numpy as np
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:200])
        available = [t for t in NUTRIENT_TARGETS if t in dataset.columns]
        y = dataset[available].values[:200].astype(np.float32)
        m = DosageModel()
        m.targets = available
        m.train(X, y, fe.feature_names_, tune=False)
        extreme = np.ones((1, X.shape[1])) * 10  # extreme input
        X_safe = m.apply_safety(m.model.predict(extreme))
        from ml.config import NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS
        for i, t in enumerate(available):
            assert X_safe[0, i] <= NUTRIENT_UPPER_LIMITS.get(t, 9999)
            assert X_safe[0, i] >= 0


class TestForecastModel:
    def test_train_and_predict(self, dataset):
        from ml.models.models import ForecastModel
        fe = GenoFeatureEngineer()
        X = fe.fit_transform(dataset.iloc[:500])
        forecast_targets = [c for c in BIOMARKER_COLS if c in dataset.columns]
        y = dataset[forecast_targets].values[:500].astype(np.float32)
        model = ForecastModel()
        metrics = model.train(X, y, forecast_targets, fe.feature_names_)
        assert "rmse_mean" in metrics
        X_single = fe.transform(dataset.iloc[[0]])
        result = model.predict(X_single)
        assert len(result) == len(forecast_targets)
        for bm, vals in result.items():
            assert "predicted" in vals
            assert "ci_lower" in vals
            assert "ci_upper" in vals
            assert vals["ci_lower"] <= vals["predicted"] <= vals["ci_upper"] or \
                   abs(vals["ci_lower"] - vals["predicted"]) < 0.01  # near-equal edge case


# ── Inference Engine Tests (requires trained models) ───────────────────────────

class TestInferenceEngine:
    SAMPLE_INPUT = {
        "age": 38, "sex": 0, "bmi": 24.5,
        "crp": 0.8, "glucose": 92, "hba1c": 5.2,
        "cholesterol_total": 185, "cholesterol_hdl": 62, "cholesterol_ldl": 105,
        "triglycerides": 110, "vitamin_d": 48, "vitamin_b12": 450,
        "ferritin": 55, "tsh": 1.8, "testosterone": 65,
        "dhea_s": 195, "igf1": 165, "homocysteine": 9.2,
        "insulin": 8.5, "uric_acid": 4.8, "albumin": 4.3,
        "sleep_hours": 7.5, "exercise_days_per_week": 4,
        "stress_level": 3.5, "alcohol_units_per_week": 2,
        "smoking_status": 0, "diet_quality_score": 7.5, "hydration_liters": 2.2,
        "prs_cvd": -0.3, "prs_t2d": 0.1, "prs_alzheimer": -0.5,
        "mthfr_status": 1, "vdr_status": 0,
    }

    def _ensure_models_trained(self, dataset):
        """Train quick models if not already saved."""
        if not (MODELS_DIR / "aging_model.pkl").exists():
            from ml.models.models import AgingModel, RiskModel, DosageModel, ForecastModel
            fe = GenoFeatureEngineer()
            X = fe.fit_transform(dataset.iloc[:800])
            fe.save()
            # Aging
            y_age = dataset["age"].values[:800].astype(np.float32) + \
                    np.random.default_rng(42).normal(0, 2, 800)
            am = AgingModel(); am.train(X, y_age, fe.feature_names_, tune=False); am.save()
            # Risk
            y_risk = dataset[RISK_CONDITIONS].values[:800].astype(int)
            rm = RiskModel(); rm.train(X, y_risk, fe.feature_names_); rm.save()
            # Dosage
            available = [t for t in NUTRIENT_TARGETS if t in dataset.columns]
            y_dose = dataset[available].values[:800].astype(np.float32)
            dm = DosageModel(); dm.targets = available
            dm.train(X, y_dose, fe.feature_names_, tune=False); dm.save()
            # Forecast
            ft = [c for c in BIOMARKER_COLS if c in dataset.columns]
            y_fc = dataset[ft].values[:800].astype(np.float32)
            fm = ForecastModel(); fm.train(X, y_fc, ft, fe.feature_names_); fm.save()
            # Metadata
            import json
            meta = {"feature_names": fe.feature_names_, "nutrient_targets": available,
                    "risk_conditions": RISK_CONDITIONS, "biomarker_targets": ft,
                    "training_samples": 800, "metrics": {}}
            with open(MODELS_DIR / "metadata.json", "w") as f:
                json.dump(meta, f)

    def test_predict_bio_age(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_bio_age
        result = predict_bio_age(self.SAMPLE_INPUT)
        assert "bio_age" in result
        assert 18 <= result["bio_age"] <= 110
        assert "aging_delta" in result
        assert "disclaimer" in result

    def test_predict_risk(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_risk
        result = predict_risk(self.SAMPLE_INPUT)
        assert "risk_scores" in result
        assert "composite_risk_score" in result
        assert 0 <= result["composite_risk_score"] <= 1
        assert result["composite_tier"] in ("low", "medium", "high")

    def test_predict_dosage(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_dosage
        from ml.config import NUTRIENT_UPPER_LIMITS
        result = predict_dosage(self.SAMPLE_INPUT)
        assert "dosage" in result
        for nutrient, dose in result["dosage"].items():
            assert dose >= 0
            hi = NUTRIENT_UPPER_LIMITS.get(nutrient, 9999)
            assert dose <= hi, f"{nutrient}: {dose} > {hi}"

    def test_predict_forecast(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_forecast
        result = predict_forecast(self.SAMPLE_INPUT)
        assert "biomarkers" in result
        for bm, vals in result["biomarkers"].items():
            assert "predicted" in vals
            assert not np.isnan(vals["predicted"])

    def test_what_if(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import what_if_simulation
        result = what_if_simulation(
            self.SAMPLE_INPUT,
            {"sleep_hours": 1.5, "exercise_days_per_week": 2, "stress_level": -2}
        )
        assert "baseline" in result and "scenario" in result and "delta" in result
        assert "bio_age" in result["delta"]

    def test_predict_all_no_nan(self, dataset):
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_all
        result = predict_all(self.SAMPLE_INPUT)
        assert "bio_age" in result
        assert not np.isnan(result["bio_age"])
        assert not np.isnan(result["risk_score"])
        assert len(result["dosage"]) > 0

    def test_stability(self, dataset):
        """Same input → same output (deterministic)."""
        self._ensure_models_trained(dataset)
        from ml.inference.engine import _registry
        _registry.load()
        from ml.inference.engine import predict_bio_age
        r1 = predict_bio_age(self.SAMPLE_INPUT)
        r2 = predict_bio_age(self.SAMPLE_INPUT)
        assert r1["bio_age"] == r2["bio_age"]


# ── API Integration Tests ──────────────────────────────────────────────────────

class TestAPI:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        import os
        os.environ.setdefault("DATABASE_URL", "sqlite:///./test_genocore.db")
        os.environ.setdefault("SECRET_KEY", "test-secret-key")
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from db.models import Base
        from main import app
        engine = create_engine(
            "sqlite:///./test_genocore.db",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        app.state.engine = engine
        app.state.SessionLocal = sessionmaker(
            bind=engine, autocommit=False, autoflush=False
        )
        # Use lifespan=False to skip async startup in sync test client
        return TestClient(app, raise_server_exceptions=True)

    @pytest.fixture(scope="class")
    def auth_headers(self, client):
        email = "test_user@genocore.ai"
        client.post("/api/auth/register", json={"email": email, "password": "TestPass123!"})
        resp = client.post("/api/auth/login", data={"username": email, "password": "TestPass123!"})
        assert resp.status_code == 200
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_register_and_login(self, client):
        email = "new_user@genocore.ai"
        r = client.post("/api/auth/register", json={"email": email, "password": "Pass1234!"})
        assert r.status_code == 201
        r2 = client.post("/api/auth/login", data={"username": email, "password": "Pass1234!"})
        assert r2.status_code == 200
        assert "access_token" in r2.json()

    def test_login_wrong_password(self, client):
        r = client.post("/api/auth/login", data={"username": "nobody@x.com", "password": "wrong"})
        assert r.status_code == 401

    def test_me_endpoint(self, client, auth_headers):
        r = client.get("/api/auth/me", headers=auth_headers)
        assert r.status_code == 200
        assert "email" in r.json()

    def test_profile_update(self, client, auth_headers):
        r = client.put("/api/users/profile", json={"age": 35, "sex": 0, "height_cm": 165, "weight_kg": 62},
                       headers=auth_headers)
        assert r.status_code == 200
        assert "bmi" in r.json()

    def test_biomarker_log(self, client, auth_headers):
        r = client.post("/api/biomarkers/", json={"crp": 0.9, "glucose": 88, "vitamin_d": 52},
                        headers=auth_headers)
        assert r.status_code == 201
        assert "id" in r.json()

    def test_biomarker_list(self, client, auth_headers):
        r = client.get("/api/biomarkers/", headers=auth_headers)
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_notifications_list(self, client, auth_headers):
        r = client.get("/api/notifications/", headers=auth_headers)
        assert r.status_code == 200

    def test_subscription_status(self, client, auth_headers):
        r = client.get("/api/subscriptions/status", headers=auth_headers)
        assert r.status_code == 200

    def test_copilot_chat(self, client, auth_headers):
        r = client.post("/api/copilot/chat",
                        json={"message": "What is my vitamin D level?"},
                        headers=auth_headers)
        assert r.status_code == 200
        assert "response" in r.json()

    def test_copilot_insights(self, client, auth_headers):
        r = client.get("/api/copilot/insights", headers=auth_headers)
        assert r.status_code == 200
        assert "insights" in r.json()

    def test_swagger_accessible(self, client):
        r = client.get("/docs")
        assert r.status_code == 200

    def test_ml_endpoint_no_models_503(self, client, auth_headers):
        """When models not loaded, /api/ml/* should return 503, not 500."""
        r = client.post("/api/ml/aging", headers=auth_headers)
        assert r.status_code in (200, 503)   # 200 if models present


# ── Cleanup ────────────────────────────────────────────────────────────────────

def pytest_sessionfinish(session, exitstatus):
    import os
    if os.path.exists("test_genocore.db"):
        os.remove("test_genocore.db")
