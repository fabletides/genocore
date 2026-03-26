"""
GenoCore ML Models — all four engines in one module.
Each model class wraps training, evaluation, explainability, and persistence.
"""
from __future__ import annotations
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import lightgbm as lgb
import xgboost as xgb
from pathlib import Path
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, f1_score, classification_report,
)
import optuna
from lifelines import CoxPHFitter
from ml.config import (
    RANDOM_STATE, CV_FOLDS, OPTUNA_TRIALS, MODELS_DIR,
    NUTRIENT_TARGETS, NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS,
    RISK_CONDITIONS,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Utilities ──────────────────────────────────────────────────────────────────

def _rmse(y, yhat): return float(np.sqrt(mean_squared_error(y, yhat)))
def _mae(y, yhat): return float(mean_absolute_error(y, yhat))
def _r2(y, yhat): return float(r2_score(y, yhat))


def _safe_clamp(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(arr, lo, hi)


# ── 1. Dosage Optimization Model ───────────────────────────────────────────────

class DosageModel:
    """
    Multi-output regression predicting 25 nutrient dosages.
    Primary: LightGBM wrapped in MultiOutputRegressor.
    Constraints: safety upper/lower limits applied post-inference.
    """
    name = "dosage_model"

    def __init__(self):
        self.model: MultiOutputRegressor | None = None
        self.targets: list[str] = NUTRIENT_TARGETS
        self.metrics: dict = {}
        self.shap_values: np.ndarray | None = None
        self.feature_names: list[str] = []

    def _build_lgbm(self, params: dict) -> lgb.LGBMRegressor:
        defaults = dict(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            subsample=0.85, colsample_bytree=0.85, min_child_samples=15,
            reg_alpha=0.05, reg_lambda=0.1, random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1,
        )
        defaults.update(params)
        return lgb.LGBMRegressor(**defaults)

    def tune(self, X: np.ndarray, y: np.ndarray, n_trials: int = OPTUNA_TRIALS) -> dict:
        # Tune on first target only to save time
        y0 = y[:, 0]
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            }
            m = self._build_lgbm(params)
            cv = cross_val_score(m, X, y0, cv=3, scoring="neg_root_mean_squared_error")
            return -cv.mean()
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        return study.best_params

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
              tune: bool = True) -> dict:
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        params = self.tune(X_tr, y_tr) if tune else {}
        base = self._build_lgbm(params)
        self.model = MultiOutputRegressor(base, n_jobs=-1)
        self.model.fit(X_tr, y_tr)
        y_pred = self.apply_safety(self.model.predict(X_val))
        y_val_s = self.apply_safety(y_val)
        rmse_per = [_rmse(y_val_s[:, i], y_pred[:, i]) for i in range(y.shape[1])]
        self.metrics = {
            "rmse_mean": float(np.mean(rmse_per)),
            "mae": _mae(y_val_s.ravel(), y_pred.ravel()),
            "r2": _r2(y_val_s.ravel(), y_pred.ravel()),
        }
        # SHAP on subset (first estimator)
        try:
            explainer = shap.TreeExplainer(self.model.estimators_[0])
            self.shap_values = explainer.shap_values(X_val[:200])
        except Exception:
            self.shap_values = None
        return self.metrics

    def apply_safety(self, pred: np.ndarray) -> np.ndarray:
        out = pred.copy()
        for i, tgt in enumerate(self.targets):
            lo = NUTRIENT_LOWER_LIMITS.get(tgt, 0)
            hi = NUTRIENT_UPPER_LIMITS.get(tgt, 9999)
            out[:, i] = _safe_clamp(out[:, i], lo, hi)
        return out

    def predict(self, X: np.ndarray) -> dict:
        raw = self.model.predict(X)
        safe = self.apply_safety(raw)
        result = {}
        for i, tgt in enumerate(self.targets):
            result[tgt] = float(round(safe[0, i], 1))
        return result

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "DosageModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 2. Biomarker Forecast Model ────────────────────────────────────────────────

class ForecastModel:
    """
    3-month biomarker prediction using XGBoost with lag-feature simulation.
    Returns predicted values + 90% confidence intervals via quantile regression.
    """
    name = "forecast_model"

    def __init__(self):
        self.models_q50: dict[str, xgb.XGBRegressor] = {}
        self.models_q05: dict[str, xgb.XGBRegressor] = {}
        self.models_q95: dict[str, xgb.XGBRegressor] = {}
        self.targets: list[str] = []
        self.metrics: dict = {}
        self.feature_names: list[str] = []

    def _xgb(self, objective="reg:squarederror", **kw) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_STATE,
            objective=objective, n_jobs=-1, verbosity=0, **kw,
        )

    def train(self, X: np.ndarray, y: np.ndarray, target_names: list[str],
              feature_names: list[str]) -> dict:
        self.targets = target_names
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        rmse_list = []
        for i, tgt in enumerate(target_names):
            y_i_tr, y_i_val = y_tr[:, i], y_val[:, i]
            m50 = self._xgb()
            m05 = self._xgb(objective="reg:quantileerror", quantile_alpha=0.05)
            m95 = self._xgb(objective="reg:quantileerror", quantile_alpha=0.95)
            m50.fit(X_tr, y_i_tr); m05.fit(X_tr, y_i_tr); m95.fit(X_tr, y_i_tr)
            self.models_q50[tgt] = m50
            self.models_q05[tgt] = m05
            self.models_q95[tgt] = m95
            rmse_list.append(_rmse(y_i_val, m50.predict(X_val)))
        self.metrics = {"rmse_mean": float(np.mean(rmse_list)), "r2": _r2(y_val.ravel(), np.column_stack([self.models_q50[t].predict(X_val) for t in target_names]).ravel())}
        return self.metrics

    def predict(self, X: np.ndarray) -> dict:
        result = {}
        for tgt in self.targets:
            p50 = float(self.models_q50[tgt].predict(X)[0])
            p05 = float(self.models_q05[tgt].predict(X)[0])
            p95 = float(self.models_q95[tgt].predict(X)[0])
            result[tgt] = {
                "predicted": round(p50, 2),
                "ci_lower": round(min(p05, p50), 2),
                "ci_upper": round(max(p95, p50), 2),
            }
        return result

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "ForecastModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 3. Disease Risk Model ──────────────────────────────────────────────────────

class RiskModel:
    """
    Multi-label risk classification for 5 conditions.
    XGBoost classifier per condition + Cox PH survival model.
    Returns risk probabilities and risk tier (low/medium/high).
    """
    name = "risk_model"

    def __init__(self):
        self.classifiers: dict[str, xgb.XGBClassifier] = {}
        self.cox_model: CoxPHFitter | None = None
        self.targets: list[str] = RISK_CONDITIONS
        self.metrics: dict = {}
        self.shap_values: dict = {}
        self.feature_names: list[str] = []

    def _xgb_clf(self, scale_pos: float = 1.0) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos, eval_metric="auc", verbosity=0, n_jobs=-1,
        )

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
              df_raw: pd.DataFrame | None = None) -> dict:
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y[:, 0]
        )
        aucs = []
        for i, cond in enumerate(self.targets):
            pos_rate = y_tr[:, i].mean()
            scale = (1 - pos_rate) / (pos_rate + 1e-6)
            clf = self._xgb_clf(scale_pos=min(scale, 20))
            clf.fit(X_tr, y_tr[:, i])
            self.classifiers[cond] = clf
            prob = clf.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val[:, i], prob)
            aucs.append(auc)
            # SHAP
            try:
                expl = shap.TreeExplainer(clf)
                self.shap_values[cond] = expl.shap_values(X_val[:200])
            except Exception:
                pass
        self.metrics = {
            "auc_mean": float(np.mean(aucs)),
            "per_condition": {c: float(a) for c, a in zip(self.targets, aucs)},
        }
        # Cox PH on available survival proxy
        if df_raw is not None:
            self._fit_cox(df_raw)
        return self.metrics

    def _fit_cox(self, df: pd.DataFrame):
        try:
            df_cox = df[["age", "crp", "glucose", "cholesterol_ldl", "cholesterol_hdl",
                          "smoking_status", "bmi", "cardiovascular_risk"]].dropna()
            df_cox = df_cox.rename(columns={"age": "T", "cardiovascular_risk": "E"})
            df_cox["T"] = df_cox["T"].clip(1, 100)
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(df_cox, duration_col="T", event_col="E")
            self.cox_model = cph
        except Exception:
            self.cox_model = None

    def predict(self, X: np.ndarray) -> dict:
        result = {}
        for cond, clf in self.classifiers.items():
            prob = float(clf.predict_proba(X)[0, 1])
            tier = "low" if prob < 0.3 else ("medium" if prob < 0.6 else "high")
            result[cond] = {"probability": round(prob, 3), "tier": tier}
        return result

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "RiskModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 4. Biological Age Model ────────────────────────────────────────────────────

class AgingModel:
    """
    Estimates biological age via regression on biomarkers.
    BioAge delta = predicted_age - chronological_age.
    Negative delta = biologically younger.
    """
    name = "aging_model"

    def __init__(self):
        self.model: lgb.LGBMRegressor | None = None
        self.metrics: dict = {}
        self.shap_values: np.ndarray | None = None
        self.feature_names: list[str] = []

    def tune(self, X: np.ndarray, y: np.ndarray) -> dict:
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 1.0),
            }
            m = lgb.LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
            cv = cross_val_score(m, X, y, cv=CV_FOLDS, scoring="neg_root_mean_squared_error")
            return -cv.mean()
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
        return study.best_params

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
              tune: bool = True) -> dict:
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        params = self.tune(X_tr, y_tr) if tune else {}
        self.model = lgb.LGBMRegressor(
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params
        )
        self.model.fit(X_tr, y_tr)
        y_pred = self.model.predict(X_val)
        self.metrics = {
            "rmse": _rmse(y_val, y_pred),
            "mae": _mae(y_val, y_pred),
            "r2": _r2(y_val, y_pred),
        }
        try:
            expl = shap.TreeExplainer(self.model)
            self.shap_values = expl.shap_values(X_val[:300])
        except Exception:
            self.shap_values = None
        return self.metrics

    def predict(self, X: np.ndarray, chronological_age: float) -> dict:
        bio_age = float(self.model.predict(X)[0])
        bio_age = float(np.clip(bio_age, 18, 110))
        delta = round(bio_age - chronological_age, 2)
        # Aging velocity: approx relative to population baseline (1.0 = normal)
        velocity = round(1.0 + delta / max(chronological_age, 1) * 2, 3)
        return {
            "bio_age": round(bio_age, 1),
            "chronological_age": chronological_age,
            "aging_delta": delta,
            "aging_velocity": velocity,
            "interpretation": (
                "Biologically younger than chronological age" if delta < -1
                else "Biologically older than chronological age" if delta > 2
                else "Biological age aligned with chronological age"
            ),
        }

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "AgingModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── Digital Twin / Monte Carlo ─────────────────────────────────────────────────

class DigitalTwin:
    """
    Monte Carlo simulation for scenario modeling.
    Not a trained model — uses loaded models for repeated inference.
    """
    N_TRAJECTORIES = 10_000

    def __init__(
        self,
        aging_model: AgingModel,
        risk_model: RiskModel,
    ):
        self.aging = aging_model
        self.risk = risk_model

    def simulate(
        self,
        X_base: np.ndarray,
        chronological_age: float,
        n: int = N_TRAJECTORIES,
        noise_scale: float = 0.05,
    ) -> dict:
        rng = np.random.default_rng(42)
        bio_ages, risk_scores = [], []
        for _ in range(n):
            noise = rng.normal(0, noise_scale, X_base.shape)
            X_noisy = X_base + noise
            ba = float(self.aging.model.predict(X_noisy)[0])
            ba = np.clip(ba, 18, 110)
            bio_ages.append(ba)
            risks = []
            for clf in self.risk.classifiers.values():
                p = float(clf.predict_proba(X_noisy)[0, 1])
                risks.append(p)
            risk_scores.append(np.mean(risks))
        bio_ages = np.array(bio_ages)
        risk_scores = np.array(risk_scores)
        delta = bio_ages - chronological_age
        return {
            "bio_age_median": round(float(np.median(bio_ages)), 1),
            "bio_age_p10": round(float(np.percentile(bio_ages, 10)), 1),
            "bio_age_p90": round(float(np.percentile(bio_ages, 90)), 1),
            "aging_delta_median": round(float(np.median(delta)), 2),
            "risk_score_median": round(float(np.median(risk_scores)), 3),
            "risk_score_p10": round(float(np.percentile(risk_scores, 10)), 3),
            "risk_score_p90": round(float(np.percentile(risk_scores, 90)), 3),
            "survival_prob_85": round(
                float(np.mean(bio_ages < (85 - chronological_age + chronological_age))), 3
            ),
            "trajectories_n": n,
        }
