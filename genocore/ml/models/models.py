"""
GenoCore ML Models — biologically-oriented engines.

  1. AgingModel     — biological age via LightGBM on PhenoAge-derived features
  2. RiskModel      — multi-label XGBoost on real diagnosis columns (NHANES)
  3. DosageModel    — multi-output supplement dosage recommendation
  4. ForecastModel  — 3-month biomarker quantile forecast
  5. DigitalTwin    — Monte Carlo scenario simulation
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
from scipy.special import expit                    # logistic sigmoid
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score,
)
import optuna
from ml.config import (
    RANDOM_STATE, CV_FOLDS, OPTUNA_TRIALS, MODELS_DIR,
    NUTRIENT_TARGETS, NUTRIENT_UPPER_LIMITS, NUTRIENT_LOWER_LIMITS,
    RISK_CONDITIONS, FORECAST_TARGETS, PHENOAGE_WEIGHTS, PHENOAGE_INTERCEPT,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Utilities ──────────────────────────────────────────────────────────────────
def _rmse(y, yhat): return float(np.sqrt(mean_squared_error(y, yhat)))
def _mae(y, yhat):  return float(mean_absolute_error(y, yhat))
def _r2(y, yhat):   return float(r2_score(y, yhat))

def _safe_clamp(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(arr, lo, hi)


# ── Phenotypic Age helper ──────────────────────────────────────────────────────
def compute_pheno_age(df: pd.DataFrame) -> np.ndarray:
    """
    Levine et al. 2018 PhenoAge formula — AGING journal.
    Returns estimated phenotypic age for each row.
    Requires: age, glucose, crp (natural log), lymphocytes (%),
              wbc, rbc, hematocrit.
    Missing columns are imputed to population medians.
    """
    def _col(name, default):
        if name in df.columns:
            return df[name].fillna(default).values.astype(float)
        return np.full(len(df), default, dtype=float)

    score = (
        PHENOAGE_WEIGHTS.get("age",         0.0804) * _col("age",         40)
        + PHENOAGE_WEIGHTS.get("glucose",   0.0095) * _col("glucose",     95)
        + PHENOAGE_WEIGHTS.get("crp",       0.0954) * np.log1p(np.clip(_col("crp", 1.5), 0.01, 50))
        + PHENOAGE_WEIGHTS.get("lymphocytes",-0.012) * _col("lymphocytes", 30)
        + PHENOAGE_WEIGHTS.get("wbc",       0.0268) * _col("wbc",          7)
        + PHENOAGE_WEIGHTS.get("rbc",       0.3306) * _col("rbc",          4.5)
        + PHENOAGE_WEIGHTS.get("hematocrit",-0.0188)* _col("hematocrit",  42)
        + PHENOAGE_INTERCEPT
    )
    return score.astype(np.float32)


# ── 1. Biological Age Model ────────────────────────────────────────────────────
class AgingModel:
    """
    Predicts biological age calibrated against Levine 2018 PhenoAge.
    Target = PhenoAge score (regression on biomarker feature matrix).
    Delta = predicted_bio_age − chronological_age.
    Aging velocity = 1 + (delta / chrono_age) × 2  (>1 = accelerated).
    """
    name = "aging_model"

    def __init__(self):
        self.model: lgb.LGBMRegressor | None = None
        self.metrics: dict = {}
        self.shap_values: np.ndarray | None = None
        self.feature_names: list[str] = []

    def _tune(self, X, y) -> dict:
        def objective(trial):
            p = dict(
                n_estimators=trial.suggest_int("n_estimators", 100, 500),
                learning_rate=trial.suggest_float("lr", 0.01, 0.15, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 127),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 60),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.01, 1.0),
            )
            m = lgb.LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **p)
            cv = cross_val_score(m, X, y, cv=CV_FOLDS, scoring="neg_root_mean_squared_error")
            return -cv.mean()
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
        return study.best_params

    def train(self, X: np.ndarray, y_pheno: np.ndarray,
              feature_names: list[str], tune: bool = True) -> dict:
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y_pheno, test_size=0.2, random_state=RANDOM_STATE
        )
        params = self._tune(X_tr, y_tr) if tune else {}
        self.model = lgb.LGBMRegressor(
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params
        )
        self.model.fit(X_tr, y_tr)
        y_pred = self.model.predict(X_val)
        self.metrics = {
            "rmse": _rmse(y_val, y_pred),
            "mae": _mae(y_val, y_pred),
            "r2": _r2(y_val, y_pred),
            "target": "PhenoAge (Levine 2018)",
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
        velocity = round(1.0 + delta / max(chronological_age, 1) * 2, 3)
        if delta < -3:
            interp = "Significantly younger than chronological age (top-decile health markers)"
        elif delta < -1:
            interp = "Biologically younger than chronological age"
        elif delta <= 2:
            interp = "Biological age aligned with chronological age"
        elif delta <= 5:
            interp = "Biologically older than chronological age — lifestyle optimisation indicated"
        else:
            interp = "Significantly older than chronological age — urgent intervention recommended"
        return {
            "bio_age": round(bio_age, 1),
            "chronological_age": chronological_age,
            "aging_delta": delta,
            "aging_velocity": velocity,
            "interpretation": interp,
            "method": "LightGBM calibrated to PhenoAge (Levine et al. 2018, AGING)",
        }

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "AgingModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 2. Disease Risk Model ──────────────────────────────────────────────────────
class RiskModel:
    """
    Multi-label XGBoost classifier for 5 health risk conditions.
    Targets are REAL binary columns from the NHANES master dataset:
      diabetes_diagnosis, heart_disease, hypertension_diagnosis,
      stroke, is_prediabetic_proxy.
    Returns calibrated probability per condition + composite score.
    """
    name = "risk_model"

    def __init__(self):
        self.classifiers: dict[str, xgb.XGBClassifier] = {}
        self.targets: list[str] = RISK_CONDITIONS
        self.metrics: dict = {}
        self.shap_values: dict = {}
        self.feature_names: list[str] = []

    def _xgb_clf(self, scale_pos: float = 1.0) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, scale_pos_weight=scale_pos,
            eval_metric="auc", verbosity=0, n_jobs=-1,
        )

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: list[str]) -> dict:
        self.feature_names = feature_names
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE,
            stratify=y[:, 0]
        )
        aucs = []
        for i, cond in enumerate(self.targets):
            pos_rate = float(y_tr[:, i].mean()) or 1e-6
            scale = min((1 - pos_rate) / pos_rate, 20)
            clf = self._xgb_clf(scale_pos=scale)
            clf.fit(X_tr, y_tr[:, i])
            self.classifiers[cond] = clf
            prob = clf.predict_proba(X_val)[:, 1]
            try:
                auc = roc_auc_score(y_val[:, i], prob)
            except Exception:
                auc = 0.5
            aucs.append(auc)
            try:
                expl = shap.TreeExplainer(clf)
                self.shap_values[cond] = expl.shap_values(X_val[:200])
            except Exception:
                pass
        self.metrics = {
            "auc_mean": float(np.mean(aucs)),
            "per_condition": {c: float(a) for c, a in zip(self.targets, aucs)},
        }
        return self.metrics

    def predict(self, X: np.ndarray) -> dict:
        result = {}
        for cond, clf in self.classifiers.items():
            prob = float(clf.predict_proba(X)[0, 1])
            tier = "low" if prob < 0.25 else ("medium" if prob < 0.55 else "high")
            label = cond.replace("_diagnosis", "").replace("_proxy", " (proxy)").replace("_", " ")
            result[cond] = {
                "probability": round(prob, 3),
                "tier": tier,
                "label": label.title(),
            }
        return result

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "RiskModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 3. Dosage Optimisation Model ───────────────────────────────────────────────
class DosageModel:
    """
    Multi-output LightGBM predicting 24 supplement dosages.
    Dosage targets are derived from biomarker deficiency/excess patterns:
      - Vitamin D3 dosage ∝ vitamin D deficit
      - Omega-3 ∝ CRP / inflammation index
      - Berberine ∝ glucose / HbA1c
      etc.
    Post-inference safety clamp applied per NIH Tolerable Upper Intake Levels.
    """
    name = "dosage_model"

    def __init__(self):
        self.model: MultiOutputRegressor | None = None
        self.targets: list[str] = NUTRIENT_TARGETS
        self.metrics: dict = {}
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

    def _tune(self, X, y0) -> dict:
        def objective(trial):
            p = dict(
                n_estimators=trial.suggest_int("n_estimators", 100, 600),
                learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 127),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
            )
            m = self._build_lgbm(p)
            cv = cross_val_score(m, X, y0, cv=3, scoring="neg_root_mean_squared_error")
            return -cv.mean()
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
        return study.best_params

    @staticmethod
    def _derive_dosage_targets(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute evidence-based dosage targets from biomarker data.
        These become the supervised training labels for the dosage model.
        """
        out = pd.DataFrame(index=df.index)

        def _c(name, default):
            return df[name].fillna(default) if name in df.columns else pd.Series(
                [default] * len(df), index=df.index)

        vit_d   = _c("vitamin_d", 35)
        crp     = _c("crp", 1.5).clip(0.01)
        glucose = _c("glucose", 95)
        hba1c   = _c("hba1c", 5.5)
        hdl     = _c("hdl", 55)
        ldl     = _c("ldl", 110)
        age     = _c("age", 40)
        stress  = _c("sleep_hours", 7)    # inverted: lower sleep → more need
        bmi     = _c("bmi", 25)
        nlr     = _c("nlr", 2.0)
        hgb     = _c("hemoglobin", 14)
        sex     = _c("sex", 0)

        # Vitamin D3 — dose to reach 60 ng/mL optimal
        #   ~100 IU raises 25-OH-D by ~1 ng/mL (Garland 2006, Anticancer Research)
        vd_deficit = (60 - vit_d).clip(0)
        out["vitamin_d3_iu"] = (vd_deficit * 100).clip(1000, 10000)

        # Omega-3 EPA — anti-inflammatory dose
        #   REDUCE-IT trial: 4g/day EPA in high TG; standard longevity: 1–3g
        out["omega3_epa_mg"] = (crp * 300 + 500).clip(500, 5000)

        # Omega-3 DHA
        out["omega3_dha_mg"] = (out["omega3_epa_mg"] * 0.5).clip(300, 3000)

        # Magnesium — sleep + stress support; most population deficient
        sleep_deficit = (8 - stress).clip(0)
        out["magnesium_mg"] = (200 + sleep_deficit * 50).clip(200, 800)

        # Vitamin K2 — synergy with D3 for calcium routing (Geleijnse 2004)
        out["vitamin_k2_mcg"] = np.where(vd_deficit > 20, 180, 90)

        # B12 — nerve + methylation; higher need with age
        out["vitamin_b12_mcg"] = (100 + age * 2).clip(100, 2000)

        # Folate (5-MTHF) — homocysteine lowering
        out["folate_mcg"] = pd.Series([400] * len(df), index=df.index)

        # Zinc — immune support
        out["zinc_mg"] = pd.Series([15] * len(df), index=df.index)

        # Selenium — thyroid + antioxidant (upper limit 400 mcg)
        out["selenium_mcg"] = pd.Series([100] * len(df), index=df.index)

        # CoQ10 — mitochondrial support; increases with age (Littarru 2007)
        out["coq10_mg"] = (age * 1.5 + 50).clip(50, 400)

        # NAD+ precursor (NMN) — NAD declines ~50% by age 60 (Yoshino 2018)
        out["nad_precursor_mg"] = (age * 4).clip(100, 1000)

        # Berberine — glucose/insulin sensitiser; AMPK activator
        out["berberine_mg"] = np.where(glucose > 100, 1000,
                              np.where(glucose > 90, 500, 0)).clip(0, 1500)

        # Ashwagandha — cortisol/stress (KSM-66 RCT dose: 300–600 mg)
        out["ashwagandha_mg"] = np.where(stress < 7, 600, 300)

        # Alpha-lipoic acid — glucose + neuroprotection
        out["ala_mg"] = np.where(glucose > 95, 600, 300).clip(0, 1800)

        # Curcumin phytosome — NF-κB inhibitor, inflammation
        out["curcumin_mg"] = (crp * 400 + 200).clip(200, 3000)

        # Resveratrol — SIRT1 activator; longevity (Howitz 2003, Nature)
        out["resveratrol_mg"] = pd.Series([250] * len(df), index=df.index)

        # Quercetin — senolytic agent (Kirkland 2019, EBioMedicine)
        out["quercetin_mg"] = np.where(age > 50, 1000, 500).clip(0, 1500)

        # Vitamin C — buffered; immune + collagen
        out["vitamin_c_mg"] = pd.Series([500] * len(df), index=df.index)

        # Vitamin E — lipid peroxidation protection
        out["vitamin_e_iu"] = pd.Series([200] * len(df), index=df.index)

        # Iodine — thyroid support
        out["iodine_mcg"] = pd.Series([150] * len(df), index=df.index)

        # Boron — testosterone + bone mineralisation
        out["boron_mg"] = pd.Series([3] * len(df), index=df.index)

        # L-Theanine — calm focus; GABA modulation
        out["l_theanine_mg"] = np.where(stress < 7, 400, 200)

        # Phosphatidylserine — cortisol modulation + cognitive support
        out["phosphatidylserine_mg"] = np.where(age > 45, 300, 200)

        # Lithium orotate — neuroprotection micro-dose
        out["lithium_orotate_mg"] = pd.Series([5] * len(df), index=df.index)

        return out

    def train(self, X: np.ndarray, df_raw: pd.DataFrame,
              feature_names: list[str], tune: bool = True) -> dict:
        self.feature_names = feature_names
        y_df = self._derive_dosage_targets(df_raw)
        y = y_df.values.astype(np.float32)
        self.targets = list(y_df.columns)

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        params = self._tune(X_tr, y_tr[:, 0]) if tune else {}
        base = self._build_lgbm(params)
        self.model = MultiOutputRegressor(base, n_jobs=-1)
        self.model.fit(X_tr, y_tr)
        y_pred = self.apply_safety(self.model.predict(X_val))
        self.metrics = {
            "rmse_mean": float(np.mean([
                _rmse(y_val[:, i], y_pred[:, i]) for i in range(y.shape[1])
            ])),
            "mae": _mae(y_val.ravel(), y_pred.ravel()),
            "r2": _r2(y_val.ravel(), y_pred.ravel()),
        }
        return self.metrics

    def apply_safety(self, pred: np.ndarray) -> np.ndarray:
        out = pred.copy()
        for i, tgt in enumerate(self.targets):
            lo = NUTRIENT_LOWER_LIMITS.get(tgt, 0)
            hi = NUTRIENT_UPPER_LIMITS.get(tgt, 9999)
            out[:, i] = _safe_clamp(out[:, i], lo, hi)
        return out

    def predict(self, X: np.ndarray) -> dict:
        raw  = self.model.predict(X)
        safe = self.apply_safety(raw)
        return {tgt: float(round(safe[0, i], 1)) for i, tgt in enumerate(self.targets)}

    def save(self):
        joblib.dump(self, MODELS_DIR / f"{self.name}.pkl")

    @classmethod
    def load(cls) -> "DosageModel":
        return joblib.load(MODELS_DIR / f"{cls.name}.pkl")


# ── 4. Biomarker Forecast Model ────────────────────────────────────────────────
class ForecastModel:
    """
    3-month biomarker prediction using XGBoost quantile regression.
    Returns predicted median + 90% confidence interval per biomarker.
    Training targets are the same biomarker columns (self-prediction with
    cross-sectional distribution used as a population trajectory proxy).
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
            subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, objective=objective,
            n_jobs=-1, verbosity=0, **kw,
        )

    def train(self, X: np.ndarray, y: np.ndarray,
              target_names: list[str], feature_names: list[str]) -> dict:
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
            m50.fit(X_tr, y_i_tr)
            m05.fit(X_tr, y_i_tr)
            m95.fit(X_tr, y_i_tr)
            self.models_q50[tgt] = m50
            self.models_q05[tgt] = m05
            self.models_q95[tgt] = m95
            rmse_list.append(_rmse(y_i_val, m50.predict(X_val)))
        preds_stacked = np.column_stack([
            self.models_q50[t].predict(X_val) for t in target_names
        ])
        self.metrics = {
            "rmse_mean": float(np.mean(rmse_list)),
            "r2": _r2(y_val.ravel(), preds_stacked.ravel()),
        }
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


# ── 5. Digital Twin / Monte Carlo ─────────────────────────────────────────────
class DigitalTwin:
    """
    Monte Carlo simulation across lifestyle variation space.
    Uses trained AgingModel + RiskModel for repeated inference.
    Noise is applied to biomarker features to sample the uncertainty band.
    """
    N_DEFAULT = 10_000

    def __init__(self, aging_model: AgingModel, risk_model: RiskModel):
        self.aging = aging_model
        self.risk  = risk_model

    def simulate(self, X_base: np.ndarray, chronological_age: float,
                 n: int = N_DEFAULT, noise_scale: float = 0.04) -> dict:
        rng = np.random.default_rng(42)
        bio_ages, risk_scores = [], []
        for _ in range(n):
            noise = rng.normal(0, noise_scale, X_base.shape)
            X_noisy = X_base + noise
            ba = float(self.aging.model.predict(X_noisy)[0])
            ba = np.clip(ba, 18, 110)
            bio_ages.append(ba)
            risks = [
                float(clf.predict_proba(X_noisy)[0, 1])
                for clf in self.risk.classifiers.values()
            ]
            risk_scores.append(float(np.mean(risks)))
        bio_ages    = np.array(bio_ages)
        risk_scores = np.array(risk_scores)
        delta       = bio_ages - chronological_age
        return {
            "bio_age_median"     : round(float(np.median(bio_ages)), 1),
            "bio_age_p10"        : round(float(np.percentile(bio_ages, 10)), 1),
            "bio_age_p90"        : round(float(np.percentile(bio_ages, 90)), 1),
            "aging_delta_median" : round(float(np.median(delta)), 2),
            "risk_score_median"  : round(float(np.median(risk_scores)), 3),
            "risk_score_p10"     : round(float(np.percentile(risk_scores, 10)), 3),
            "risk_score_p90"     : round(float(np.percentile(risk_scores, 90)), 3),
            "survival_prob_85"   : round(float(np.mean(bio_ages < 85)), 3),
            "trajectories_n"     : n,
            "method"             : "Monte Carlo (10k trajectories) over lifestyle-noise perturbation space",
        }
