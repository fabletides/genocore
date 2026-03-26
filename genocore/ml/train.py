"""
GenoCore Training Pipeline — biologically-oriented, NHANES-based.

Usage:
    python -m ml.train                      # use default/uploaded CSV
    python -m ml.train --csv /path/to.csv  # explicit CSV path
    python -m ml.train --no-tune           # skip Optuna (fast dev run)
"""
from __future__ import annotations
import sys, time, json, argparse
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import (
    DATA_DIR, MODELS_DIR, RISK_CONDITIONS, FORECAST_TARGETS,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT, RANDOM_STATE,
)
from ml.features.engineer import GenoFeatureEngineer, compute_pheno_age
from ml.models.models import AgingModel, RiskModel, DosageModel, ForecastModel

try:
    import mlflow
    MLFLOW_OK = True
except ImportError:
    MLFLOW_OK = False


def banner(msg: str):
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}")


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and validate the 77-feature master dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Upload genocore_master_dataset.csv via the admin panel or provide --csv path."
        )
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Rows: {len(df):,}   Columns: {df.shape[1]}")

    # Basic numeric coercion for binary/flag columns
    bool_cols = [
        "diabetes_diagnosis", "heart_disease", "stroke", "cancer",
        "hypertension_diagnosis", "arthritis", "pregnancy",
        "is_smoker", "is_drinker", "short_sleeper", "highly_sedentary",
        "is_hypertensive_bp", "is_prediabetic_proxy", "is_diabetic_proxy",
        "crp_high_risk", "crp_low_risk", "snore", "sleep_disorder",
        "vigorous_activity", "binge_drinking", "us_born",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1)

    return df


def run_training(csv_path: Path | None = None, tune: bool = True) -> dict:
    if MLFLOW_OK:
        import mlflow as _mlf
        _mlf.set_tracking_uri(MLFLOW_TRACKING_URI)
        _mlf.set_experiment(MLFLOW_EXPERIMENT)

    csv = csv_path or DATA_DIR / "genocore_master_dataset.csv"
    df  = load_dataset(csv)

    # ── Feature Engineering ──────────────────────────────────────────────────
    banner("Biological Feature Engineering")
    fe = GenoFeatureEngineer()
    X  = fe.fit_transform(df)
    print(f"  Feature matrix: {X.shape}  ({len(fe.feature_names_)} features)")
    fe.save()

    # ── 1. Biological Age — PhenoAge target ──────────────────────────────────
    banner("Training: Biological Age Model  (LightGBM → PhenoAge calibration)")
    y_pheno = compute_pheno_age(df)
    print(f"  PhenoAge range: {y_pheno.min():.1f} – {y_pheno.max():.1f}  "
          f"mean={y_pheno.mean():.1f}")

    aging_model = AgingModel()
    t0 = time.time()
    _run = (_mlf.start_run(run_name="aging_model") if MLFLOW_OK else _DummyRun())
    with _run:
        m = aging_model.train(X, y_pheno, fe.feature_names_, tune=tune)
        print(f"  RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R²={m['r2']:.3f}  "
              f"[{time.time()-t0:.1f}s]")
        if MLFLOW_OK: _mlf.log_metrics(m)
        aging_model.save()

    # ── 2. Disease Risk — real diagnosis labels ──────────────────────────────
    banner("Training: Disease Risk Model  (XGBoost multi-label)")
    available_risk = [c for c in RISK_CONDITIONS if c in df.columns]
    if len(available_risk) < 2:
        print(f"  WARNING: only {len(available_risk)} risk columns found — check dataset.")
    y_risk = df[available_risk].fillna(0).values.astype(int)
    print(f"  Risk label prevalence:")
    for c, p in zip(available_risk, y_risk.mean(axis=0)):
        print(f"    {c}: {p:.3f}")

    risk_model = RiskModel()
    risk_model.targets = available_risk
    t0 = time.time()
    _run2 = (_mlf.start_run(run_name="risk_model") if MLFLOW_OK else _DummyRun())
    with _run2:
        m = risk_model.train(X, y_risk, fe.feature_names_)
        print(f"  AUC mean={m['auc_mean']:.3f}  [{time.time()-t0:.1f}s]")
        for k, v in m["per_condition"].items():
            print(f"    {k}: AUC={v:.3f}")
        if MLFLOW_OK: _mlf.log_metrics({"auc_mean": m["auc_mean"]})
        risk_model.save()

    # ── 3. Dosage Optimisation ───────────────────────────────────────────────
    banner("Training: Supplement Dosage Model  (LightGBM multi-output)")
    dosage_model = DosageModel()
    t0 = time.time()
    _run3 = (_mlf.start_run(run_name="dosage_model") if MLFLOW_OK else _DummyRun())
    with _run3:
        m = dosage_model.train(X, df, fe.feature_names_, tune=tune)
        print(f"  RMSE={m['rmse_mean']:.2f}  MAE={m['mae']:.2f}  R²={m['r2']:.3f}  "
              f"[{time.time()-t0:.1f}s]")
        if MLFLOW_OK: _mlf.log_metrics(m)
        dosage_model.save()

    # ── 4. Biomarker Forecast ────────────────────────────────────────────────
    banner("Training: Biomarker Forecast Model  (XGBoost quantile regression)")
    fc_targets = [c for c in FORECAST_TARGETS if c in df.columns]
    y_fc = df[fc_targets].fillna(df[fc_targets].median()).values.astype(np.float32)

    forecast_model = ForecastModel()
    t0 = time.time()
    _run4 = (_mlf.start_run(run_name="forecast_model") if MLFLOW_OK else _DummyRun())
    with _run4:
        m = forecast_model.train(X, y_fc, fc_targets, fe.feature_names_)
        print(f"  RMSE={m['rmse_mean']:.3f}  R²={m['r2']:.3f}  [{time.time()-t0:.1f}s]")
        if MLFLOW_OK: _mlf.log_metrics(m)
        forecast_model.save()

    # ── Metadata ─────────────────────────────────────────────────────────────
    meta = {
        "feature_names"    : fe.feature_names_,
        "risk_conditions"  : available_risk,
        "nutrient_targets" : dosage_model.targets,
        "forecast_targets" : fc_targets,
        "training_samples" : len(df),
        "bio_age_method"   : "PhenoAge (Levine et al. 2018, AGING journal)",
        "metrics": {
            "aging"   : aging_model.metrics,
            "risk"    : risk_model.metrics,
            "dosage"  : dosage_model.metrics,
            "forecast": forecast_model.metrics,
        },
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n✓ All models saved to {MODELS_DIR}/")
    print(json.dumps(meta["metrics"], indent=2))
    return meta


class _DummyRun:
    """Context manager stub when MLflow is not installed."""
    def __enter__(self): return self
    def __exit__(self, *_): pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GenoCore training pipeline")
    parser.add_argument("--csv",     type=str, default=None, help="Path to master CSV")
    parser.add_argument("--no-tune", action="store_true",    help="Skip Optuna tuning")
    args = parser.parse_args()
    csv_path = Path(args.csv) if args.csv else None
    run_training(csv_path=csv_path, tune=not args.no_tune)
