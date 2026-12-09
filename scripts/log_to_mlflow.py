"""Log DemandIQ's experiments to MLflow (local file store in ./mlruns, gitignored).

Run from the repo root:
    python scripts/log_to_mlflow.py

Then open the UI from the repo root (PowerShell, then bash):
    $env:MLFLOW_ALLOW_FILE_STORE="true"; mlflow ui --backend-store-uri ./mlruns
    MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
and go to http://127.0.0.1:5000 , experiment "DemandIQ".

MLflow 3.x puts the ./mlruns file store in maintenance mode: both the client and the UI refuse
it unless MLFLOW_ALLOW_FILE_STORE=true (this script sets it for itself). Without
--backend-store-uri, `mlflow ui` would default to sqlite:///mlflow.db when ./mlruns is absent,
so pass it explicitly. To move to the database backend later: `mlflow migrate-filestore`.

Nothing is trained or evaluated here: the script reads what the other scripts already wrote
(reports/baselines.csv, reports/test_results.md, models/*.json, reports/*.md, reports/figures)
and logs one run per model:

    stage       runs
    baseline    the 6 baselines (validation metrics from baselines.csv, test from test_results.md)
    candidate   LightGBM v1 raw, v1 ratio, raw lr0.1 (validation metrics from the model cards)
    final       the chosen model (final_choice.json + test metrics); tag final=true
    test-era    the final configuration refit on data to 2017-09-30 (the model scored on test)
    serving     the final configuration refit on all data (no held-out metrics)
    quantile    p10 / p90 models (models/lgbm_q10_*.json, lgbm_q90_*.json), whichever exist

Re-runs are idempotent: every existing run of the experiment is deleted (permanently) first,
so running it twice leaves one run per model.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # see the module docstring

import mlflow  # noqa: E402
from mlflow.entities import ViewType  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.main import parse_test_results  # noqa: E402  (also puts src/ on sys.path)

MLRUNS = ROOT / "mlruns"
EXPERIMENT = "DemandIQ"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
BASELINES_CSV = REPORTS / "baselines.csv"
TEST_RESULTS = REPORTS / "test_results.md"
HORIZONS = (7, 14, 30)
CANDIDATES = {
    "lgbm_raw": "LightGBM v1, raw target (Poisson)",
    "lgbm_ratio": "LightGBM v1, ratio to mean_28 (L2)",
    "lgbm_raw_lr0.1": "LightGBM raw, learning rate 0.1",
}
QUANTILE_MODELS = ("lgbm_q10_serve", "lgbm_q90_serve", "lgbm_q10_test", "lgbm_q90_test")
MAX_PARAM_LEN = 6000


# --- helpers --------------------------------------------------------------------------------

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def flatten(d: dict, prefix: str = "") -> dict[str, object]:
    """Nested dict -> {'a.b': scalar}; lists of scalars become comma-joined strings."""
    out: dict[str, object] = {}
    for k, v in d.items():
        key = f"{prefix}{k}".replace(" ", "_").replace("(", "").replace(")", "")
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list):
            if all(not isinstance(x, (dict, list)) for x in v):
                out[key] = ",".join(str(x) for x in v)
        else:
            out[key] = v
    return out


def log_params(params: dict) -> None:
    mlflow.log_params({k: str(v)[:MAX_PARAM_LEN] for k, v in params.items() if v is not None})


def metric_key(name: str) -> str:
    return name.lower().replace("-", "_")


def card_val_metrics(metrics: dict) -> dict[str, float]:
    """{'days_1_7': {'WAPE': ..}} -> {'val_wape_days_1_7': ..}."""
    return {f"val_{metric_key(m)}_{period}": float(v)
            for period, ms in metrics.items() for m, v in ms.items()}


def artifacts(*paths: Path) -> None:
    for p in paths:
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path="figures" if p.parent == FIGURES else None)


def figures(*names: str) -> list[Path]:
    return [FIGURES / n for n in names]


def test_metrics(test: dict, model_name: str) -> dict[str, float]:
    """WAPE days 1-7/14 from the horizon table, all days 1-30 metrics (more precise) from the
    all-metrics table. Values in the report are fractions after parse_test_results."""
    out: dict[str, float] = {}
    by_h = test.get("wape_by_horizon", {}).get(model_name, {})
    for col in ("days_1_7", "days_1_14", "days_1_30"):
        if isinstance(by_h.get(col), float):
            out[f"test_wape_{col}"] = by_h[col]
    for col, v in test.get("all_metrics_days_1_30", {}).get(model_name, {}).items():
        if isinstance(v, float):
            out[f"test_{col}_days_1_30"] = v
    return out


def reset_experiment(client: MlflowClient) -> str:
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        return client.create_experiment(EXPERIMENT)
    if exp.lifecycle_stage != "active":
        client.restore_experiment(exp.experiment_id)
    runs = client.search_runs([exp.experiment_id], run_view_type=ViewType.ALL, max_results=10_000)
    store = getattr(getattr(client, "_tracking_client", None), "store", None)
    for run in runs:
        if run.info.lifecycle_stage == "active":
            client.delete_run(run.info.run_id)
        # what 'mlflow gc' does, so deleted runs do not pile up in mlruns/
        if hasattr(store, "_hard_delete_run"):
            store._hard_delete_run(run.info.run_id)
    if runs:
        print(f"Deleted {len(runs)} existing run(s) of experiment {EXPERIMENT!r}")
    return exp.experiment_id


# --- runs -------------------------------------------------------------------------------------

def log_baselines(test: dict) -> list[str]:
    rows: dict[str, dict[str, float]] = {}
    with BASELINES_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = rows.setdefault(r["model"], {})
            for col in ("WAPE", "MAE", "RMSE", "sMAPE", "Bias"):
                m[f"val_{metric_key(col)}_days_1_{r['horizon_days']}"] = float(r[col])
    logged = []
    for name, val in rows.items():
        with mlflow.start_run(run_name=f"baseline: {name}"):
            mlflow.set_tags({"model_family": "baseline", "stage": "baseline"})
            log_params({"name": name, "validation_origins": "9 weekly, 2017-06-30 .. 2017-08-25"})
            mlflow.log_metrics({**val, **test_metrics(test, name)})
            artifacts(REPORTS / "baselines.md", BASELINES_CSV, TEST_RESULTS)
        logged.append(f"baseline: {name}")
    return logged


def log_candidates(choice: dict) -> list[str]:
    triggered = {c["variant"]: c.get("early_stopping_triggered") for c in choice.get("candidates", [])}
    logged = []
    for variant, description in CANDIDATES.items():
        card_path = MODELS / f"{variant}.json"
        if not card_path.exists():
            print(f"  skipped candidate {variant}: {card_path.relative_to(ROOT)} not found")
            continue
        card = read_json(card_path)
        es = dict(card.get("early_stopping", {}))
        if "triggered" not in es and variant in triggered:
            es["triggered"] = triggered[variant]
        with mlflow.start_run(run_name=f"candidate: {variant}"):
            mlflow.set_tags({"model_family": "lightgbm", "stage": "candidate", "variant": variant,
                             "chosen": str(variant == choice.get("chosen")).lower(),
                             "mlflow.note.content": description})
            log_params({
                "variant": variant,
                "target_mode": card.get("target_mode"),
                "lightgbm_version": card.get("lightgbm_version"),
                **flatten(card.get("params", {}), "lgb."),
                "best_iteration": card.get("best_iteration"),
                "refit_num_boost_round": card.get("refit_num_boost_round"),
                **flatten(es, "early_stopping."),
                **flatten(card.get("training_origins", {}), "training_origins."),
                **flatten(card.get("evaluation_origins", {}), "evaluation_origins."),
                "n_features": len(card.get("features", [])),
                "features": ",".join(card.get("features", [])),
            })
            mlflow.log_metrics({**card_val_metrics(card.get("metrics", {})),
                                "best_iteration": float(card.get("best_iteration", 0)),
                                **{f"train_seconds_{k}": float(v)
                                   for k, v in card.get("train_seconds", {}).items()}})
            artifacts(card_path, REPORTS / "lgbm_v1.md",
                      *figures("06_lgbm_by_horizon.png", "07_feature_importance.png"))
        logged.append(f"candidate: {variant}")
    return logged


def log_final(choice: dict, test: dict) -> list[str]:
    chosen = choice.get("chosen")
    if not chosen:
        print("  skipped final model: models/final_choice.json not found or has no 'chosen'")
        return []
    test_name = next((n for n in test.get("all_metrics_days_1_30", {}) if chosen in n), None)
    with mlflow.start_run(run_name=f"final: {chosen}"):
        mlflow.set_tags({"model_family": "lightgbm", "stage": "final", "final": "true",
                         "variant": chosen,
                         "mlflow.note.content": choice.get("reason", "")})
        log_params({
            "chosen": chosen,
            "target_mode": choice.get("target_mode"),
            **flatten(choice.get("params", {}), "lgb."),
            "num_boost_round": choice.get("num_boost_round"),
            "selection_rule": choice.get("selection_rule"),
            "decided_on": choice.get("decided_on"),
            "decided_before_test_evaluation": choice.get("decided_before_test_evaluation"),
            "test_period": "{start} .. {end}".format(**test["test_period"]) if "test_period" in test else None,
        })
        metrics = card_val_metrics(choice.get("validation_metrics", {}))
        if test_name:
            metrics.update(test_metrics(test, test_name))
        mlflow.log_metrics(metrics)
        artifacts(MODELS / "final_choice.json", MODELS / f"{chosen}.json", BASELINES_CSV,
                  *sorted(REPORTS.glob("*.md")), *sorted(FIGURES.glob("*.png")))
    return [f"final: {chosen}"]


def log_refit(name: str, stage: str, test: dict, chosen: str | None) -> list[str]:
    card_path = MODELS / f"{name}.json"
    if not card_path.exists():
        print(f"  skipped {stage} model {name}: {card_path.relative_to(ROOT)} not found")
        return []
    card = read_json(card_path)
    with mlflow.start_run(run_name=f"{stage}: {name}"):
        mlflow.set_tags({"model_family": "lightgbm", "stage": stage, "variant": name,
                         "based_on": str(card.get("based_on")),
                         "mlflow.note.content": card.get("purpose", "")})
        log_params({
            "variant": name,
            "based_on": card.get("based_on"),
            "target_mode": card.get("target_mode"),
            "lightgbm_version": card.get("lightgbm_version"),
            **flatten(card.get("params", {}), "lgb."),
            "num_boost_round": card.get("num_boost_round"),
            **flatten(card.get("training_origins", {}), "training_origins."),
            "training_rows": card.get("training_rows"),
            "last_target_date": card.get("last_target_date"),
            "data_end": card.get("data_end"),
            "trained_on": card.get("trained_on"),
        })
        metrics: dict[str, float] = {}
        if "train_seconds" in card:
            metrics["train_seconds"] = float(card["train_seconds"])
        if stage == "test-era":  # this refit is the model scored in reports/test_results.md
            if "reproduced_test_wape_days_1_30" in card:
                metrics["reproduced_test_wape_days_1_30"] = float(card["reproduced_test_wape_days_1_30"])
            test_name = next((n for n in test.get("all_metrics_days_1_30", {}) if chosen and chosen in n), None)
            if test_name:
                metrics.update(test_metrics(test, test_name))
            extra = [TEST_RESULTS, *figures("08_test_by_horizon.png")]
        else:
            extra = []
        if metrics:
            mlflow.log_metrics(metrics)
        artifacts(card_path, *extra)
    return [f"{stage}: {name}"]


def log_quantiles() -> list[str]:
    logged = []
    reports = [p for p in REPORTS.glob("*.md") if any(w in p.stem for w in ("interval", "quantile", "inventory"))]
    figs = [p for p in FIGURES.glob("*.png") if any(w in p.stem for w in ("interval", "quantile", "inventory", "coverage"))]
    found = {p.stem for q in ("q10", "q90") for p in MODELS.glob(f"lgbm_{q}_*.json")}
    for name in sorted(set(QUANTILE_MODELS) | found):
        card_path = MODELS / f"{name}.json"
        if not card_path.exists():
            print(f"  skipped quantile model {name}: {card_path.relative_to(ROOT)} not found")
            continue
        card = read_json(card_path)
        flat = flatten(card)
        metric_words = ("metric", "coverage", "pinball", "wape", "width", "seconds")
        metrics = {metric_key(k): float(v) for k, v in flat.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)
                   and any(w in k.lower() for w in metric_words) and not k.startswith("params.")}
        params = {k: v for k, v in flat.items() if metric_key(k) not in metrics}
        with mlflow.start_run(run_name=f"quantile: {name}"):
            mlflow.set_tags({"model_family": "lightgbm", "stage": "quantile", "variant": name,
                             "quantile": "0.1" if "q10" in name else "0.9",
                             "mlflow.note.content": str(card.get("purpose", ""))})
            log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            artifacts(card_path, *reports, *figs)
        logged.append(f"quantile: {name}")
    return logged


def main() -> None:
    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS.as_uri())  # file:///.../mlruns
    client = MlflowClient()
    exp_id = reset_experiment(client)
    mlflow.set_experiment(experiment_id=exp_id)

    choice = read_json(MODELS / "final_choice.json") if (MODELS / "final_choice.json").exists() else {}
    test = parse_test_results(TEST_RESULTS.read_text(encoding="utf-8")) if TEST_RESULTS.exists() else {}
    if not test:
        print("  reports/test_results.md not found: no test metrics logged")

    logged = []
    if BASELINES_CSV.exists():
        logged += log_baselines(test)
    else:
        print("  skipped baselines: reports/baselines.csv not found")
    logged += log_candidates(choice)
    logged += log_final(choice, test)
    logged += log_refit("lgbm_raw_test", "test-era", test, choice.get("chosen"))
    logged += log_refit("lgbm_serve", "serving", test, choice.get("chosen"))
    logged += log_quantiles()

    print(f"Logged {len(logged)} run(s) to experiment {EXPERIMENT!r} at {mlflow.get_tracking_uri()}:")
    for name in logged:
        print(f"  {name}")
    print("Open the UI from the repo root with (PowerShell):\n"
          '  $env:MLFLOW_ALLOW_FILE_STORE="true"; mlflow ui --backend-store-uri ./mlruns')


if __name__ == "__main__":
    main()
