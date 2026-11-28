# mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
#
# Step 1 of 2: model selection for the SBA default (PD) model, in the style of hw4.py.
#   uv run python -m final_project_mlops.training.select_sba_model
# Step 2: generate_sba_model.py adds the SHAP explainer and the UMAP embedding.
from __future__ import annotations

from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from final_project_mlops.training.sba import (
    FEATURES,
    TARGET,
    THRESHOLD,
    YEAR,
    clean,
    evaluate,
    time_split,
)

# ============================================================
# 1. Configuration
# ============================================================
TRACKING_URI = "http://127.0.0.1:8080"
EXPERIMENT_NAME = "sba-default-selection"
REGISTERED_MODEL_NAME = "sba-default"
CSV_PATH = "data/SBAnational.csv"
REPLAY_PATH = "data/sba_replay.csv"

FIRST_FY = 1990      # before 1989 only a few thousand loans per year, ~40% of them
                     # charged off: the surviving records look selected, not representative
LAST_FY = 2009       # loans approved after ~2009 had little time to default before the
                     # data was compiled, so their low default rate is partly censoring
TRAIN_UNTIL = 2002   # approval FY <= 2002 : fit
VALID_UNTIL = 2004   # 2003-2004           : choose
TEST_UNTIL = 2006    # 2005-2006           : final score of the winner
                     # 2007-2009           : replay through the API (drift demo)

PRIMARY_METRIC = "valid_pr_auc"      # higher is better
SECONDARY_METRIC = "valid_brier"     # lower is better (tie-breaker)
TOLERANCE = 0.002

# MLflow 3 saves sklearn models with skops and refuses types it was not told to trust.
# We train these files ourselves: trees (RF, HGB) and numpy.dtype (SimpleImputer).
TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def candidates() -> dict[str, Any]:
    """name -> unfitted model. Add or change candidates here."""
    return {
        "logreg": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=100,
            max_samples=0.3, n_jobs=-1, random_state=42,
        ),
        "hgb_default": HistGradientBoostingClassifier(random_state=42),
        "hgb_deeper": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=500, max_leaf_nodes=63, random_state=42,
        ),
    }


# ============================================================
# 2. Compare runs (pure function: unit-tested without MLflow)
# ============================================================
def pick_best(
    results: list[dict],
    primary: str = PRIMARY_METRIC,
    secondary: str = SECONDARY_METRIC,
    tolerance: float = TOLERANCE,
) -> dict:
    """Highest primary metric wins; runs within `tolerance` of it are tied,
    and the tie goes to the lowest secondary metric."""
    valid = [r for r in results if primary in r["metrics"] and secondary in r["metrics"]]
    if not valid:
        raise ValueError(f"no run has both '{primary}' and '{secondary}'")
    best_primary = max(r["metrics"][primary] for r in valid)
    tied = [r for r in valid if best_primary - r["metrics"][primary] <= tolerance]
    return min(tied, key=lambda r: r["metrics"][secondary])


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ============================================================
    # 3. Load and split data
    # ============================================================
    data = clean(pd.read_csv(CSV_PATH, low_memory=False))
    data = data[data[YEAR].between(FIRST_FY, LAST_FY)]
    train, valid, test, replay = time_split(data, TRAIN_UNTIL, VALID_UNTIL, TEST_UNTIL)
    for split_name, part in [("train", train), ("valid", valid), ("test", test), ("replay", replay)]:
        print(f"{split_name:6s} n={len(part):7d} default_rate={part[TARGET].mean():.3f}")
    replay.sort_values(YEAR).to_csv(REPLAY_PATH, index=False)

    # ============================================================
    # 4. Train each candidate as its own MLflow run
    # ============================================================
    results = []
    with mlflow.start_run(run_name="selection") as parent:
        mlflow.log_params({
            "first_fy": FIRST_FY, "last_fy": LAST_FY,
            "train_until": TRAIN_UNTIL, "valid_until": VALID_UNTIL, "test_until": TEST_UNTIL,
            "primary_metric": PRIMARY_METRIC, "secondary_metric": SECONDARY_METRIC,
            "threshold": THRESHOLD,
        })

        for name, model in candidates().items():
            with mlflow.start_run(run_name=name, nested=True) as run:
                model.fit(train[FEATURES], train[TARGET])
                metrics = evaluate(model, valid, prefix="valid_")

                mlflow.log_param("candidate", name)
                mlflow.log_params({k: v for k, v in model.get_params().items()
                                   if isinstance(v, (int, float, str, bool)) and "__" not in k})
                mlflow.log_metrics(metrics)
                example = train[FEATURES].head(5)
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(example, model.predict_proba(example)),
                    input_example=example,
                    pyfunc_predict_fn="predict_proba",   # column 1 = P(default)
                    skops_trusted_types=TRUSTED_TYPES,
                )

                results.append({"run_id": run.info.run_id, "name": name, "metrics": metrics})
                print(f"Run ID: {run.info.run_id} | {name:14s} | "
                      f"pr_auc={metrics['valid_pr_auc']:.4f} brier={metrics['valid_brier']:.4f} "
                      f"roc_auc={metrics['valid_roc_auc']:.4f} | "
                      f"accuracy={metrics['valid_accuracy']:.4f} f1={metrics['valid_f1']:.4f}")

        # ============================================================
        # 5. Select the best run
        # ============================================================
        best = pick_best(results)
        print("=" * 70)
        print(f"BEST: {best['name']}  run_id={best['run_id']}")
        print("=" * 70)

        # ============================================================
        # 6. Score the winner once on the untouched test years
        # ============================================================
        best_model = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
        test_metrics = evaluate(best_model, test, prefix="test_")
        with mlflow.start_run(run_id=best["run_id"], nested=True):
            mlflow.log_metrics(test_metrics)
            mlflow.set_tag("selected", "true")
        mlflow.log_param("best_run_id", best["run_id"])
        mlflow.log_param("best_candidate", best["name"])
        print({k: round(v, 4) for k, v in test_metrics.items()})

    # ============================================================
    # 7. Register only the winner
    # ============================================================
    version = mlflow.register_model(f"runs:/{best['run_id']}/model", REGISTERED_MODEL_NAME)
    print(f"Registered {REGISTERED_MODEL_NAME} version {version.version} (parent run {parent.info.run_id})")
    print("Next: uv run python -m final_project_mlops.training.generate_sba_model")


if __name__ == "__main__":
    main()
