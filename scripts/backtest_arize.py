"""Log the replayed predictions again, WITH their known outcomes, as a separate
Arize model ("sba-default-backtest"), so performance metrics are available at once.

    uv run python scripts/backtest_arize.py            # after replay_arize.py

Why: the production model "sba-default" gets its actuals later, as in real life
(loan outcomes arrive years after the prediction), and Arize joins such delayed
actuals only once a day (05:00 UTC). For the historical replay the outcomes are
already known, so this backtest sends prediction + actual in one record: no join.

- Reads the ids in data/replay_sent_baseline.csv and data/replay_sent_replay.csv,
  loads each stored prediction (score, label, SHAP, UMAP, actual) from the database.
- Builds the same payload as the API (ArizeGateway), adds actual_label, renames
  the model and tags the period ("baseline" / "replay") for filtering in Arize.
- A separate model name, because re-sending the same prediction_id to
  "sba-default" would count every prediction twice.
- Ids sent successfully go to data/backtest_sent.csv and are skipped on a rerun.

Needs only the database and the Arize keys (.env); the API and worker can be off.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from final_project_mlops.adapters.arize_gateway import ArizeGateway, _failure
from final_project_mlops.adapters.db.repository import SqlPredictionRepository
from final_project_mlops.bootstrap import get_monitor, get_session_factory

BACKTEST_MODEL = "sba-default-backtest"
PERIODS = ["baseline", "replay"]
SENT_PATH = Path("data/backtest_sent.csv")
BATCH = 200


def ids_to_send() -> list[tuple[str, str]]:
    done = set()
    if SENT_PATH.exists():
        with SENT_PATH.open() as f:
            done = {row["prediction_id"] for row in csv.DictReader(f)}
    todo = []
    for period in PERIODS:
        path = Path(f"data/replay_sent_{period}.csv")
        if not path.exists():
            print(f"skip {period}: {path} not found")
            continue
        with path.open() as f:
            todo += [(r["prediction_id"], period) for r in csv.DictReader(f) if r["prediction_id"] not in done]
    return todo


def main() -> int:
    monitor = get_monitor()
    if not isinstance(monitor, ArizeGateway):
        print("Arize monitoring is off (ARIZE_ENABLED / ARIZE_API_KEY / ARIZE_SPACE_ID): nothing sent")
        return 1
    todo = ids_to_send()
    print(f"{len(todo)} predictions to send as {BACKTEST_MODEL!r}")

    session = get_session_factory()()
    repo = SqlPredictionRepository(session)
    new_file = not SENT_PATH.exists()
    sent = skipped = failed = 0
    with SENT_PATH.open("a", newline="") as log:
        writer = csv.writer(log)
        if new_file:
            writer.writerow(["prediction_id", "period"])
        for start in range(0, len(todo), BATCH):
            futures = []
            for pid, period in todo[start:start + BATCH]:
                prediction = repo.get(pid)
                if prediction is None or prediction.actual_str is None or not prediction.shap_values:
                    skipped += 1          # not stored, no actual yet, or SHAP not computed
                    continue
                payload = monitor._prediction_payload(prediction)
                payload["model_name"] = BACKTEST_MODEL
                payload["actual_label"] = prediction.actual_str
                payload["tags"] = {**(payload.get("tags") or {}), "period": period}
                futures.append((pid, period, monitor._submit(payload)))
            for pid, period, future in futures:
                try:
                    reason = _failure(future.result(timeout=60))
                except Exception as error:  # noqa: BLE001 - counted and printed
                    reason = f"{type(error).__name__}: {error}"
                if reason:
                    failed += 1
                    print(f"  failed {pid}: {reason[:200]}")
                else:
                    sent += 1
                    writer.writerow([pid, period])
            log.flush()
            print(f"  {min(start + BATCH, len(todo))}/{len(todo)} processed")
    session.close()
    print(f"sent {sent}, skipped {skipped}, failed {failed} (rerun to retry the failed ones)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
