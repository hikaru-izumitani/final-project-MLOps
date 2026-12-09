"""Send loans through the running API so Arize gets predictions and actuals.

    # 1. pre-recession baseline (FY 2003-2004, the years the model was chosen on)
    uv run python scripts/replay_arize.py baseline --n 1000
    # 2. later (a separate time window in Arize): the Great Recession years
    uv run python scripts/replay_arize.py replay --n 1500

For every loan: POST .../predict?block=false (the Celery worker computes SHAP and
UMAP and then logs the prediction to Arize), then, after all predictions, POST
/predictions/{id}/actual with the true outcome (logged to Arize as the actual).

Needs the API (uvicorn), Redis and the Celery worker running, with Arize enabled.
Every sent id is written to data/replay_sent_<period>.csv, so actuals can be
re-sent with --actuals-only if that step was interrupted.
Standard library only (urllib), apart from pandas for the data.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from final_project_mlops.training.sba import FEATURES, TARGET, YEAR, clean

CSV_PATH = Path("data/SBAnational.csv")
REPLAY_PATH = Path("data/sba_replay.csv")
MODEL, VERSION = "sba-default", "2"
LABELS = {0: "paid_in_full", 1: "charged_off"}
PERIODS = {"baseline": (2003, 2004), "replay": (2007, 2009)}


def load(period: str, n: int, seed: int) -> pd.DataFrame:
    first, last = PERIODS[period]
    if period == "replay":
        data = pd.read_csv(REPLAY_PATH)
    else:
        data = clean(pd.read_csv(CSV_PATH, low_memory=False))
    data = data[data[YEAR].between(first, last)]
    # the same number of loans from each year, so no single year dominates
    years = sorted(data[YEAR].unique())
    per_year = max(1, n // len(years))
    parts = [data[data[YEAR] == y].sample(min(per_year, (data[YEAR] == y).sum()), random_state=seed)
             for y in years]
    return pd.concat(parts).sort_values(YEAR)


def post(url: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, {"error": error.read().decode(errors="replace")}


def features_of(row: pd.Series) -> dict[str, float | None]:
    return {name: (None if pd.isna(row[name]) else float(row[name])) for name in FEATURES}


def send_predictions(api: str, data: pd.DataFrame, log_path: Path) -> list[tuple[str, str]]:
    url = f"{api}/v1/{MODEL}/version/{VERSION}/predict?block=false"
    sent: list[tuple[str, str]] = []
    errors = 0
    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prediction_id", "actual", YEAR])
        for i, (_, row) in enumerate(data.iterrows(), 1):
            status, body = post(url, {"features": features_of(row)})
            if status in (201, 202):
                actual = LABELS[int(row[TARGET])]
                writer.writerow([body["id"], actual, int(row[YEAR])])
                sent.append((body["id"], actual))
            else:
                errors += 1
                print(f"  predict failed ({status}): {str(body)[:200]}")
                if errors >= 5 and not sent:
                    sys.exit("stopping: the first requests all failed (is the API running?)")
            if i % 100 == 0:
                print(f"  {i}/{len(data)} predictions sent")
    print(f"predictions: {len(sent)} sent, {errors} failed -> {log_path}")
    return sent


def send_actuals(api: str, sent: list[tuple[str, str]]) -> None:
    errors = 0
    for i, (pid, actual) in enumerate(sent, 1):
        status, body = post(f"{api}/predictions/{pid}/actual", {"actual": actual})
        if status != 200:
            errors += 1
            print(f"  actual failed for {pid} ({status}): {str(body)[:200]}")
        if i % 100 == 0:
            print(f"  {i}/{len(sent)} actuals sent")
    print(f"actuals: {len(sent) - errors} sent, {errors} failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("period", choices=sorted(PERIODS))
    parser.add_argument("--n", type=int, default=1000, help="number of loans (split evenly by year)")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wait", type=int, default=120,
                        help="seconds between predictions and actuals, so the worker can log them first")
    parser.add_argument("--actuals-only", action="store_true",
                        help="only (re)send actuals from data/replay_sent_<period>.csv")
    args = parser.parse_args()
    log_path = Path(f"data/replay_sent_{args.period}.csv")

    if args.actuals_only:
        with log_path.open() as f:
            sent = [(r["prediction_id"], r["actual"]) for r in csv.DictReader(f)]
    else:
        data = load(args.period, args.n, args.seed)
        print(f"{args.period}: {len(data)} loans, FY {PERIODS[args.period]}, "
              f"actual default rate {data[TARGET].mean():.1%}")
        sent = send_predictions(args.api, data, log_path)
        print(f"waiting {args.wait}s for the worker to log the predictions to Arize ...")
        time.sleep(args.wait)
    send_actuals(args.api, sent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
