"""Measure GET /predictions/{id}/explainer (neighbour search + LLM call).

    uv run python scripts/explainer_latency.py            # 10 calls, 3 s apart
    uv run python scripts/explainer_latency.py --n 5 --pause 5

Each round: POST predict with block=true (so SHAP and UMAP are stored), then time
the explainer call for that prediction. Calls are spaced out (--pause) to stay
within the LLM provider's rate limit. Run the API and worker with
ARIZE_ENABLED=false so these predictions are not sent to Arize.

The API log splits the time: "llm <provider>:<model> X.XXs" is the LLM call alone;
"explanation ... seconds=" is the whole explainer. The rest is the neighbour search
and the checks on the LLM text.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from final_project_mlops.training.sba import FEATURES


def call(method: str, url: str, body: dict | None = None, timeout: float = 120) -> tuple[int, float, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload, status = json.loads(response.read()), response.status
    except urllib.error.HTTPError as error:
        payload, status = {"error": error.read().decode(errors="replace")}, error.code
    return status, (time.perf_counter() - start) * 1000, payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--pause", type=float, default=3.0, help="seconds between explainer calls")
    args = parser.parse_args()

    rows = pd.read_csv("data/sba_replay.csv").sample(args.n, random_state=11)
    results, sample = [], None
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        body = {"features": {f: (None if pd.isna(r[f]) else float(r[f])) for f in FEATURES}}
        status, _, pred = call("POST", f"{args.api}/v1/sba-default/version/2/predict?block=true", body)
        if status != 201:
            print(f"{i:2d}. predict failed ({status}): {str(pred)[:150]}")
            continue
        status, ms, payload = call("GET", f"{args.api}/predictions/{pred['id']}/explainer")
        results.append((status, ms))
        extra = f"neighbours={len(payload.get('nearest_predictions', []))}" if status == 200 else str(payload)[:120]
        print(f"{i:2d}. explainer {status}  {ms:8.0f} ms  {extra}")
        if status == 200 and sample is None:
            sample = payload
        time.sleep(args.pause)

    ok = sorted(ms for status, ms in results if status == 200)
    print("\nstatus counts:", dict(Counter(status for status, _ in results)))
    if ok:
        p95 = ok[min(len(ok) - 1, int(round(0.95 * (len(ok) - 1))))]
        print(f"explainer (200 only): n={len(ok)}  median={statistics.median(ok):.0f} ms  "
              f"p95={p95:.0f} ms  min={ok[0]:.0f} ms  max={ok[-1]:.0f} ms")
    if sample:
        print("\nsample summary:", sample.get("summary"))
        for d in sample.get("differences", []):
            print("  -", d)
        print("llm_model:", sample.get("llm_model"))
    Path("data/explainer_latency.json").write_text(json.dumps(
        {"results": results, "sample_summary": sample and sample.get("summary")}, indent=2))
    print("saved data/explainer_latency.json")


if __name__ == "__main__":
    main()
