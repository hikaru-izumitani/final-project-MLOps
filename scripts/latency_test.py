"""Measure response times of the running API (performance test for the demo).

    uv run python scripts/latency_test.py                # defaults below
    uv run python scripts/latency_test.py --n 50 --concurrency 10

Run it with Arize switched off, so these test calls do not end up in the
monitoring data (start the API and the worker with ARIZE_ENABLED=false).

What it measures, one request after another unless noted:
  1. POST predict  block=false  -> 202: score + save + enqueue, no waiting
  2. POST predict  block=true   -> 201: also waits for SHAP and UMAP (Celery)
  3. GET  /predictions/{id}     -> 200: read back from SQLite
  4. POST predict  block=false, --concurrency parallel clients: throughput
  5. GET  /predictions/{id}, --concurrency parallel clients: reads only

Inputs are real loans from data/sba_replay.csv. Standard library only (plus pandas).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from final_project_mlops.training.sba import FEATURES

URL = "{api}/v1/sba-default/version/2/predict?block={block}"


def call(method: str, url: str, body: dict | None = None) -> tuple[int, float, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
            status = response.status
    except urllib.error.HTTPError as error:
        payload, status = {"error": error.read().decode(errors="replace")}, error.code
    return status, (time.perf_counter() - start) * 1000, payload


def summary(name: str, results: list[tuple[int, float, dict]], expected: int) -> dict:
    ms = sorted(r[1] for r in results)
    ok = sum(1 for r in results if r[0] == expected)
    p95 = ms[min(len(ms) - 1, int(round(0.95 * (len(ms) - 1))))]
    row = {"test": name, "n": len(ms), "ok": ok, "median_ms": round(statistics.median(ms), 1),
           "p95_ms": round(p95, 1), "max_ms": round(ms[-1], 1)}
    print(f"{name:38s} n={row['n']:4d} ok={ok:4d}  median={row['median_ms']:8.1f} ms"
          f"  p95={row['p95_ms']:8.1f} ms  max={row['max_ms']:8.1f} ms")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=50, help="requests per sequential test")
    parser.add_argument("--n-block", type=int, default=20, help="requests for block=true (slower)")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--n-load", type=int, default=200, help="requests in the parallel test")
    args = parser.parse_args()

    rows = pd.read_csv("data/sba_replay.csv").sample(max(args.n, args.n_block, args.n_load), random_state=7)
    bodies = [{"features": {f: (None if pd.isna(r[f]) else float(r[f])) for f in FEATURES}}
              for _, r in rows.iterrows()]

    call("GET", f"{args.api}/health")                         # warm the connection
    results = []

    fast = [call("POST", URL.format(api=args.api, block="false"), b) for b in bodies[:args.n]]
    results.append(summary("predict block=false (label only)", fast, 202))

    full = [call("POST", URL.format(api=args.api, block="true"), b) for b in bodies[:args.n_block]]
    results.append(summary("predict block=true (with SHAP + UMAP)", full, 201))

    ids = [r[2]["id"] for r in fast if "id" in r[2]]
    reads = [call("GET", f"{args.api}/predictions/{i}") for i in ids]
    results.append(summary("GET /predictions/{id}", reads, 200))

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        load = list(pool.map(lambda b: call("POST", URL.format(api=args.api, block="false"), b),
                             bodies[:args.n_load]))
        seconds = time.perf_counter() - start
    row = summary(f"predict block=false x{args.concurrency} parallel", load, 202)
    row["throughput_rps"] = round(len(load) / seconds, 1)
    print(f"{'':38s} throughput = {row['throughput_rps']} requests/s")
    results.append(row)

    # 5. Reads only (no database writes, no Redis): if these scale in parallel while
    #    the predict calls above do not, the shared bottleneck is the write path.
    read_ids = [ids[i % len(ids)] for i in range(args.n_load)]
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        parallel_reads = list(pool.map(lambda i: call("GET", f"{args.api}/predictions/{i}"), read_ids))
        seconds = time.perf_counter() - start
    row = summary(f"GET /predictions/{{id}} x{args.concurrency} parallel", parallel_reads, 200)
    row["throughput_rps"] = round(len(parallel_reads) / seconds, 1)
    print(f"{'':38s} throughput = {row['throughput_rps']} requests/s")
    results.append(row)

    out = Path("data/latency_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
