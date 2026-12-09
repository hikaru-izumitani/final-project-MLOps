"""Where do the ~13 ms of one prediction go? Times each step of the scoring path
in isolation (no HTTP, no database, no Celery).

    uv run python scripts/profile_predict.py      # needs the MLflow server on :8080

Steps timed, each repeated --n times on real loans (median reported):
  1. build the one-row pandas DataFrame      (MlflowGateway._row)
  2. MLflow pyfunc predict on that DataFrame  (what the API does today)
  3. the same model via mlflow.sklearn, predict_proba on a numpy array (no pyfunc, no pandas)
"""
from __future__ import annotations

import argparse
import statistics
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from final_project_mlops.training.sba import FEATURES

URI = "models:/sba-default/2"


def timed(fn, n: int) -> float:
    fn()                                        # warm-up call, not counted
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)

    pyfunc_model = mlflow.pyfunc.load_model(URI)
    names = list(pyfunc_model.metadata.get_input_schema().input_names())
    rows = pd.read_csv("data/sba_replay.csv").sample(50, random_state=3)
    feature_dicts = [{f: (None if pd.isna(r[f]) else float(r[f])) for f in FEATURES} for _, r in rows.iterrows()]
    i = {"k": 0}

    def next_features():
        i["k"] = (i["k"] + 1) % len(feature_dicts)
        return feature_dicts[i["k"]]

    def build_df():
        f = next_features()
        return pd.DataFrame([[f[n] for n in names]], columns=names, dtype="float64")

    df = build_df()
    t_df = timed(build_df, args.n)
    t_pyfunc = timed(lambda: pyfunc_model.predict(df), args.n)
    t_both = timed(lambda: pyfunc_model.predict(build_df()), args.n)

    print(f"1. build one-row DataFrame        {t_df:7.3f} ms")
    print(f"2. pyfunc.predict(DataFrame)      {t_pyfunc:7.3f} ms")
    print(f"   1+2 together (today's path)    {t_both:7.3f} ms")

    try:
        sk_model = mlflow.sklearn.load_model(URI)
        x = np.array([[np.nan if df.iloc[0][n] is None else df.iloc[0][n] for n in names]], dtype=float)
        t_sk_np = timed(lambda: sk_model.predict_proba(x), args.n)
        t_sk_df = timed(lambda: sk_model.predict_proba(df), args.n)
        print(f"3. sklearn predict_proba(numpy)   {t_sk_np:7.3f} ms")
        print(f"   sklearn predict_proba(DataFrame){t_sk_df:6.3f} ms")
        print(f"\npyfunc overhead over plain sklearn: {t_pyfunc - t_sk_df:6.3f} ms")
    except Exception as error:  # noqa: BLE001 - model may not be a plain sklearn flavor
        print(f"3. could not load as mlflow.sklearn: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
