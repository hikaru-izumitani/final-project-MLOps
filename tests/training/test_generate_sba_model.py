"""Unit tests for SBA cleaning and training. No MLflow server and no real data needed."""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from final_project_mlops.training.sba import (
    FEATURES,
    LEAKAGE_COLUMNS,
    TARGET,
    YEAR,
    clean,
    evaluate,
    make_explainer,
    shap_frame,
    time_split,
)
from final_project_mlops.training.select_sba_model import pick_best


def raw_rows(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic rows with the same columns and string formats as SBAnational.csv."""
    rng = np.random.default_rng(seed)
    gross = rng.integers(5_000, 500_000, n)
    term = rng.choice([36, 60, 84, 120, 240, 300], n)
    # make default depend on new business and loan size so the model has signal
    new_exist = rng.choice([1, 2], n)
    p = 0.08 + 0.25 * (new_exist == 2) + 0.15 * (gross < 50_000)
    status = np.where(rng.random(n) < p, "CHGOFF", "P I F")
    return pd.DataFrame({
        "LoanNr_ChkDgt": np.arange(n),
        "Name": "ACME",
        "City": "LOGAN",
        "State": rng.choice(["UT", "CA", "NY"], n),
        "Zip": 84321,
        "Bank": "BANK",
        "BankState": rng.choice(["UT", "CA", "NY"], n),
        "NAICS": rng.choice([722511, 236115, 0, 445110], n),
        "ApprovalDate": "28-Feb-97",
        "ApprovalFY": rng.choice(["2001", "2003", "2005", "2007", "1976A"], n),
        "Term": term,
        "NoEmp": rng.integers(0, 50, n),
        "NewExist": new_exist,
        "CreateJob": rng.integers(0, 5, n),
        "RetainedJob": rng.integers(0, 10, n),
        "FranchiseCode": rng.choice([0, 1, 78760], n),
        "UrbanRural": rng.choice([0, 1, 2], n),
        "RevLineCr": rng.choice(["Y", "N", "0", "T"], n),
        "LowDoc": rng.choice(["Y", "N", "C"], n),
        "ChgOffDate": None,
        "DisbursementDate": "31-Jul-98",
        "DisbursementGross": [f"${g:,.2f} " for g in gross],
        "BalanceGross": "$0.00 ",
        "MIS_Status": status,
        "ChgOffPrinGr": "$0.00 ",
        "GrAppv": [f"${g:,.2f} " for g in gross],
        "SBA_Appv": [f"${g * 0.75:,.2f} " for g in gross],
    })


def test_clean_outputs_only_features_target_year():
    df = clean(raw_rows())
    assert list(df.columns) == [*FEATURES, TARGET, YEAR]
    for col in LEAKAGE_COLUMNS:
        assert col not in df.columns


def test_clean_parses_money_and_ratio():
    df = clean(raw_rows())
    assert df["gross_approved"].dtype.kind == "f"
    assert df["sba_share"].between(0.74, 0.76).all()


def test_clean_maps_target_and_drops_unresolved_loans():
    raw = raw_rows(10)
    raw.loc[0, "MIS_Status"] = np.nan
    df = clean(raw)
    assert 0 not in df.index
    assert set(df[TARGET].unique()) <= {0, 1}


def test_clean_handles_stray_codes():
    df = clean(raw_rows())
    assert set(df["rev_line_cr"].dropna().unique()) <= {0.0, 1.0}   # '0' and 'T' become NaN
    assert set(df["urban_rural"].dropna().unique()) <= {1, 2}       # 0 (undefined) becomes NaN
    assert df[YEAR].isin([1976, 2001, 2003, 2005, 2007]).all()      # '1976A' -> 1976


def test_time_split_has_no_overlap():
    df = clean(raw_rows())
    train, valid, test, replay = time_split(df, 2001, 2003, 2005)
    assert train[YEAR].max() <= 2001 < valid[YEAR].min()
    assert valid[YEAR].max() <= 2003 < test[YEAR].min()
    assert test[YEAR].max() <= 2005 < replay[YEAR].min()


def test_model_learns_signal():
    df = clean(raw_rows(3000))
    train, valid, _, _ = time_split(df, 2003, 2007, 2007)
    model = HistGradientBoostingClassifier(random_state=0).fit(train[FEATURES], train[TARGET])
    metrics = evaluate(model, valid, prefix="valid_")
    assert metrics["valid_roc_auc"] > 0.6
    assert 0 <= metrics["valid_brier"] <= 1
    for name in ["accuracy", "precision", "recall", "f1"]:
        assert 0 <= metrics[f"valid_{name}"] <= 1


def test_threshold_changes_only_threshold_metrics():
    df = clean(raw_rows(3000))
    model = HistGradientBoostingClassifier(random_state=0).fit(df[FEATURES], df[TARGET])
    low = evaluate(model, df, threshold=0.1)
    high = evaluate(model, df, threshold=0.9)
    assert low["roc_auc"] == high["roc_auc"]                # threshold-free
    assert low["recall"] > high["recall"]                  # lower bar flags more loans
    assert low["predicted_default_rate"] > high["predicted_default_rate"]


# ---------- model selection ----------
def run(name, pr_auc, brier):
    return {"run_id": name, "name": name, "metrics": {"valid_pr_auc": pr_auc, "valid_brier": brier}}


def test_pick_best_takes_highest_primary():
    assert pick_best([run("a", 0.30, 0.15), run("b", 0.40, 0.16)])["name"] == "b"


def test_pick_best_breaks_ties_with_lowest_brier():
    results = [run("a", 0.400, 0.16), run("b", 0.399, 0.14), run("c", 0.30, 0.10)]
    assert pick_best(results, tolerance=0.002)["name"] == "b"


def test_pick_best_rejects_runs_without_metrics():
    with pytest.raises(ValueError):
        pick_best([{"run_id": "x", "name": "x", "metrics": {}}])


# ---------- SHAP for every candidate type ----------
@pytest.mark.parametrize("model", [
    HistGradientBoostingClassifier(max_iter=20, random_state=0),
    RandomForestClassifier(n_estimators=10, random_state=0),
    make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)),
])
def test_shap_frame_has_one_column_per_feature(model):
    df = clean(raw_rows(500))
    model.fit(df[FEATURES], df[TARGET])
    explainer = make_explainer(model, df.dropna().head(50))
    explainer = pickle.loads(pickle.dumps(explainer))   # it is stored in MLflow as a pickle
    values = shap_frame(explainer, df.head(3))
    assert list(values.columns) == FEATURES
    assert values.shape == (3, len(FEATURES))


@pytest.mark.parametrize("col", ["ChgOffPrinGr", "BalanceGross", "Term"])
def test_leakage_columns_do_not_change_features(col):
    """Changing post-approval columns must not change the features."""
    raw = raw_rows(50)
    altered = raw.copy()
    altered[col] = 999 if col == "Term" else "$99,999.00 "
    pd.testing.assert_frame_equal(clean(raw), clean(altered))
