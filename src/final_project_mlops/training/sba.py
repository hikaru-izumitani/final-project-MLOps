"""SBA 7(a) loan data: cleaning and feature definitions.

Source: "Should This Loan be Approved or Denied?" (Li, Mickel & Taylor, 2018,
Journal of Statistics Education), distributed on Kaggle as SBAnational.csv.

Only information known at approval time is used as a feature. Columns that
describe what happened after approval (charge-off date and amount, balance,
disbursement) are dropped to avoid target leakage.
"""
from __future__ import annotations

import pandas as pd

TARGET = "defaulted"          # 1 = charged off, 0 = paid in full
THRESHOLD = 0.5               # P(default) >= THRESHOLD -> predicted "charged off"
YEAR = "approval_fy"          # used for the time-based split, never as a feature

# Final feature set, in the order the model expects.
FEATURES: list[str] = [
    "no_emp",
    "new_business",
    "create_job",
    "retained_job",
    "is_franchise",
    "urban_rural",
    "rev_line_cr",
    "low_doc",
    "gross_approved",
    "sba_share",
    "same_state_bank",
    "naics_sector",
]

# Post-approval information. Never use these as features for a PD model.
#
# Term looks like an approval-time field ("loan term in months"), but in this
# data it leaks the outcome: 84% of paid-in-full loans have a round contractual
# term (12, 36, 60, 84, 120, 240, 300 ...) against 8% of charged-off loans, whose
# terms are scattered values such as 42, 53 or 61. Loans with a non-round term
# default 55% of the time, loans with a round one 2%. Term alone reaches
# ROC-AUC 0.86, so it was dropped, together with the real-estate flag
# (Term >= 240) that the paper derives from it.
LEAKAGE_COLUMNS = [
    "Term",
    "ChgOffDate",
    "ChgOffPrinGr",
    "BalanceGross",
    "DisbursementDate",
    "DisbursementGross",
]

# Identifiers and free text: no predictive meaning, or a path to overfitting.
ID_COLUMNS = ["LoanNr_ChkDgt", "Name", "City", "Zip", "Bank"]


def parse_money(series: pd.Series) -> pd.Series:
    """'$60,000.00 ' -> 60000.0"""
    cleaned = series.astype(str).str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def yes_no(series: pd.Series) -> pd.Series:
    """'Y' -> 1.0, 'N' -> 0.0, anything else -> NaN (the raw data has stray codes)."""
    return series.astype(str).str.strip().str.upper().map({"Y": 1.0, "N": 0.0})


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw SBAnational.csv frame into FEATURES + TARGET + YEAR.

    Rows without a final outcome (MIS_Status missing) are dropped.
    """
    df = raw.copy()

    status = df["MIS_Status"].astype(str).str.strip().str.upper()
    df = df[status.isin(["P I F", "CHGOFF"])].copy()
    status = status.loc[df.index]

    out = pd.DataFrame(index=df.index)
    out[TARGET] = (status == "CHGOFF").astype(int)
    # ApprovalFY has a few values like '1976A'; keep the digits.
    out[YEAR] = pd.to_numeric(
        df["ApprovalFY"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )

    out["no_emp"] = pd.to_numeric(df["NoEmp"], errors="coerce")
    new_exist = pd.to_numeric(df["NewExist"], errors="coerce")       # 1 existing, 2 new, 0 unknown
    out["new_business"] = new_exist.map({1.0: 0.0, 2.0: 1.0})
    out["create_job"] = pd.to_numeric(df["CreateJob"], errors="coerce")
    out["retained_job"] = pd.to_numeric(df["RetainedJob"], errors="coerce")
    franchise = pd.to_numeric(df["FranchiseCode"], errors="coerce")  # 0 or 1 = no franchise
    out["is_franchise"] = (franchise > 1).astype(float)
    urban = pd.to_numeric(df["UrbanRural"], errors="coerce")         # 1 urban, 2 rural, 0 undefined
    out["urban_rural"] = urban.where(urban.isin([1, 2]))
    out["rev_line_cr"] = yes_no(df["RevLineCr"])
    out["low_doc"] = yes_no(df["LowDoc"])

    gross = parse_money(df["GrAppv"])
    sba = parse_money(df["SBA_Appv"])
    out["gross_approved"] = gross
    out["sba_share"] = (sba / gross).where(gross > 0)
    out["same_state_bank"] = (
        df["State"].astype(str).str.strip() == df["BankState"].astype(str).str.strip()
    ).astype(float)
    naics = df["NAICS"].astype(str).str.strip().str[:2]
    out["naics_sector"] = pd.to_numeric(naics, errors="coerce").replace(0, float("nan"))

    out = out.dropna(subset=[YEAR])
    out[YEAR] = out[YEAR].astype(int)
    # All features as float64: the MLflow signature then accepts missing values and
    # JSON numbers like 3.0 at inference time (an integer column would reject them).
    out[FEATURES] = out[FEATURES].astype("float64")
    return out[[*FEATURES, TARGET, YEAR]]


def time_split(
    df: pd.DataFrame, train_until: int, valid_until: int, test_until: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by approval year:

        train  <= train_until   fit the candidates
        valid  <= valid_until   choose between candidates
        test   <= test_until    score the chosen model once
        replay >  test_until    sent to the API later to show drift in Arize
    """
    year = df[YEAR]
    train = df[year <= train_until]
    valid = df[(year > train_until) & (year <= valid_until)]
    test = df[(year > valid_until) & (year <= test_until)]
    replay = df[year > test_until]
    return train, valid, test, replay


# ---------------------------------------------------------------------------
# Shared by select_sba_model.py and generate_sba_model.py
# ---------------------------------------------------------------------------
def evaluate(model, df: pd.DataFrame, prefix: str = "", threshold: float = THRESHOLD) -> dict[str, float]:
    """Metrics for a PD model.

    Threshold-free (used for model selection):
        roc_auc, pr_auc, brier, log_loss
    At `threshold` (reference only, like hw4.py):
        accuracy, precision, recall, f1
    With ~20% defaults, 'always repays' already scores ~80% accuracy, and F1
    depends on a threshold that is a business decision, so neither is used
    to choose the model.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    proba = model.predict_proba(df[FEATURES])[:, 1]
    y = df[TARGET]
    predicted = (proba >= threshold).astype(int)
    return {
        f"{prefix}roc_auc": float(roc_auc_score(y, proba)),
        f"{prefix}pr_auc": float(average_precision_score(y, proba)),
        f"{prefix}brier": float(brier_score_loss(y, proba)),
        f"{prefix}log_loss": float(log_loss(y, proba)),
        f"{prefix}accuracy": float(accuracy_score(y, predicted)),
        f"{prefix}precision": float(precision_score(y, predicted, zero_division=0)),
        f"{prefix}recall": float(recall_score(y, predicted, zero_division=0)),
        f"{prefix}f1": float(f1_score(y, predicted, zero_division=0)),
        f"{prefix}default_rate": float(y.mean()),
        f"{prefix}mean_predicted_pd": float(proba.mean()),
        f"{prefix}predicted_default_rate": float(predicted.mean()),
    }


class DefaultProbability:
    """Callable P(default) for SHAP's model-agnostic explainer (picklable, unlike a lambda)."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x):
        return self.model.predict_proba(x)[:, 1]


def make_explainer(model, background: pd.DataFrame):
    """TreeExplainer for tree models (fast, exact); model-agnostic SHAP otherwise.

    Units differ: TreeExplainer explains log-odds, the generic one explains
    the probability. Both rank features the same way, which is what the LLM uses.
    """
    import shap
    from shap.utils._exceptions import InvalidModelError

    try:
        return shap.TreeExplainer(model)
    except InvalidModelError:
        return shap.Explainer(DefaultProbability(model), background[FEATURES])


def shap_frame(explainer, x: pd.DataFrame) -> pd.DataFrame:
    """SHAP values for the 'default' class as a DataFrame with one column per feature."""
    import numpy as np

    values = np.asarray(explainer(x[FEATURES]).values)
    if values.ndim == 3:          # (rows, features, classes), e.g. RandomForest
        values = values[:, :, 1]
    return pd.DataFrame(values, columns=FEATURES, index=x.index)
