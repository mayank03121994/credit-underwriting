"""Load and clean Home Credit application + bureau data.

Design notes (read these, they are interview material):
- TARGET is fixed by Kaggle: 1 = the client had payment difficulties (late on at
  least one of the first installments). It is NOT a 90+ DPD in 12 months label.
  Building our own label would need installments_payments.csv.
- The data has no application date, so a true out-of-time split is impossible.
  We use a stratified holdout and simulate drift for monitoring (week 6).
- DAYS_EMPLOYED == 365243 is a placeholder (mostly pensioners), not 1000 years
  of employment. We flag it and set it to missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
EMPLOYED_PLACEHOLDER = 365243

# Columns we never feed to the model. Kept for fairness testing only.
PROTECTED = ["CODE_GENDER"]
ID, TARGET = "SK_ID_CURR", "TARGET"


def load_applications(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or RAW / "application_train.csv")
    return clean_applications(df)


def clean_applications(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["CODE_GENDER"] != "XNA"]  # 4 rows with unknown gender
    df["FLAG_EMPLOYED_PLACEHOLDER"] = (df["DAYS_EMPLOYED"] == EMPLOYED_PLACEHOLDER).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == EMPLOYED_PLACEHOLDER, "DAYS_EMPLOYED"] = np.nan

    # Human-readable, business-friendly features
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]  # FOIR-like
    df["CREDIT_TO_GOODS"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]       # LTV-like
    df["CREDIT_TERM_MONTHS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
    return df


def bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    """Aggregate bureau records to one row per applicant (CIBIL-style variables)."""
    b = bureau.copy()
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["IS_BAD_DEBT"] = (b["CREDIT_ACTIVE"] == "Bad debt").astype(int)
    b["IS_DELINQ"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    b["IS_RECENT_ENQ"] = (b["DAYS_CREDIT"] > -365).astype(int)  # proxy for enquiries
    b["IS_CARD"] = (b["CREDIT_TYPE"] == "Credit card").astype(int)

    active = b[b["CREDIT_ACTIVE"] == "Active"]
    cards = active[active["CREDIT_TYPE"] == "Credit card"]

    g = b.groupby(ID)
    out = pd.DataFrame({
        "BUR_N_ACCOUNTS": g.size(),
        "BUR_N_ACTIVE": g["IS_ACTIVE"].sum(),
        "BUR_N_LAST_12M": g["IS_RECENT_ENQ"].sum(),
        "BUR_VINTAGE_YEARS": -g["DAYS_CREDIT"].min() / 365.25,
        "BUR_MONTHS_SINCE_LAST": -g["DAYS_CREDIT"].max() / 30.44,
        "BUR_MAX_DPD_NOW": g["CREDIT_DAY_OVERDUE"].max(),
        "BUR_N_DELINQ_NOW": g["IS_DELINQ"].sum(),
        "BUR_EVER_PROLONGED": (g["CNT_CREDIT_PROLONG"].sum() > 0).astype(int),
        "BUR_MAX_OVERDUE_AMT": g["AMT_CREDIT_MAX_OVERDUE"].max(),
        "BUR_N_BAD_DEBT": g["IS_BAD_DEBT"].sum(),
    })
    debt = active.groupby(ID)["AMT_CREDIT_SUM_DEBT"].sum()
    limit = active.groupby(ID)["AMT_CREDIT_SUM"].sum()
    out["BUR_ACTIVE_DEBT"] = debt
    out["BUR_ACTIVE_DEBT_RATIO"] = (debt / limit.replace(0, np.nan))
    card_util = (cards.groupby(ID)["AMT_CREDIT_SUM_DEBT"].sum()
                 / cards.groupby(ID)["AMT_CREDIT_SUM_LIMIT"].sum().replace(0, np.nan))
    out["BUR_CARD_UTILISATION"] = card_util.clip(lower=0, upper=3)
    return out.reset_index()


def load_modelling_table(raw: Path | None = None) -> pd.DataFrame:
    raw = raw or RAW
    app = load_applications(raw / "application_train.csv")
    bur = bureau_features(pd.read_csv(raw / "bureau.csv"))
    df = app.merge(bur, on=ID, how="left")
    df["BUR_THIN_FILE"] = df["BUR_N_ACCOUNTS"].isna().astype(int)
    df["BUR_N_ACCOUNTS"] = df["BUR_N_ACCOUNTS"].fillna(0)
    return df
