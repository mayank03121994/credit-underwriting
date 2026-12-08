"""Risk-model metrics used across the project: Gini, KS, IV, PSI."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def gini(y_true, score) -> float:
    """Gini = 2*AUC - 1. Banks quote Gini; ML people quote AUC. Same thing."""
    return 2 * roc_auc_score(y_true, score) - 1


def ks(y_true, score) -> float:
    """Max distance between cumulative bad and good score distributions."""
    d = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(score)}).sort_values("s")
    cum_bad = (d["y"] == 1).cumsum() / (d["y"] == 1).sum()
    cum_good = (d["y"] == 0).cumsum() / (d["y"] == 0).sum()
    return float((cum_bad - cum_good).abs().max())


def iv_table(x: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Quick WoE/IV by quantile bins (missing gets its own bin).

    WoE = ln(%good / %bad). Positive WoE = safer than average.
    IV  = sum((%good - %bad) * WoE).
    Rule of thumb: <0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, >0.3 strong
    (and >0.5 is suspicious: check for leakage).
    """
    df = pd.DataFrame({"x": x, "y": y})
    if pd.api.types.is_numeric_dtype(df["x"]) and df["x"].nunique() > bins:
        df["bin"] = pd.qcut(df["x"], bins, duplicates="drop").astype(str)
    else:
        df["bin"] = df["x"].astype(str)
    df.loc[df["x"].isna(), "bin"] = "MISSING"
    t = df.groupby("bin", observed=True)["y"].agg(n="size", bad="sum")
    t["good"] = t["n"] - t["bad"]
    eps = 0.5  # smoothing so empty cells don't give infinite WoE
    pg = (t["good"] + eps) / (t["good"].sum() + eps)
    pb = (t["bad"] + eps) / (t["bad"].sum() + eps)
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(pg / pb)
    t["iv"] = (pg - pb) * t["woe"]
    return t


def information_value(x: pd.Series, y: pd.Series, bins: int = 10) -> float:
    return float(iv_table(x, y, bins)["iv"].sum())


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index between a baseline and a new sample.

    <0.10 stable, 0.10-0.25 watch, >0.25 significant shift.
    """
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
