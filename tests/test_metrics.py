import numpy as np
import pandas as pd

from credit_engine.data import bureau_features, clean_applications
from credit_engine.metrics import gini, information_value, ks, psi

rng = np.random.default_rng(0)


def test_gini_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert gini(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    yr = rng.integers(0, 2, 20000)
    assert abs(gini(yr, rng.random(20000))) < 0.05


def test_ks_bounds():
    y = rng.integers(0, 2, 5000)
    assert 0 <= ks(y, rng.random(5000)) <= 1


def test_psi_same_vs_shifted():
    base = rng.normal(0, 1, 50000)
    assert psi(base, rng.normal(0, 1, 50000)) < 0.01
    assert psi(base, rng.normal(1, 1, 50000)) > 0.25


def test_iv_useless_vs_strong():
    x = pd.Series(rng.random(20000))
    y_noise = pd.Series(rng.integers(0, 2, 20000))
    y_signal = pd.Series((x + rng.normal(0, 0.1, 20000) > 0.8).astype(int))
    assert information_value(x, y_noise) < 0.02
    assert information_value(x, y_signal) > 0.3


def test_employed_placeholder_is_cleaned():
    df = pd.DataFrame({
        "CODE_GENDER": ["F", "M", "XNA"], "DAYS_EMPLOYED": [-1000, 365243, -10],
        "DAYS_BIRTH": [-12000] * 3, "AMT_CREDIT": [1e5] * 3, "AMT_INCOME_TOTAL": [5e4] * 3,
        "AMT_ANNUITY": [5e3] * 3, "AMT_GOODS_PRICE": [9e4] * 3,
    })
    out = clean_applications(df)
    assert len(out) == 2  # XNA dropped
    assert out["FLAG_EMPLOYED_PLACEHOLDER"].tolist() == [0, 1]
    assert out["YEARS_EMPLOYED"].isna().tolist() == [False, True]


def test_bureau_aggregation_one_row_per_applicant():
    b = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2], "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
        "CREDIT_DAY_OVERDUE": [0, 0, 30], "DAYS_CREDIT": [-100, -2000, -400],
        "CREDIT_TYPE": ["Credit card", "Consumer credit", "Credit card"],
        "CNT_CREDIT_PROLONG": [0, 1, 0], "AMT_CREDIT_MAX_OVERDUE": [0, 0, 500],
        "AMT_CREDIT_SUM_DEBT": [500, 0, 900], "AMT_CREDIT_SUM": [1000, 2000, 1000],
        "AMT_CREDIT_SUM_LIMIT": [1000, 0, 1000],
    })
    out = bureau_features(b).set_index("SK_ID_CURR")
    assert out.loc[1, "BUR_N_ACCOUNTS"] == 2
    assert out.loc[1, "BUR_CARD_UTILISATION"] == 0.5
    assert out.loc[2, "BUR_N_DELINQ_NOW"] == 1
    assert out.loc[1, "BUR_EVER_PROLONGED"] == 1
