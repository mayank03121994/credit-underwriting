import numpy as np
import pandas as pd
import pytest

from credit_engine.scorecard import BASE_ODDS, BASE_POINTS, PDO, Scorecard, split


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(1)
    n = 20000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    x3 = np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n))  # 30% missing
    logit = -2.4 + 0.9 * x1 - 0.6 * x2 + np.nan_to_num(0.5 * x3, nan=0.4)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"SK_ID_CURR": range(n), "TARGET": y, "x1": x1, "x2": x2, "x3": x3})
    tr, va, ho = split(df)
    return Scorecard(min_coef=0.0).fit(tr, tr["TARGET"]), va


def test_split_is_stratified_70_15_15():
    df = pd.DataFrame({"TARGET": [0] * 900 + [1] * 100, "SK_ID_CURR": range(1000), "x": range(1000)})
    tr, va, ho = split(df)
    assert (len(tr), len(va), len(ho)) == (700, 150, 150)
    assert tr.TARGET.mean() == va.TARGET.mean() == ho.TARGET.mean() == 0.1


def test_all_coefficients_positive(fitted):
    sc, _ = fitted
    assert (sc.coef_ > 0).all()


def test_points_match_pdo_scaling(fitted):
    """Score must equal offset + factor * ln(good:bad odds) from the model's own PD."""
    sc, va = fitted
    p = sc.predict_proba(va)
    expected = BASE_POINTS - PDO / np.log(2) * np.log(BASE_ODDS) + PDO / np.log(2) * np.log((1 - p) / p)
    assert np.allclose(sc.points(va).sum(axis=1), expected, atol=1e-6)


def test_doubling_odds_adds_pdo_points(fitted):
    sc, _ = fitted
    assert np.isclose(sc.factor * np.log(2), PDO)


def test_missing_uses_missing_bin_woe(fitted):
    """A missing value must get its Missing bin's WoE, not 0."""
    sc, va = fitted
    t = sc.bp_.get_binned_variable("x3").binning_table.build()
    miss_woe = float(t.loc[t["Bin"] == "Missing", "WoE"].iloc[0])
    w = sc._woe(va[va["x3"].isna()].head(5), ["x3"])["x3"]
    assert np.allclose(w, miss_woe) and miss_woe != 0


def test_points_table_agrees_with_scoring(fitted):
    sc, va = fitted
    tbl = sc.points_table()
    row = va.iloc[[0]]
    per_var = sc.points(row).iloc[0]
    for v in sc.features_:
        assert round(per_var[v]) in set(tbl.loc[tbl.variable == v, "points"])


def test_product_exclusions_cover_decisions():
    from credit_engine.scorecard import product_exclusions
    cols = ["FLOORSMAX_AVG", "FLAG_DOCUMENT_3", "DAYS_LAST_PHONE_CHANGE", "NAME_FAMILY_STATUS",
            "EXT_SOURCE_2", "AGE_YEARS", "BUR_CARD_UTILISATION"]
    ex = set(product_exclusions(cols))
    assert {"FLOORSMAX_AVG", "FLAG_DOCUMENT_3", "DAYS_LAST_PHONE_CHANGE", "NAME_FAMILY_STATUS"} <= ex
    assert not ex & {"EXT_SOURCE_2", "AGE_YEARS", "BUR_CARD_UTILISATION"}
