import numpy as np
import pandas as pd
import pytest

from credit_engine import bakeoff as B


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({f: rng.normal(size=n) for f in B.MONOTONE})
    X["NOISE"] = rng.normal(size=n)
    # True risk follows the business rules, plus a wiggle the model could overfit to
    logit = -2.4 + sum(-0.6 * s * X[f] for f, s in B.MONOTONE.items()) * -1
    logit += 0.8 * np.sin(4 * X["CREDIT_TO_GOODS"])
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


@pytest.mark.parametrize("name", ["XGBoost (monotonic)", "LightGBM (monotonic)"])
def test_constrained_models_obey_every_business_rule(data, name):
    """Raising a constrained feature must never move predicted risk the wrong way."""
    X, y = data
    fam = next(f for f in B.families() if f.name == name)
    params = dict(learning_rate=0.1, n_estimators=150, max_depth=4, num_leaves=15,
                  min_child_weight=1, min_child_samples=20, subsample=1.0, colsample_bytree=1.0,
                  reg_lambda=1.0)
    params = {k: v for k, v in params.items()
              if k in fam.build({}, list(X.columns), []).get_params()}
    m = fam.build(params, list(X.columns), []).fit(X, y)
    share = B.monotonicity_share(lambda Z: m.predict_proba(Z[X.columns])[:, 1], X, n_rows=200)
    assert share == 1.0


def test_weights_sum_to_one():
    assert abs(sum(B.WEIGHTS.values()) - 1) < 1e-9


def test_score_table_ranks_dominant_model_first():
    r = pd.DataFrame({
        "gini_valid": [0.55, 0.45], "explainability": [1.0, 0.5], "calibration_error": [0.001, 0.01],
        "monotonicity": [1.0, 0.5], "cv_gini_std": [0.001, 0.01], "latency_ms": [1.0, 10.0],
    }, index=["good", "worse"])
    s = B.score_table(r)
    assert s.index[0] == "good" and np.isclose(s.loc["good", "weighted_total"], 1.0)


def test_approval_at_bad_rate():
    y = np.array([0] * 95 + [1] * 5)
    p = np.arange(100) / 100          # perfect ranking: all bads score highest
    assert B.approval_at_bad_rate(y, p, 0.0) == 0.95
