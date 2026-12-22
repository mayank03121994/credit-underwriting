"""Week 3 model bake-off.

Every model family gets:
  - the same features (explainable set, after amendments A1-A3),
  - the same tuning budget (N_TRIALS Optuna trials, 3-fold CV on the same tuning sample),
  - the same validation set for final scoring.
The holdout is never touched here.

Six criteria, weighted per decision 10:
  Gini 30%, explainability 20%, calibration 15%, monotonicity 15%, stability 10%, latency 10%.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import TARGET
from .metrics import gini
from .scorecard import candidate_features, product_exclusions

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
N_TRIALS = 8          # equal tuning budget for every family (decision 12)
TUNE_ROWS = 60_000    # stratified tuning sample drawn from train only
WEIGHTS = {"gini": .30, "explainability": .20, "calibration": .15,
           "monotonicity": .15, "stability": .10, "latency": .10}

# LightGBM uses method "intermediate": "advanced" let small wrong-way moves through
# (up to 0.34 PD points) in our tests; "intermediate" was fully monotone and scored higher.
# Decision 11: +1 = higher value must never lower predicted risk, -1 = never raise it.
MONOTONE = {
    "EXT_SOURCE_1": -1, "EXT_SOURCE_2": -1, "EXT_SOURCE_3": -1,
    "YEARS_EMPLOYED": -1, "BUR_VINTAGE_YEARS": -1,
    "CREDIT_TO_GOODS": 1, "BUR_ACTIVE_DEBT_RATIO": 1,
    "BUR_CARD_UTILISATION": 1, "BUR_MAX_OVERDUE_AMT": 1,
}

# Fixed before any results, so it cannot be tuned to favour a winner.
EXPLAINABILITY = {
    "WoE scorecard": 1.0,            # points per bin, read directly
    "EBM (glass-box)": 0.9,          # one readable curve per feature, exact contributions
    "Logistic regression (raw)": 0.8,
    "Decision tree": 0.7,            # readable if shallow, but unstable reasons
    "LightGBM (monotonic)": 0.6,     # needs SHAP; reasons point the right way
    "XGBoost (monotonic)": 0.6,
    "CatBoost (monotonic)": 0.6,
    "LightGBM (unconstrained)": 0.4, # needs SHAP; reasons can point the wrong way
    "XGBoost (unconstrained)": 0.4,
    "Random forest": 0.3,
    "Neural net (MLP)": 0.1,
}
GLASS_BOX = {"WoE scorecard", "EBM (glass-box)", "Logistic regression (raw)", "Decision tree"}


def features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    ex = set(product_exclusions(df.columns))
    feats = [c for c in candidate_features(df) if c not in ex]
    cats = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    return feats, cats


# ---------------------------------------------------------------- model factories
@dataclass
class Family:
    name: str
    space: callable          # trial -> params
    build: callable          # (params, feats, cats) -> fitted-able estimator with predict_proba
    frame: str = "tree"      # how X is prepared: "tree" (category dtype) or "raw"


def _linear_pre(feats, cats):
    nums = [c for c in feats if c not in cats]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=0.005))]), cats),
    ])


def _ordinal_pre(feats, cats):
    nums = [c for c in feats if c not in cats]
    return ColumnTransformer([
        ("num", "passthrough", nums),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-2), cats),
    ])


def families() -> list[Family]:
    from catboost import CatBoostClassifier
    from interpret.glassbox import ExplainableBoostingClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    def mono_list(feats, cats, on=True):
        return [MONOTONE.get(c, 0) if on else 0 for c in feats]

    def xgb(on):
        return Family(
            f"XGBoost ({'monotonic' if on else 'unconstrained'})",
            lambda t: dict(learning_rate=t.suggest_float("lr", .02, .2, log=True),
                           max_depth=t.suggest_int("depth", 3, 7),
                           min_child_weight=t.suggest_float("mcw", 1, 100, log=True),
                           subsample=t.suggest_float("sub", .6, 1.0),
                           colsample_bytree=t.suggest_float("col", .5, 1.0),
                           reg_lambda=t.suggest_float("l2", 1e-3, 10, log=True),
                           n_estimators=t.suggest_int("n", 200, 700, step=100)),
            lambda p, f, c: XGBClassifier(**p, tree_method="hist", enable_categorical=True,
                                          monotone_constraints={k: v for k, v in MONOTONE.items()} if on else None,
                                          eval_metric="logloss", n_jobs=2, random_state=SEED, verbosity=0),
        )

    def lgbm(on):
        return Family(
            f"LightGBM ({'monotonic' if on else 'unconstrained'})",
            lambda t: dict(learning_rate=t.suggest_float("lr", .02, .2, log=True),
                           num_leaves=t.suggest_int("leaves", 8, 64, log=True),
                           min_child_samples=t.suggest_int("mcs", 20, 1000, log=True),
                           subsample=t.suggest_float("sub", .6, 1.0), subsample_freq=1,
                           colsample_bytree=t.suggest_float("col", .5, 1.0),
                           reg_lambda=t.suggest_float("l2", 1e-3, 10, log=True),
                           n_estimators=t.suggest_int("n", 200, 700, step=100)),
            lambda p, f, c: LGBMClassifier(**p, n_jobs=2, random_state=SEED, verbose=-1,
                                           **({"monotone_constraints": mono_list(f, c),
                                               "monotone_constraints_method": "intermediate"} if on else {})),
        )

    return [
        Family("Logistic regression (raw)",
               lambda t: dict(C=t.suggest_float("C", 1e-3, 10, log=True)),
               lambda p, f, c: Pipeline([("pre", _linear_pre(f, c)),
                                         ("m", LogisticRegression(**p, max_iter=2000))]), "raw"),
        Family("Decision tree",
               lambda t: dict(max_depth=t.suggest_int("depth", 3, 8),
                              min_samples_leaf=t.suggest_int("leaf", 100, 3000, log=True)),
               lambda p, f, c: Pipeline([("pre", _ordinal_pre(f, c)),
                                         ("m", DecisionTreeClassifier(**p, random_state=SEED))]), "raw"),
        Family("Random forest",
               lambda t: dict(max_depth=t.suggest_int("depth", 6, 14),
                              min_samples_leaf=t.suggest_int("leaf", 20, 400, log=True),
                              max_features=t.suggest_float("mf", .15, .5)),
               lambda p, f, c: Pipeline([("pre", _ordinal_pre(f, c)),
                                         ("m", RandomForestClassifier(**p, n_estimators=150, n_jobs=2,
                                                                      random_state=SEED))]), "raw"),
        xgb(True), xgb(False), lgbm(True), lgbm(False),
        Family("CatBoost (monotonic)",
               lambda t: dict(learning_rate=t.suggest_float("lr", .03, .2, log=True),
                              depth=t.suggest_int("depth", 4, 7),
                              l2_leaf_reg=t.suggest_float("l2", 1, 20, log=True),
                              iterations=t.suggest_int("n", 300, 700, step=100)),
               lambda p, f, c: CatBoostClassifier(**p, cat_features=c, thread_count=2, verbose=0,
                                                  random_seed=SEED,
                                                  monotone_constraints=[MONOTONE.get(x, 0) for x in f]),
               "cat"),
        Family("EBM (glass-box)",
               lambda t: dict(learning_rate=t.suggest_float("lr", .005, .05, log=True),
                              interactions=t.suggest_int("inter", 0, 10),
                              max_leaves=t.suggest_int("leaves", 2, 4)),
               lambda p, f, c: ExplainableBoostingClassifier(**p, outer_bags=4, n_jobs=2,
                                                             random_state=SEED,
                                                             monotone_constraints=[MONOTONE.get(x, 0) for x in f]),
               "cat"),
        Family("Neural net (MLP)",
               lambda t: dict(hidden_layer_sizes=t.suggest_categorical("h", [(32,), (64,), (64, 32)]),
                              alpha=t.suggest_float("alpha", 1e-5, 1e-2, log=True),
                              learning_rate_init=t.suggest_float("lr", 1e-4, 3e-3, log=True)),
               lambda p, f, c: Pipeline([("pre", _linear_pre(f, c)),
                                         ("m", MLPClassifier(**p, early_stopping=True, max_iter=200,
                                                             random_state=SEED))]), "raw"),
    ]


def prepare(X: pd.DataFrame, feats, cats, frame: str, cat_levels: dict) -> pd.DataFrame:
    X = X[feats].copy()
    if frame == "tree":
        for c in cats:
            X[c] = pd.Categorical(X[c], categories=cat_levels[c])
    elif frame == "cat":
        for c in cats:
            X[c] = X[c].astype(object).where(X[c].notna(), "MISSING").astype(str)
    else:
        for c in cats:
            X[c] = X[c].astype(object)
    return X


# ---------------------------------------------------------------- criteria
def calibration_error(y, p, bins=10) -> float:
    """Mean absolute gap between predicted and actual bad rate across score deciles."""
    d = pd.DataFrame({"y": np.asarray(y), "p": p})
    d["b"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    g = d.groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
    return float((g.p - g.y).abs().mean())


def monotonicity_share(predict, X: pd.DataFrame, n_rows=300, grid=12, tol=1e-6) -> float:
    """Share of (applicant, constrained feature) pairs where moving the feature
    across its range never moves predicted risk the wrong way."""
    rng = np.random.default_rng(SEED)
    rows = X.iloc[rng.choice(len(X), n_rows, replace=False)]
    ok = total = 0
    for f, sign in MONOTONE.items():
        vals = np.unique(np.nanquantile(X[f].astype(float), np.linspace(.02, .98, grid)))
        batch = pd.concat([rows] * len(vals), ignore_index=True)
        batch[f] = np.repeat(vals, n_rows)
        p = predict(batch).reshape(len(vals), n_rows)
        steps = np.diff(p, axis=0) * sign
        ok += int((steps >= -tol).all(axis=0).sum())
        total += n_rows
    return ok / total


def latency_ms(predict, X: pd.DataFrame, n=100) -> float:
    rows = [X.iloc[[i]] for i in range(n)]
    t = []
    for r in rows:
        s = time.perf_counter()
        predict(r)
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def approval_at_bad_rate(y, p, target=0.05) -> float:
    order = np.argsort(p)
    yy = np.asarray(y)[order]
    br = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    ok = np.where(br <= target)[0]
    return float((ok.max() + 1) / len(yy)) if len(ok) else 0.0


# ---------------------------------------------------------------- runner
def tune(fam: Family, Xt: pd.DataFrame, yt: pd.Series, feats, cats, levels):
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xt, yt))
    Xp = prepare(Xt, feats, cats, fam.frame, levels)

    def objective(trial):
        params = fam.space(trial)
        ginis = []
        for tr, va in folds:
            m = fam.build(params, feats, cats)
            m.fit(Xp.iloc[tr], yt.iloc[tr])
            ginis.append(gini(yt.iloc[va], m.predict_proba(Xp.iloc[va])[:, 1]))
        trial.set_user_attr("fold_ginis", ginis)
        return float(np.mean(ginis))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    return study


def score_table(results: pd.DataFrame) -> pd.DataFrame:
    """Turn raw criteria into 0-1 scores (1 = best) and a weighted total."""
    r = results.copy()

    def up(s):   # higher raw = better
        return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 1

    def down(s):
        return 1 - up(s)

    sc = pd.DataFrame(index=r.index)
    sc["gini"] = up(r["gini_valid"])
    sc["explainability"] = r["explainability"]
    sc["calibration"] = down(r["calibration_error"])
    sc["monotonicity"] = r["monotonicity"]
    sc["stability"] = down(r["cv_gini_std"])
    sc["latency"] = down(np.log10(r["latency_ms"]))
    sc["weighted_total"] = sum(sc[k] * w for k, w in WEIGHTS.items())
    return sc.sort_values("weighted_total", ascending=False)
