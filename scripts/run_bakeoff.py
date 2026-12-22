"""Runs each family: tune on a train sample, refit on full train, score on validation.
Writes one JSON per family so the run can be resumed."""
import sys, json, time, os, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, pandas as pd
from credit_engine.data import TARGET
from credit_engine.scorecard import split, champion_scorecard
from credit_engine.metrics import gini, ks, psi
from credit_engine import bakeoff as B

OUT = str(ROOT / 'reports' / 'bakeoff'); os.makedirs(OUT, exist_ok=True)
df = pd.read_parquet(ROOT / 'data' / 'processed' / 'modelling_table.parquet')
tr, va, ho = split(df)
feats, cats = B.features(df)
levels = {c: sorted(tr[c].dropna().unique().tolist()) for c in cats}
tune_s = tr.groupby(TARGET, group_keys=False).sample(frac=B.TUNE_ROWS / len(tr), random_state=B.SEED)
only = sys.argv[1:]

def evaluate(name, predict_df, fit_s, cv_ginis, params):
    p = predict_df(va)
    rec = dict(model=name, gini_valid=gini(va[TARGET], p), ks_valid=ks(va[TARGET], p),
               calibration_error=B.calibration_error(va[TARGET], p),
               monotonicity=B.monotonicity_share(predict_df, va),
               cv_gini_mean=float(np.mean(cv_ginis)), cv_gini_std=float(np.std(cv_ginis)),
               latency_ms=B.latency_ms(predict_df, va),
               approval_at_5pct=B.approval_at_bad_rate(va[TARGET], p),
               gini_thin=gini(va[TARGET][va.BUR_THIN_FILE == 1], p[(va.BUR_THIN_FILE == 1).values]),
               explainability=B.EXPLAINABILITY[name], fit_seconds=fit_s, params=params,
               n_trials=B.N_TRIALS)
    json.dump(rec, open(f"{OUT}/{name}.json", 'w'), indent=2, default=str)
    np.save(f"{OUT}/{name}.valid_pd.npy", p)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items() if k != 'params'}, flush=True)

# --- the scorecard baseline (no hyperparameters; CV on the same tuning folds for stability)
if not only or 'scorecard' in only:
    from sklearn.model_selection import StratifiedKFold
    cvg = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=B.SEED).split(tune_s, tune_s[TARGET]):
        m = champion_scorecard(df.columns).fit(tune_s.iloc[a], tune_s[TARGET].iloc[a])
        cvg.append(gini(tune_s[TARGET].iloc[b], m.predict_proba(tune_s.iloc[b])))
    t = time.time(); sc = champion_scorecard(df.columns).fit(tr, tr[TARGET]); fs = time.time() - t
    evaluate("WoE scorecard", lambda X: sc.predict_proba(X), fs, cvg, {"features": sc.features_})

for fam in B.families():
    if only and not any(o.lower() in fam.name.lower() for o in only):
        continue
    if os.path.exists(f"{OUT}/{fam.name}.json"):
        print('skip', fam.name); continue
    t0 = time.time()
    study = B.tune(fam, tune_s, tune_s[TARGET], feats, cats, levels)
    best = study.best_trial
    params = fam.space(__import__("optuna").trial.FixedTrial(best.params))
    t = time.time()
    m = fam.build(params, feats, cats)
    m.fit(B.prepare(tr, feats, cats, fam.frame, levels), tr[TARGET])
    fs = time.time() - t
    predict = lambda X, m=m, fam=fam: m.predict_proba(B.prepare(X, feats, cats, fam.frame, levels))[:, 1]
    evaluate(fam.name, predict, fs, best.user_attrs['fold_ginis'], best.params)
    pickle.dump(m, open(f"{OUT}/{fam.name}.pkl", 'wb'))
    print('  total minutes', round((time.time() - t0) / 60, 1), flush=True)
