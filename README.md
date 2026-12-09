# Explainable Credit Underwriting Engine

Instant retail-loan decisions that explain themselves — to the applicant, the credit officer and the regulator.

- **Champion:** WoE / logistic scorecard scaled to points (PDO)
- **Challengers:** a bake-off across model families (glass-box and gradient-boosted), judged on accuracy, calibration, explainability, monotonicity, stability and latency
- **Explainability:** SHAP → plain-language reason codes
- **Responsible AI:** segment fairness tests, reject inference
- **Production:** MLflow registry, FastAPI `/score`, PSI/CSI drift monitoring, Docker
- **Stretch:** grounded LLM rejection letters + credit-officer copilot

Data: [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) — `application_train.csv` + `bureau.csv`.

## Layout
```
data/raw/            Kaggle CSVs (not committed)
data/processed/      modelling table (parquet)
src/credit_engine/   data.py (cleaning, bureau features), metrics.py (Gini, KS, IV, PSI),
                     scorecard.py (binning, WoE, selection, logistic regression, PDO points)
notebooks/           01_data_understanding.ipynb, 02_scorecard.ipynb
docs/                decision_log.md
tests/               pytest: metrics + data contracts
api/  app/  monitoring/  configs/  docs/  reports/
```

## Quick start
```bash
pip install -e ".[dev]"
# put application_train.csv and bureau.csv in data/raw/
pytest
jupyter notebook notebooks/01_data_understanding.ipynb
```

## Status
| Week | Deliverable | Status |
|---|---|---|
| 1 | Data profile, bureau features, IV preview, tests | ✅ |
| 2 | WoE scorecard (17 variables, validation Gini 0.494) + PRD v1 | ✅ |
| 3–4 | Model bake-off, SHAP reason codes, cut-off | |
| 5–6 | Fairness, reject inference, MLflow, API, monitoring | |
| 7–8 | Demo app, GenAI layer, case study | |

## Known data limitations
- TARGET = early payment difficulty (Kaggle definition), not 90+ DPD in 12 months.
- No application date → no true out-of-time test; drift is simulated.
- Approved loans only → reject inference is simulated.
