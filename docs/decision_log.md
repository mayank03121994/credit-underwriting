# Product decision log

Every decision that shapes the model, with the reasoning behind it.

| # | Decision | Choice | Why | Cost / impact |
|---|---|---|---|---|
| 1 | Bad definition | Accept Kaggle TARGET (early payment difficulty) for v1 | Rebuilding 90+ DPD in 12 months costs about a week for little decision value | Every bad rate means "early payment difficulty", not 90+ DPD |
| 2 | Age as a model input | **Revised in week 2:** not in the scorecard | Once external scores are in, age's coefficient turns negative: those scores already carry its effect (EXT_SOURCE_1 correlates 0.60 with age) | Forcing age in would mean dropping all external scores (-9.5 Gini points). Age bands become a must-pass fairness test; the proxy is documented |
| 3 | External scores EXT_SOURCE_1/2/3 | Include as external bureau scores | Strongest signals (IV 0.15-0.33); mirrors real bureau-score use | Vendor dependency: removing them costs about 9.5 Gini points; each monitored for drift |
| 4 | Thin-file applicants (14.3%) | One model plus a flag; report thin-file performance separately | Keeps one pipeline; evidence decides whether a new-to-credit product is needed | Scorecard Gini 0.403 thin-file vs 0.509 with a bureau file |
| 5 | Validation design | Stratified 70/15/15, fixed seed, holdout locked | No application date, so no honest time split | No true out-of-time test; covered by simulated drift in week 6 |
| 6 | Fairness segments | Gender, age band, region rating, marital status; ratio >= 0.80 and equal-opportunity gap <= 5 points | Test outcomes, not just inputs | Age-band test is a release gate |
| 7 | Region rating as input | Include; measure disparity in week 5 | Predictive (bad rate 4.8% / 7.9% / 11.1% by rating) but a geography proxy | Final call at Gate 2/3 with numbers |
| 8 | Which variables may be used | Only variables explainable in a rejection letter | Every reason must be writable for the customer | -0.4 Gini points; about 220 fewer approvals per 100,000 at a 5% bad rate |
| 9 | Marital status | Excluded; tested as a fairness segment | Sensitive characteristic, hard to defend in a rejection | -0.02 Gini points; about 140 fewer approvals per 100,000 at a 5% bad rate |
| 10 | Bake-off weights | Gini 30%, explainability 20%, calibration 15%, monotonicity 15%, stability 10%, latency 10% | Business growth first, an explained decision for every rejection second | Winner unchanged under growth-heavy and regulator-heavy weights |
| 11 | Monotonic constraints | Enforced on 9 variables with a clear business direction; loan term and car age left free | Reasons must point the way a credit officer expects | No accuracy cost: constrained XGBoost beat unconstrained (0.530 vs 0.525) |
| 12 | Shortlist | 2 models after testing every family with an equal tuning budget | Fair comparison before choosing | Shortlist proposed for Gate 2: EBM and LightGBM (monotonic) |

## Week-2 champion scorecard (validation set)

| Metric | Value |
|---|---|
| Variables | 17 |
| Gini | 0.494 (train 0.498) |
| KS | 0.367 |
| PSI train vs validation | 0.0003 |
| Gini, thin-file / with bureau file | 0.403 / 0.509 |
| Approval rate at 5% bad rate among approved | 79.4% |

## Week-3 bake-off (validation set, 11 models)

| Model | Gini | Approval at 5% bad rate | Weighted score |
|---|---|---|---|
| EBM (glass-box) | 0.540 | 82.4% | 0.926 |
| WoE scorecard | 0.494 | 79.4% | 0.833 |
| LightGBM (monotonic) | 0.532 | 82.4% | 0.801 |
| XGBoost (monotonic) | 0.530 | 82.0% | 0.796 |

Full table: `reports/bakeoff_results.csv`. Validation was used to compare 11 models, so these numbers are slightly optimistic; the locked holdout decides at Gate 2.
