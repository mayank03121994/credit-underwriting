"""WoE / logistic regression scorecard (the champion baseline).

Pipeline:
  1. Stratified 70/15/15 split (decision 5), fixed seed.
  2. Optimal binning per variable with a monotonic bad-rate trend; missing gets its own bin.
  3. Keep variables with IV >= 0.02; drop the weaker of any pair with |corr(WoE)| > 0.7.
  4. Logistic regression on WoE values; every coefficient should be positive
     (a negative one signals collinearity and the variable is dropped).
  5. Scale to points: 600 points = 50:1 good:bad odds, 20 points doubles the odds (PDO).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .data import ID, PROTECTED, TARGET

SEED = 42
BASE_POINTS, BASE_ODDS, PDO = 600, 50, 20

# Never model inputs: identifiers, target, protected attributes, raw duplicates of derived features.
EXCLUDE = {ID, TARGET, *PROTECTED, "DAYS_BIRTH", "DAYS_EMPLOYED", "AGE_BAND"}


# Product decisions (decision log, week 2):
#  - Only variables that can be explained to a customer in a rejection letter.
#    Building details, document flags, phone/ID/registration dates and application
#    time are excluded. Cost: about 0.4 Gini points.
#  - Marital status excluded as a sensitive characteristic; tested as a fairness segment.
#  - Age is a candidate but is dropped by the sign check: the external scores already
#    carry its effect. Age bands are a must-pass fairness test instead.
NOT_EXPLAINABLE = re.compile(
    r"(_AVG|_MODE|_MEDI)$|^FLAG_DOCUMENT_|^DAYS_LAST_PHONE_CHANGE$|^DAYS_ID_PUBLISH$"
    r"|^DAYS_REGISTRATION$|^FLAG_(MOBIL|EMP_PHONE|WORK_PHONE|CONT_MOBILE|PHONE|EMAIL)$"
    r"|^HOUR_APPR|^WEEKDAY_APPR"
)
SENSITIVE = ("NAME_FAMILY_STATUS",)
# Amendment A1: age is not a direct model input for any model.
DECIDED_OUT = ("AGE_YEARS",)


def product_exclusions(columns) -> tuple:
    return tuple(c for c in columns if NOT_EXPLAINABLE.search(c)) + SENSITIVE + DECIDED_OUT


def champion_scorecard(columns) -> "Scorecard":
    """The scorecard configured with all product decisions applied."""
    return Scorecard(exclude=product_exclusions(columns))


def split(df: pd.DataFrame, seed: int = SEED):
    """70% train / 15% validation / 15% locked holdout, stratified on TARGET."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=seed)
    valid, hold = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=seed)
    return train, valid, hold


def candidate_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDE]


@dataclass
class Scorecard:
    iv_min: float = 0.02
    corr_max: float = 0.7
    max_features: int = 25
    min_coef: float = 0.05          # below this a variable adds points noise, not signal
    exclude: tuple = ()             # variables removed by a product decision
    features_: list[str] = field(default_factory=list)
    iv_: pd.Series | None = None
    dropped_: dict = field(default_factory=dict)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Scorecard":
        cands = candidate_features(X)
        cats = [c for c in cands if not pd.api.types.is_numeric_dtype(X[c])]
        self.bp_ = BinningProcess(
            cands, categorical_variables=cats, max_n_prebins=20, min_prebin_size=0.02,
            binning_fit_params={c: {"monotonic_trend": "auto_asc_desc"}
                                for c in cands if c not in cats},
        )
        self.bp_.fit(X[cands], y.values)
        summ = self.bp_.summary().set_index("name")
        self.iv_ = summ["iv"].astype(float).sort_values(ascending=False)

        keep = [c for c in self.iv_.index if self.iv_[c] >= self.iv_min]
        for c in self.iv_.index:
            if self.iv_[c] < self.iv_min:
                self.dropped_[c] = f"IV {self.iv_[c]:.3f} < {self.iv_min}"
        if (self.iv_ > 0.5).any():  # leakage guard
            for c in self.iv_[self.iv_ > 0.5].index:
                self.dropped_[c] = f"IV {self.iv_[c]:.2f} > 0.5: check for leakage"
            keep = [c for c in keep if self.iv_[c] <= 0.5]

        keep = [c for c in keep if c not in self.exclude]
        for c in self.exclude:
            self.dropped_[c] = "excluded by product decision"
        W = self._woe(X, keep)
        corr = W.corr().abs()
        sign_dropped: dict[str, str] = {}

        # Greedy correlation filter, then fit. If a coefficient has the wrong sign,
        # remove that variable and redo the correlation filter, so variables that were
        # only blocked by it get another chance.
        while True:
            selected, corr_dropped = [], {}
            for c in keep:  # sorted by IV, so the stronger variable wins
                if c in sign_dropped:
                    continue
                clash = [s for s in selected if corr.loc[c, s] > self.corr_max]
                if clash:
                    corr_dropped[c] = f"corr {corr.loc[c, clash[0]]:.2f} with {clash[0]}"
                else:
                    selected.append(c)
            selected = selected[: self.max_features]
            self.lr_ = LogisticRegression(C=1.0, max_iter=2000)
            self.lr_.fit(-self._woe(X, selected), y)  # -WoE so that coef > 0 = riskier
            coefs = pd.Series(self.lr_.coef_[0], index=selected)
            bad = coefs[coefs <= self.min_coef]
            if bad.empty:
                break
            worst = bad.idxmin()
            sign_dropped[worst] = (f"coefficient {bad[worst]:.3f} <= {self.min_coef} "
                                   "(wrong sign or no effect once stronger variables are in)")
        self.dropped_.update(corr_dropped)
        self.dropped_.update(sign_dropped)
        self.features_ = selected
        self.coef_ = coefs
        return self

    def _woe(self, X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out = {}
        for c in cols:
            ob = self.bp_.get_binned_variable(c)
            # metric_missing="empirical": a missing value gets the WoE measured in its own
            # Missing bin. The library default (0) would treat every missing value as an
            # average applicant and silently disagree with the published points table.
            out[c] = ob.transform(X[c].values, metric="woe",
                                  metric_missing="empirical", metric_special="empirical")
        return pd.DataFrame(out, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict_proba(-self._woe(X, self.features_))[:, 1]

    # ---- points -------------------------------------------------------------
    @property
    def factor(self) -> float:
        return PDO / np.log(2)

    @property
    def offset(self) -> float:
        return BASE_POINTS - self.factor * np.log(BASE_ODDS)

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        """Points per variable per applicant. Higher = safer. Sum = score."""
        W = self._woe(X, self.features_)
        n = len(self.features_)
        a = self.lr_.intercept_[0]
        pts = {c: (W[c] * self.coef_[c] - a / n) * self.factor for c in self.features_}
        P = pd.DataFrame(pts, index=X.index)
        return P + self.offset / n

    def score(self, X: pd.DataFrame) -> pd.Series:
        return self.points(X).sum(axis=1).round()

    def points_table(self) -> pd.DataFrame:
        """The scorecard itself: every variable, bin and its points."""
        rows = []
        n = len(self.features_)
        a = self.lr_.intercept_[0]
        for c in self.features_:
            t = self.bp_.get_binned_variable(c).binning_table.build()
            t = t[~t.index.isin(["Totals"])]
            t = t[t["Count"] > 0]
            for _, r in t.iterrows():
                p = (r["WoE"] * self.coef_[c] - a / n) * self.factor + self.offset / n
                rows.append({"variable": c, "bin": str(r["Bin"]), "count": int(r["Count"]),
                             "bad_rate": float(r["Event rate"]), "woe": float(r["WoE"]),
                             "points": round(p)})
        return pd.DataFrame(rows)
