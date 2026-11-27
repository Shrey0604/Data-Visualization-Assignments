"""Model builders for Task 3. Every learned transformation sits inside a
scikit-learn Pipeline so that fitting on the training split is the ONLY place
vocabularies, scalings, spline knots or tree splits are learned.

Iteration 1 (primary predictor set, additive):
  - GlobalMedian      : training median of y_log
  - SubredditMedian   : training median of y_log per subreddit (community-only reference)
  - Ridge             : one-hot(subreddit, post_type) + standardised numerics, L2
  - HGB               : HistGradientBoostingRegressor, native categorical handling

Iteration 2 (feature transformation chosen from iteration-1 evidence) is built
by `ridge_pipeline(spec)` / `hgb_pipeline(spec)` with a different `spec`.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

import t3_config as C


# ---------------------------------------------------------------- baselines
class GlobalMedian(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.median_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.median_)


class SubredditMedian(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = s.groupby(X["subreddit"]).median()
        self.fallback_ = float(np.median(y))
        return self

    def predict(self, X):
        return X["subreddit"].map(self.medians_).fillna(self.fallback_).to_numpy()


# --------------------------------------------------- interaction encoders
class CrossCategory(BaseEstimator, TransformerMixin):
    """Concatenate two categorical columns into one 'a|b' key. Stateless; the
    downstream OneHotEncoder (fitted on train) owns the vocabulary, with
    min_frequency pooling rare cells and handle_unknown='ignore' for unseen
    cells - so the model falls back to the additive main effects there."""

    def __init__(self, a="subreddit", b="post_type"):
        self.a, self.b = a, b

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return (X[self.a].astype(str) + "|" + X[self.b].astype(str)).to_frame("cross")

    def get_feature_names_out(self, input_features=None):
        return np.array(["cross"])


class SubredditSlope(BaseEstimator, TransformerMixin):
    """Per-subreddit slope on a numeric column: one column per subreddit seen
    in training, equal to (x - train mean) inside that subreddit and 0 elsewhere."""

    def __init__(self, num="year_frac", cat="subreddit"):
        self.num, self.cat = num, cat

    def fit(self, X, y=None):
        self.levels_ = sorted(X[self.cat].unique())
        self.center_ = float(X[self.num].mean())
        self.scale_ = float(X[self.num].std())
        return self

    def transform(self, X):
        z = ((X[self.num] - self.center_) / self.scale_).to_numpy()
        cat = X[self.cat].to_numpy()
        out = np.zeros((len(X), len(self.levels_)))
        for j, lev in enumerate(self.levels_):
            out[:, j] = np.where(cat == lev, z, 0.0)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.num}_x_{lev}" for lev in self.levels_])


# ---------------------------------------------------------------- specs
SPEC_V1 = {"name": "v1", "title_spline": False, "year_spline": False,
           "sub_x_type": False, "sub_x_year": False, "sub_x_question": False}


def ridge_pipeline(spec=SPEC_V1, alpha=1.0):
    num = list(C.NUM_FEATURES) + list(C.BIN_FEATURES)
    blocks = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
               C.CAT_FEATURES)]
    plain = [c for c in num
             if not (spec["title_spline"] and c == "title_len")
             and not (spec["year_spline"] and c == "year_frac")]
    blocks.append(("num", StandardScaler(), plain))
    if spec["title_spline"]:
        # knots at training quantiles; log1p tames the long title tail
        blocks.append(("title_spl", Pipeline([
            ("log", _Log1p()),
            ("spl", SplineTransformer(n_knots=6, degree=3, knots="quantile",
                                      extrapolation="linear"))]), ["title_len"]))
    if spec["year_spline"]:
        blocks.append(("year_spl", SplineTransformer(n_knots=6, degree=3,
                                                     knots="quantile",
                                                     extrapolation="linear"),
                       ["year_frac"]))
    if spec["sub_x_type"]:
        blocks.append(("sub_x_type", Pipeline([
            ("cross", CrossCategory("subreddit", "post_type")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                  sparse_output=False))]),
            ["subreddit", "post_type"]))
    if spec["sub_x_question"]:
        blocks.append(("sub_x_q", Pipeline([
            ("cross", CrossCategory("subreddit", "is_question")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                  sparse_output=False))]),
            ["subreddit", "is_question"]))
    if spec["sub_x_year"]:
        blocks.append(("sub_x_year", SubredditSlope("year_frac", "subreddit"),
                       ["year_frac", "subreddit"]))
    pre = ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("pre", pre), ("model", Ridge(alpha=alpha))])


class _Log1p(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.asarray(X, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else ["x"])


def hgb_pipeline(params=None, seed=C.SEED):
    params = params or {}
    num = list(C.NUM_FEATURES) + list(C.BIN_FEATURES)
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1), C.CAT_FEATURES),
         ("num", "passthrough", num)],
        remainder="drop", verbose_feature_names_out=False)
    model = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=C.HGB_MAX_ITER, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=30,
        categorical_features=[0, 1], random_state=seed, **params)
    return Pipeline([("pre", pre), ("model", model)])
