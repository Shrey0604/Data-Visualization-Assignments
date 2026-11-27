"""Shared helpers for Task 3: loading, row-wise feature derivation, content
grouping, metrics, bootstrap and figure styling.

Nothing in this module learns from data. Every fitted transformation (scaling,
one-hot vocabularies, spline knots, interaction vocabularies) lives inside
scikit-learn pipelines that are fitted on the training split only.
"""
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import t3_config as C

if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ loading
def load_corpus() -> pd.DataFrame:
    """Read the canonical A1 table and add row-wise (non-learned) features."""
    if not C.CANONICAL_INPUT.exists():
        raise FileNotFoundError(
            f"Missing canonical input: {C.CANONICAL_INPUT}\n"
            "Run Assignment_1/src/02_prepare.py first.")
    df = pd.read_csv(C.CANONICAL_INPUT)
    df["created_dt"] = pd.to_datetime(df["created_dt"])
    df[C.TARGET] = np.log1p(df[C.TARGET_RAW])

    # calendar / era features (cyclic encodings so Dec sits next to Jan)
    start = pd.to_datetime(df["year"].astype(str) + "-01-01")
    days_in_year = np.where(df["created_dt"].dt.is_leap_year, 366, 365)
    df["year_frac"] = df["year"] + (df["created_dt"] - start).dt.days / days_in_year
    weekday = df["created_dt"].dt.weekday
    for name, val, period in (("month", df["month"] - 1, 12),
                              ("hour", df["hour_utc"], 24),
                              ("weekday", weekday, 7)):
        df[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
    df["weekday"] = weekday
    df["is_question"] = df["is_question"].astype(int)
    df["is_nsfw"] = df["is_nsfw"].astype(int)
    return df


def load_with_split() -> pd.DataFrame:
    df = load_corpus()
    man = pd.read_csv(C.SPLIT_MANIFEST, dtype={"id": str})
    df = df.merge(man[["id", "split", "content_group"]], on="id", how="left",
                  validate="one_to_one")
    assert df["split"].notna().all(), "post ids missing from split manifest"
    return df


# ------------------------------------------------------ repeated content
def _norm_title(t: str) -> str:
    t = re.sub(r"\s+", " ", str(t).strip().lower())
    return t


def content_groups(df: pd.DataFrame) -> pd.Series:
    """Union-find over (normalised title) and (non-self URL).

    Posts that share an exact title or link the same external URL are put in
    the same group so they can never straddle train/test. This is deliberately
    conservative: generic titles such as "[image]" are also grouped, which
    costs nothing and removes any chance of near-duplicate leakage.
    """
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys = {
        "title": df["title"].map(_norm_title),
        "url": df["url"].where(~df["domain"].str.startswith("self."), None),
    }
    for col in keys.values():
        first = {}
        for i, k in enumerate(col):
            if k is None or (isinstance(k, float) and np.isnan(k)):
                continue
            if k in first:
                union(first[k], i)
            else:
                first[k] = i
    roots = np.array([find(i) for i in range(len(df))])
    # relabel to compact integer ids
    _, compact = np.unique(roots, return_inverse=True)
    return pd.Series(compact, index=df.index, name="content_group")


# ------------------------------------------------------------- metrics
def log_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    err = p - y
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"RMSE_log": float(np.sqrt(np.mean(err ** 2))),
            "MAE_log": float(np.mean(np.abs(err))),
            "R2_log": float(1 - ss_res / ss_tot),
            "bias_log": float(np.mean(err))}


def count_metrics(y_log, p_log) -> dict:
    """Back-transform with expm1. Because the model minimises squared error on
    the log scale, expm1(prediction) estimates a conditional *geometric* centre
    (closer to the median than the mean), so MAE / MedAE are the honest count
    metrics; RMSE in counts is reported but is dominated by a few huge threads."""
    y = np.expm1(np.asarray(y_log))
    p = np.expm1(np.asarray(p_log))
    ae = np.abs(p - y)
    return {"MAE_count": float(ae.mean()),
            "MedAE_count": float(np.median(ae)),
            "RMSE_count": float(np.sqrt(np.mean((p - y) ** 2))),
            "MdAPE_pct": float(np.median(ae / np.maximum(y, 1)) * 100)}


def all_metrics(y_log, p_log) -> dict:
    return {**log_metrics(y_log, p_log), **count_metrics(y_log, p_log)}


def bootstrap_ci(y, preds: dict, n_boot=C.N_BOOT, seed=C.SEED, ref=None):
    """Percentile bootstrap over posts (resampling content groups is not needed
    on the test split because duplicate content was kept within a single split
    AND groups are tiny; the row-level bootstrap is reported as such).

    Returns per-model RMSE_log / MAE_log / R2_log CIs, plus paired differences
    against `ref` when given (same resample for every model -> paired)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    names = list(preds)
    P = np.vstack([np.asarray(preds[k]) for k in names])
    stats = {k: {"RMSE_log": [], "MAE_log": [], "R2_log": []} for k in names}
    diffs = {k: [] for k in names if ref is not None and k != ref}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        ss_tot = np.sum((yb - yb.mean()) ** 2)
        rmse = {}
        for j, k in enumerate(names):
            e = P[j, idx] - yb
            rmse[k] = np.sqrt(np.mean(e ** 2))
            stats[k]["RMSE_log"].append(rmse[k])
            stats[k]["MAE_log"].append(np.mean(np.abs(e)))
            stats[k]["R2_log"].append(1 - np.sum(e ** 2) / ss_tot)
        for k in diffs:
            diffs[k].append(rmse[k] - rmse[ref])
    rows = []
    for k in names:
        row = {"model": k}
        for m, v in stats[k].items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            row[f"{m}_lo"], row[f"{m}_hi"] = float(lo), float(hi)
        if k in diffs:
            d = np.asarray(diffs[k])
            row[f"dRMSE_vs_{ref}"] = float(np.mean(d))
            row[f"dRMSE_vs_{ref}_lo"], row[f"dRMSE_vs_{ref}_hi"] = map(
                float, np.percentile(d, [2.5, 97.5]))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- styling
def style():
    """Figures are drawn at the printed width (C.FIG_W inches), so the font sizes
    below are close to what appears on the page (about 87% at 6.5-inch text width)."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 7,
        "axes.labelsize": 8.5, "axes.labelcolor": C.INK, "axes.labelpad": 4,
        "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C.GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": C.MUTED, "ytick.color": C.MUTED,
        "xtick.labelcolor": "#444444", "ytick.labelcolor": "#444444",
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "legend.frameon": False, "legend.fontsize": 7.8, "legend.handlelength": 1.6,
        "lines.linewidth": 1.6, "lines.markersize": 4,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def footnote(fig, text, y=-0.01):
    """Muted provenance line under a figure (left-aligned, wraps by explicit \n)."""
    fig.text(0.01, y, text, ha="left", va="top", fontsize=7.2, color=C.MUTED,
             linespacing=1.35)


def save(fig, name, selected=False, appendix=False):
    """Every view is saved to candidates/; main-report views are also written
    to images/, appendix views to images/appendix/."""
    C.CANDIDATES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.CANDIDATES / f"{name}.png")
    for flag, folder in ((selected, C.IMAGES), (appendix, C.IMAGES / "appendix")):
        if flag:
            folder.mkdir(parents=True, exist_ok=True)
            fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def note(ax, text, loc=(0.01, 0.99), **kw):
    kw.setdefault("fontsize", 7.5)
    ax.text(*loc, text, transform=ax.transAxes, va="top", ha="left",
            color=C.MUTED, linespacing=1.3, **kw)
