"""Step 3 - visual analysis of the first iteration (development data only).

Residual convention everywhere: residual = observed - predicted on the log
scale (positive = the post drew MORE comments than the model estimated).

Numbered report figures (task3_prediction/images/), drawn at the printed width C.FIG_W:
  Fig_T3_1_iteration1.png      V04 validation comparison, V05 observed-vs-predicted
  Fig_T3_2_diagnostics.png     V06 residual vs year, V08 permutation-importance gap,
                               V09 residual vs target range
  (appendix) T3_V07_resid_title_len.png   residual vs title length
  Fig_T3_3_community.png       V10 subreddit x type residuals (Ridge vs HGB),
                               V11 subreddit x era residuals (Ridge)
Appendix / candidates (candidates/ only unless noted):
  T3_V03_eda_train.png         marginal relationships on TRAIN rows (appendix)
  T3_V12_val_rmse_by_subreddit.png   per-community error (appendix)
Summary tables backing every panel -> outputs/tables/fig_*.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import t3_config as C
import t3_lib as L

ERA_EDGES = [2010, 2016, 2018, 2020, 2021, 2024]
ERA_NAMES = ["≤2016", "2017-18", "2019-20", "2021", "2022-24"]
MIN_CELL = 30
TYPES = ["image", "link", "text", "video"]
LBL = C.MODEL_LABEL


def mean_ci(s):
    n = len(s)
    m = s.mean()
    se = s.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return pd.Series({"mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": n})


def binned(df, by, cols):
    out = []
    for c in cols:
        t = df.groupby(by, observed=True)[c].apply(mean_ci).unstack()
        t["model"] = c.replace("res_", "")
        out.append(t.reset_index())
    return pd.concat(out, ignore_index=True)


def fig1(val, met):
    fig = plt.figure(figsize=(C.FIG_W, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.6, 1], width_ratios=[1, 1, 0.05],
                          hspace=0.36, wspace=0.3)

    # (a) validation comparison with bootstrap CI
    ax = fig.add_subplot(gs[0, :])
    order = ["Global median", "Subreddit median", "Ridge", "HGB"]
    m = met.set_index("model").loc[order]
    y = np.arange(len(order))[::-1]
    ax.hlines(y, m["RMSE_log_lo"], m["RMSE_log_hi"], color=C.MUTED, lw=2.2)
    ax.scatter(m["RMSE_log"], y, s=55, zorder=3,
               color=[C.MODEL_COLORS[k] for k in order], edgecolor="white", lw=1.2)
    for yi, k in zip(y, order):
        ax.text(m.loc[k, "RMSE_log_hi"] + 0.012, yi,
                f"{m.loc[k, 'RMSE_log']:.3f}   R² = {m.loc[k, 'R2_log']:.3f}".replace("-", "−"),
                va="center", fontsize=7.8, color=C.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([LBL.get(k, k) for k in order], fontsize=8.3)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0.55, 1.36)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("validation RMSE, log1p(comments)   (dot = estimate, bar = 95% bootstrap CI)")
    ax.set_title("(a) Iteration 1 on the validation split (n = 7,389): lower is better")

    # (b)(c) observed vs predicted
    lim = (2, 11)
    for i, k in enumerate(["Ridge", "HGB"]):
        ax = fig.add_subplot(gs[1, i])
        hb = ax.hexbin(val[C.TARGET], val[k], gridsize=38, mincnt=1, bins="log",
                       cmap="Blues", extent=(*lim, *lim), linewidths=0)
        ax.plot(lim, lim, color=C.INK, lw=1, ls="--", label="perfect estimate")
        bins = pd.cut(val[C.TARGET], np.arange(2, 11.5, 0.5))
        bm = val.groupby(bins, observed=True)[k].mean()
        ax.plot([b.mid for b in bm.index], bm.values, color=C.MODEL_COLORS[k], lw=2.2,
                label="mean estimate\nper observed bin")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xticks(range(2, 12, 2))
        ax.set_yticks(range(2, 12, 2))
        ax.set_xlabel("observed log1p(comments)")
        ax.set_ylabel("estimated log1p(comments)" if i == 0 else "")
        ax.set_title(f"({'bc'[i]}) {LBL.get(k, k)}: observed vs estimated")
        ax.legend(loc="lower right", fontsize=7.3)
        ax.grid(False)
    cax = fig.add_subplot(gs[1, 2])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("posts per hexagon (log scale)", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.3)
    L.save(fig, "Fig_T3_1_iteration1", selected=True)


def fig2(oof, imp):
    fig = plt.figure(figsize=(C.FIG_W, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.52, wspace=0.5)
    ax_year, ax_imp, ax_dec = (fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]),
                               fig.add_subplot(gs[1, 1]))
    fig_t, ax_t = plt.subplots(figsize=(5.2, 3.6))       # appendix view V07
    models = ["res_Ridge", "res_HGB"]
    col = {"Ridge": C.MODEL_COLORS["Ridge"], "HGB": C.MODEL_COLORS["HGB"]}

    # (a) residual vs creation year (years with >= 100 training posts)
    d = oof[oof["year"] >= 2014]
    t = binned(d, "year", models)
    t.to_csv(C.TABLES / "fig_T3_2a_resid_by_year.csv", index=False)
    ax = ax_year
    for k in ("Ridge", "HGB"):
        g = t[t["model"] == k]
        ax.fill_between(g["year"], g["lo"], g["hi"], color=col[k], alpha=.18, lw=0)
        ax.plot(g["year"], g["mean"], "o-", color=col[k], ms=4.5, lw=1.9, label=LBL.get(k, k))
    ax.axhline(0, color=C.INK, lw=0.8)
    ax.set_xticks(range(2014, 2025))
    ax.set_xlabel("creation year")
    ax.set_ylabel("mean residual\n(obs − est, log scale)")
    ax.set_title("(a) By creation year: Ridge v1 leaves a U-shape, HGB stays flat")
    ax.legend(loc="upper center", ncol=2)
    L.note(ax, "above 0 = more comments\nthan estimated", loc=(0.75, 0.97))

    # V07 (appendix): residual vs title length deciles
    d = oof.copy()
    d["tl_bin"] = pd.qcut(d["title_len"], 10)
    t = binned(d, "tl_bin", models)
    t["mid"] = t["tl_bin"].map(lambda b: b.mid)
    t.drop(columns="tl_bin").to_csv(C.TABLES / "fig_T3_2b_resid_by_title_len.csv", index=False)
    ax = ax_t
    for k, g in t.groupby("model"):
        ax.fill_between(g["mid"], g["lo"], g["hi"], color=col[k], alpha=.18, lw=0)
        ax.plot(g["mid"], g["mean"], "o-", color=col[k], ms=4, lw=1.8, label=LBL.get(k, k))
    ax.axhline(0, color=C.INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([15, 30, 60, 120, 240])
    ax.set_xticklabels(["15", "30", "60", "120", "240"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("title length, characters (decile midpoints, log axis)")
    ax.set_ylabel("mean residual (obs − est), log scale")
    ax.set_title("T3-V07  Title length: weak hump (Ridge v1)")
    ax.legend(loc="lower right")
    L.save(fig_t, "T3_V07_resid_title_len", appendix=True)

    # (b) permutation importance, sin/cos pairs merged
    imp = imp.copy()
    imp["feature"] = imp["feature"].str.replace(r"_(sin|cos)$", "", regex=True)
    imp = imp.groupby(["model", "feature"])["rmse_increase"].sum().unstack(0)
    imp = imp.rename(index={"year_frac": "year", "title_len": "title length",
                            "post_type": "post type", "is_question": "question '?'",
                            "is_nsfw": "NSFW", "hour": "hour (UTC)",
                            "weekday": "weekday", "month": "month"})
    imp = imp.sort_values("HGB")
    imp.to_csv(C.TABLES / "fig_T3_2c_permutation_importance.csv")
    ax = ax_imp
    yy = np.arange(len(imp))
    ax.barh(yy + 0.2, imp["Ridge"], height=0.38, color=col["Ridge"], label="Ridge v1")
    ax.barh(yy - 0.2, imp["HGB"], height=0.38, color=col["HGB"], label="HGB")
    ax.set_yticks(yy)
    ax.set_yticklabels(imp.index)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 1.5)
    ax.set_xticks([0, 0.01, 0.1, 1])
    ax.set_xticklabels(["0", "0.01", "0.1", "1"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("validation RMSE increase\nwhen the feature is shuffled (symlog)")
    ax.set_title("(b) Signal HGB uses that\nRidge v1 misses")
    ax.legend(loc="lower right")
    for f in ("year", "title length", "question '?'"):
        if f in imp.index:
            j = list(imp.index).index(f)
            ratio = imp.loc[f, "HGB"] / max(imp.loc[f, "Ridge"], 1e-4)
            ax.text(imp.loc[f, "HGB"] * 1.35, j - 0.2, f"×{ratio:.0f}", va="center",
                    ha="left", fontsize=7.5, color=C.MODEL_COLORS["HGB"], fontweight="bold")

    # (c) residual vs observed target decile (regression toward the mean)
    d = oof.copy()
    d["y_bin"] = pd.qcut(d[C.TARGET], 10)
    t = binned(d, "y_bin", models)
    t["mid"] = t["y_bin"].map(lambda b: b.mid)
    t.drop(columns="y_bin").to_csv(C.TABLES / "fig_T3_2d_resid_by_target_decile.csv", index=False)
    ax = ax_dec
    for k in ("Ridge", "HGB"):
        g = t[t["model"] == k]
        ax.plot(np.arange(1, 11), g["mean"], "o-", color=col[k], ms=4.5, lw=1.9, label=LBL.get(k, k))
    ax.axhline(0, color=C.INK, lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of the OBSERVED log1p(comments)\n(1 = fewest comments)")
    ax.set_ylabel("mean residual (log)")
    ax.set_title("(c) Both models shrink\ntoward the middle")
    ax.legend(loc="lower right")
    L.note(ax, "same curve for both\nmodels → unexplained\nvariance, not a\nmissing feature",
           loc=(0.04, 0.97))
    L.footnote(fig, "(a, c) grouped out-of-fold residuals on the training split (n = 34,488); "
                    "bands = 95% CI of the mean.\n(b) permutation importance on the validation split "
                    "(n = 7,389), sin/cos pairs merged; ×k = HGB importance ÷ Ridge v1 importance.")
    L.save(fig, "Fig_T3_2_diagnostics", selected=True)


def cell_table(oof, by2, res):
    g = oof.groupby(["subreddit", by2], observed=True)[res].agg(["mean", "size"])
    return g


def _hatch(ax):
    ax.patch.set_facecolor("white")
    ax.patch.set_hatch("////")
    ax.patch.set_edgecolor("#d4d4d4")


def _heat(ax, shown, cmap, norm, thresh):
    im = ax.imshow(np.ma.masked_invalid(shown.values), aspect="auto", cmap=cmap, norm=norm)
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            v = shown.iat[i, j]
            if np.isfinite(v) and abs(v) >= thresh:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.6,
                        color="white" if abs(v) > 0.55 else C.INK)
    _hatch(ax)
    # thin white separators between cells make rows easy to follow
    ax.set_xticks(np.arange(-0.5, shown.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, shown.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.tick_top()
    return im


def fig3(oof):
    fig, axes = plt.subplots(1, 3, figsize=(C.FIG_W, 10.6),
                             gridspec_kw={"width_ratios": [4, 4, 5], "wspace": 0.07})
    norm = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1)
    cmap = plt.get_cmap("RdBu").copy()      # red = overestimate (neg), blue = underestimate
    cmap.set_bad((0, 0, 0, 0))          # masked -> transparent over a hatched background

    sub_order = (oof.groupby("subreddit")["res_Ridge"].apply(lambda r: r.abs().mean())
                 .sort_values(ascending=False).index)

    tables = {}
    for ax, res, title in ((axes[0], "res_Ridge", "(a) Ridge v1"), (axes[1], "res_HGB", "(b) HGB")):
        g = cell_table(oof, "post_type", res)
        mean = g["mean"].unstack().reindex(index=sub_order, columns=TYPES)
        n = g["size"].unstack().reindex(index=sub_order, columns=TYPES).fillna(0)
        shown = mean.where(n >= MIN_CELL)
        tables[res] = mean.round(3).astype(str) + " (n=" + n.astype(int).astype(str) + ")"
        im = _heat(ax, shown, cmap, norm, 0.2)
        ax.set_xticks(range(4))
        ax.set_xticklabels(TYPES, fontsize=7.8)
        ax.set_yticks(range(len(sub_order)))
        ax.set_yticklabels(sub_order if ax is axes[0] else [], fontsize=7.4)
        big = int((shown.abs() >= 0.2).sum().sum())
        ncell = int(shown.notna().sum().sum())
        ax.set_title(f"{title}\nby post type\n{big} of {ncell} cells ≥ 0.2", fontsize=8.8,
                     y=1.045, pad=0, linespacing=1.3, va="bottom")
    pd.concat(tables, axis=1).to_csv(C.TABLES / "fig_T3_3ab_cells_sub_x_type.csv")

    # (c) subreddit x era (Ridge)
    d = oof.copy()
    d["era"] = pd.cut(d["year"], ERA_EDGES, labels=ERA_NAMES)
    g = cell_table(d, "era", "res_Ridge")
    mean = g["mean"].unstack().reindex(index=sub_order, columns=ERA_NAMES)
    n = g["size"].unstack().reindex(index=sub_order, columns=ERA_NAMES).fillna(0)
    shown = mean.where(n >= MIN_CELL)
    (mean.round(3).astype(str) + " (n=" + n.astype(int).astype(str) + ")").to_csv(
        C.TABLES / "fig_T3_3c_cells_sub_x_era.csv")
    ax = axes[2]
    im = _heat(ax, shown, cmap, norm, 0.3)
    ax.set_xticks(range(len(ERA_NAMES)))
    ax.set_xticklabels([e.replace("-", "–\n") if "-" in e else e for e in ERA_NAMES],
                       fontsize=7.4, linespacing=1.0)
    ax.set_yticks(range(len(sub_order)))
    ax.set_yticklabels([])
    big = int((shown.abs() >= 0.2).sum().sum())
    ncell = int(shown.notna().sum().sum())
    ax.set_title(f"(c) Ridge v1\nby era\n{big} of {ncell} cells ≥ 0.2", fontsize=8.8,
                 y=1.045, pad=0, linespacing=1.3, va="bottom")
    for a in axes:
        a.tick_params(axis="x", which="major", length=0, pad=3)
        a.tick_params(axis="y", which="major", length=0, pad=3)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.018, pad=0.012,
                      shrink=0.55, aspect=35)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(labelsize=7.3)
    cb.set_label("mean residual (obs − est, log)      red = fewer comments than estimated · "
                 "blue = more", fontsize=7.6)
    L.footnote(fig, "Grouped out-of-fold training residuals; rows sorted by Ridge v1's mean "
                    f"absolute residual. Hatched = fewer than {MIN_CELL} posts (not shown).\n"
                    "Numbers mark |mean| ≥ 0.2 in (a, b) and ≥ 0.3 in (c); "
                    "+0.69 ≈ 2× more comments than estimated, −0.69 ≈ half.", y=0.068)
    L.save(fig, "Fig_T3_3_community", selected=True)


def eda_train(tr):
    """Marginal relationships, TRAIN rows only (no validation/test peeking)."""
    fig, axes = plt.subplots(2, 2, figsize=(C.FIG_W, 5.8),
                             gridspec_kw={"wspace": 0.32, "hspace": 0.55})
    axes = axes.ravel()
    ax = axes[0]
    data = [tr.loc[tr["post_type"] == t, C.TARGET] for t in TYPES]
    bp = ax.boxplot(data, tick_labels=TYPES, patch_artist=True, widths=0.55,
                    showfliers=False, medianprops={"color": C.INK})
    for p, t in zip(bp["boxes"], TYPES):
        p.set_facecolor(C.PT_COLORS[t])
        p.set_alpha(0.75)
    ax.set_ylabel("log1p(comments)")
    ax.set_title("(a) by post type")
    for ax, col, title in ((axes[1], "title_len", "(b) by title length decile"),
                           (axes[2], "year", "(c) by creation year")):
        d = tr if col != "year" else tr[tr["year"] >= 2014]
        key = pd.qcut(d[col], 10) if col == "title_len" else d[col]
        g = d.groupby(key, observed=True)[C.TARGET].quantile([.25, .5, .75]).unstack()
        x = [b.mid for b in g.index] if col == "title_len" else g.index
        ax.fill_between(x, g[.25], g[.75], color=C.OI["blue"], alpha=.18, lw=0, label="IQR")
        ax.plot(x, g[.5], "o-", color=C.OI["blue"], ms=4, label="median")
        ax.set_title(title)
        ax.set_ylabel("log1p(comments)")
        if col == "title_len":
            ax.set_xscale("log")
            ax.set_xticks([15, 30, 60, 120, 240])
            ax.set_xticklabels(["15", "30", "60", "120", "240"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlabel("title length, characters (log axis)")
        else:
            ax.set_xlabel("creation year")
        ax.legend(loc="lower right" if col == "year" else "upper left")
    ax = axes[3]
    rows = []
    for f in ("is_question", "is_nsfw"):
        for v in (0, 1):
            s = tr.loc[tr[f] == v, C.TARGET]
            rows.append({"f": f"{'question' if f == 'is_question' else 'NSFW'} = {v}",
                         "med": s.median(), "n": len(s)})
    r = pd.DataFrame(rows)
    ax.barh(r["f"], r["med"], color=[C.OI["grey"], C.OI["purple"]] * 2)
    for i, rr in r.iterrows():
        ax.text(rr["med"] + 0.1, i, f"n = {rr['n']:,}", va="center", fontsize=7.3)
    ax.set_xlim(0, 10)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("median log1p(comments)")
    ax.set_title("(d) binary flags")
    fig.suptitle("T3-V03  Marginal relationships on the TRAINING split only (n = 34,488)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=0.99)
    L.save(fig, "T3_V03_eda_train", appendix=True)


def per_sub_rmse(val):
    rows = []
    for s, g in val.groupby("subreddit"):
        rows.append({"subreddit": s, "n": len(g),
                     **{k: np.sqrt(np.mean((g[k] - g[C.TARGET]) ** 2))
                        for k in ("Subreddit median", "Ridge", "HGB")}})
    t = pd.DataFrame(rows).sort_values("HGB")
    t.to_csv(C.TABLES / "appx_val_rmse_by_subreddit.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 9))
    y = np.arange(len(t))
    for k, mk in (("Subreddit median", "|"), ("Ridge", "o"), ("HGB", "D")):
        ax.scatter(t[k], y, s=20, marker=mk, color=C.MODEL_COLORS[k], label=LBL.get(k, k), zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(t["subreddit"], fontsize=7.5)
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.set_xlabel("validation RMSE within subreddit (log)")
    ax.legend(loc="lower right")
    ax.set_title("T3-V12  Error is community-specific (validation)")
    L.save(fig, "T3_V12_val_rmse_by_subreddit", appendix=True)


def main():
    L.style()
    oof = pd.read_csv(C.PREDS / "iter1_train_oof.csv")
    val = pd.read_csv(C.PREDS / "iter1_val_predictions.csv")
    met = pd.read_csv(C.TABLES / "iter1_val_metrics.csv")
    imp = pd.read_csv(C.TABLES / "iter1_permutation_importance.csv")
    for k in ("Ridge", "HGB", "Subreddit median"):
        oof[f"res_{k}"] = oof[C.TARGET] - oof[k]

    fig1(val, met)
    fig2(oof, imp)
    fig3(oof)

    df = L.load_with_split()
    eda_train(df[df["split"] == "train"])
    per_sub_rmse(val)
    print("iteration-1 figures written")


if __name__ == "__main__":
    main()
