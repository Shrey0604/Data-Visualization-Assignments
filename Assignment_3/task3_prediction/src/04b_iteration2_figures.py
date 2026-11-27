"""Step 4b - visual analysis of the second iteration (development data only).

Fig_T3_4_iteration2.png  (drawn at the printed width C.FIG_W)
  (a) V13 cumulative ablation: paired validation RMSE change vs Ridge v1 (95% CI)
  (b) V14 before/after residual by creation year (grouped OOF, train)
  (c) V16 learned year effect, corpus-wide (partial dependence on validation)
  (d) V16 learned year effect for three communities (per-subreddit slopes)
Appendix:
  T3_V15_V17_iter2_supporting.png   structured-cell counts; learned title-length effect
  T3_V18_val_rmse_change_by_subreddit.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import t3_config as C
import t3_lib as L

COL = {"Ridge": C.MODEL_COLORS["Ridge"], "Ridge v2": C.MODEL_COLORS["Ridge v2"],
       "HGB": C.MODEL_COLORS["HGB"]}
LBL = C.MODEL_LABEL
SHORT = {"Ridge v1": "Ridge v1", "+ year spline": "+ year spline",
         "+ title spline": "+ title spline", "+ subreddit × type": "+ sub × type",
         "+ subreddit × question": "+ sub × question",
         "+ subreddit × year slope": "+ sub × year slope"}


def main():
    L.style()
    abl = pd.read_csv(C.TABLES / "iter2_ablation.csv")
    met = pd.read_csv(C.TABLES / "iter2_val_metrics.csv").set_index("model")
    oof = pd.read_csv(C.PREDS / "iter2_train_oof.csv")
    cells = pd.read_csv(C.TABLES / "iter2_cell_diagnostics.csv")
    ey = pd.read_csv(C.TABLES / "iter2_effects_year.csv")
    et = pd.read_csv(C.TABLES / "iter2_effects_title.csv")

    fig = plt.figure(figsize=(C.FIG_W, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.36, width_ratios=[1.08, 1])
    fig_x, axes_x = plt.subplots(1, 2, figsize=(C.FIG_W, 3.5),       # appendix V15 + V17
                                 gridspec_kw={"wspace": 0.45})

    # (a) ablation ladder
    ax = fig.add_subplot(gs[0, 0])
    a = abl.copy()
    a.loc[0, ["dRMSE_vs_Ridge v1", "dRMSE_vs_Ridge v1_lo", "dRMSE_vs_Ridge v1_hi"]] = 0
    y = np.arange(len(a))[::-1]
    ax.hlines(y, a["dRMSE_vs_Ridge v1_lo"], a["dRMSE_vs_Ridge v1_hi"], color=C.MUTED, lw=2.2)
    ax.scatter(a["dRMSE_vs_Ridge v1"], y, s=46, color=COL["Ridge v2"], zorder=3,
               edgecolor="white", lw=1)
    hgb_gap = met.loc["HGB", "RMSE_log"] - met.loc["Ridge", "RMSE_log"]
    ax.axvline(hgb_gap, color=COL["HGB"], ls="--", lw=1.2)
    ax.text(hgb_gap + 0.0008, y[0], "HGB\n(iteration 1)", color=COL["HGB"], fontsize=7.3,
            va="center")
    ax.axvline(0, color=C.INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{SHORT[s]} ({e})" if e != "-" else SHORT[s]
                        for s, e in zip(a["step"], a["evidence"])], fontsize=7.8)
    ax.set_ylim(-0.6, len(a) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ validation RMSE vs Ridge v1\n(log scale; paired 95% CI)")
    closed = abl["dRMSE_vs_Ridge v1"].iloc[-1] / hgb_gap
    # a block "helps" on validation if it lowers RMSE by more than 0.0005 over the previous step
    step_gain = abl["dRMSE_vs_Ridge v1"].diff().fillna(abl["dRMSE_vs_Ridge v1"])
    n_help = int((step_gain < -0.0005).sum())
    ax.set_title(f"(a) {n_help} of {len(abl) - 1} blocks help on validation;\n"
                 f"{closed:.0%} of the gap to HGB closed")
    ax.set_xlim(hgb_gap - 0.005, 0.004)

    # (b) residual by year before / after
    ax = fig.add_subplot(gs[0, 1])
    d = oof[oof["year"] >= 2014]
    rows = []
    for k in ("Ridge", "Ridge v2", "HGB"):
        r = (d[C.TARGET] - d[k]).groupby(d["year"])
        t = pd.DataFrame({"mean": r.mean(), "se": r.std() / np.sqrt(r.size())})
        t["model"] = k
        rows.append(t.reset_index())
        ax.fill_between(t.index, t["mean"] - 1.96 * t["se"], t["mean"] + 1.96 * t["se"],
                        color=COL[k], alpha=.13, lw=0)
        ax.plot(t.index, t["mean"], "o-", ms=3.5, lw=1.7, color=COL[k], label=LBL.get(k, k))
    pd.concat(rows).to_csv(C.TABLES / "fig_T3_4b_resid_by_year.csv", index=False)
    ax.axhline(0, color=C.INK, lw=0.8)
    ax.set_xticks(range(2014, 2025, 2))
    ax.set_xlabel("creation year")
    ax.set_ylabel("mean residual (obs − est, log)")
    ax.set_title("(b) The year U-shape is removed\n(before vs after)")
    ax.legend(loc="upper right", fontsize=7.3)

    # appendix V15: structured-cell counts
    ax = axes_x[0]
    fam = ["subreddit × type", "subreddit × question", "subreddit × era"]
    c = cells[cells["cells"].isin(fam)].pivot(index="cells", columns="model",
                                              values="n_abs_ge_0.2").loc[fam]
    tot = cells[cells["cells"].isin(fam)].groupby("cells")["n_cells"].first().loc[fam]
    x = np.arange(len(fam))
    for i, k in enumerate(("Ridge", "Ridge v2", "HGB")):
        bars = ax.bar(x + (i - 1) * 0.26, c[k], width=0.24, color=COL[k], label=LBL.get(k, k))
        for b, v in zip(bars, c[k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, str(int(v)), ha="center",
                    fontsize=7.3, color=C.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f.replace('subreddit', 'sub')}\n(of {int(n)} cells)"
                        for f, n in zip(fam, tot)], fontsize=7.5)
    ax.set_ylabel("cells with |mean residual| ≥ 0.2")
    ax.set_title("T3-V15  Structured residual cells\n(partly by construction)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

    # (c) learned year effect, all posts
    ax = fig.add_subplot(gs[1, 0])
    for k in ("Ridge", "Ridge v2", "HGB"):
        ax.plot(ey["year_frac"], ey[f"{k} | all"], lw=2, color=COL[k], label=LBL.get(k, k),
                ls="--" if k == "HGB" else "-")
    ax.axhline(0, color=C.INK, lw=0.6)
    ax.set_xticks(range(2014, 2026, 2))
    ax.set_xlabel("creation year\n(all other features held as observed)")
    ax.set_ylabel("partial effect on log1p(comments)")
    dip = ey.loc[ey["HGB | all"].idxmin()]
    ax.annotate("r/Art block\n(collection artefact)", xy=(dip["year_frac"], dip["HGB | all"]),
                xytext=(dip["year_frac"] - 4.7, dip["HGB | all"] + 0.03), fontsize=7,
                color=C.MUTED, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=C.MUTED, lw=0.7))
    ax.set_title("(c) Learned year effect: fall,\ntrough, partial rebound")
    ax.legend(loc="lower left", fontsize=7.3)

    # (d) learned year effect, three communities (direct labels instead of a legend)
    ax = fig.add_subplot(gs[1, 1])
    subs = {"Art": C.OI["purple"], "NoStupidQuestions": C.OI["blue"],
            "personalfinance": C.OI["orange"]}
    short = {"Art": "Art*", "NoStupidQuestions": "NoStupid-\nQuestions",
             "personalfinance": "personal-\nfinance"}
    yrs = oof.groupby("subreddit")["year"].quantile([0.05, 0.95]).unstack()
    for s, col in subs.items():
        lo, hi = yrs.loc[s, 0.05], yrs.loc[s, 0.95] + 1      # observed span only
        m = (ey["year_frac"] >= lo) & (ey["year_frac"] <= hi)
        xs, ys = ey.loc[m, "year_frac"], ey.loc[m, f"Ridge v2 | {s}"]
        ax.plot(xs, ys, lw=2.2, color=col)
        ax.plot(xs, ey.loc[m, f"HGB | {s}"], lw=1.2, color=col, ls="--")
        ax.text(xs.iloc[-1] + 0.25, ys.iloc[-1], f"{short[s]}\n({int(lo)}–{int(hi) - 1})",
                color=col, fontsize=7.2, va="center", fontweight="bold", linespacing=1.1)
    ax.axhline(0, color=C.INK, lw=0.6)
    ax.set_xlim(2015.5, 2028.3)
    ax.set_ylim(-2.15, 1.6)
    ax.set_xticks(range(2016, 2026, 2))
    ax.spines["bottom"].set_bounds(2015.5, 2025)
    ax.set_xlabel("creation year\n(each community's 5–95% year span)")
    ax.set_title("(d) …but communities\nage differently")
    L.note(ax, "solid = Ridge v2\ndashed = HGB\n* Art: 257 recent posts\n  (collection artefact)", loc=(0.03, 0.40))

    # appendix V17: title length effect
    ax = axes_x[1]
    for k in ("Ridge", "Ridge v2", "HGB"):
        ax.plot(et["title_len"], et[k], lw=2, color=COL[k], label=LBL.get(k, k),
                ls="--" if k == "HGB" else "-")
    ax.axhline(0, color=C.INK, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300])
    ax.set_xticklabels(["10", "30", "100", "300"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("title length, characters (log axis)")
    span = {k: et[k].max() - et[k].min() for k in ("Ridge v2", "HGB")}
    yr_span = ey["Ridge v2 | all"].max() - ey["Ridge v2 | all"].min()
    ax.set_title("T3-V17  Learned title-length effect\n"
                 f"(small: range {span['Ridge v2']:.2f} vs {yr_span:.2f} for year)")
    ax.set_ylabel("partial effect on log1p(comments)")
    ax.legend(loc="lower center")

    L.footnote(fig, "(a) validation split, n = 7,389, paired bootstrap; (b) grouped out-of-fold "
                    "residuals on training, n = 34,488, bands = 95% CI;\n(c, d) partial dependence "
                    "on validation rows, centred at 0. Ridge v1 = blue, Ridge v2 = green, HGB = orange "
                    "(dashed).", y=0.0)
    L.save(fig, "Fig_T3_4_iteration2", selected=True)
    L.save(fig_x, "T3_V15_V17_iter2_supporting", appendix=True)

    # appendix: where did iteration 2 help? (per-subreddit validation RMSE change)
    val = pd.read_csv(C.PREDS / "iter2_val_predictions.csv")
    rows = []
    for s, g in val.groupby("subreddit"):
        r1 = np.sqrt(np.mean((g["Ridge"] - g[C.TARGET]) ** 2))
        r2 = np.sqrt(np.mean((g["Ridge v2"] - g[C.TARGET]) ** 2))
        rows.append({"subreddit": s, "n": len(g), "Ridge": r1, "Ridge v2": r2, "delta": r2 - r1})
    t = pd.DataFrame(rows).sort_values("delta")
    t.to_csv(C.TABLES / "appx_val_rmse_change_by_subreddit.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 9))
    yy = np.arange(len(t))
    ax.barh(yy, t["delta"], color=np.where(t["delta"] < 0, COL["Ridge v2"], C.OI["grey"]))
    ax.set_yticks(yy)
    ax.set_yticklabels(t["subreddit"], fontsize=7.5)
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=C.INK, lw=0.8)
    ax.set_xlabel("Δ validation RMSE within subreddit (Ridge v2 − Ridge v1)")
    ax.set_title("T3-V18  Where iteration 2 helped (validation)")
    L.note(ax, f"improved in {int((t['delta'] < 0).sum())} of 50 subreddits\n"
               "(green = lower error)", loc=(0.55, 0.08))
    L.save(fig, "T3_V18_val_rmse_change_by_subreddit", appendix=True)
    print("iteration-2 figures written")


if __name__ == "__main__":
    main()
