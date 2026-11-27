"""Step 5b - figures for the frozen test comparison. Reads saved outputs only;
never refits or re-scores a model.

  images/Fig_T3_5_test.png  (drawn at the printed width C.FIG_W)
    (a) V19 test RMSE with bootstrap CI   (b) V20 count-scale MAE / MedAE
    (c) V21 RMSE by content type
  appendix: T3_V09t_test_resid_by_decile.png, T3_V22_test_rmse_by_subreddit.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import t3_config as C
import t3_lib as L

# same top-to-bottom / left-to-right order as the report table: baselines, v1, v2, HGB
ORDER = ["Global median", "Subreddit median", "Ridge", "Ridge v2", "HGB"]
LABEL = C.MODEL_LABEL
COL = {k: C.MODEL_COLORS[k] for k in ORDER}


def main():
    L.style()
    pred = pd.read_csv(C.PREDS / "test_predictions.csv")
    met = pd.read_csv(C.TABLES / "test_metrics.csv")
    by_type = pd.read_csv(C.TABLES / "test_metrics_by_type.csv")
    by_sub = pd.read_csv(C.TABLES / "test_metrics_by_subreddit.csv")
    m = met.set_index("model").loc[ORDER]

    fig = plt.figure(figsize=(C.FIG_W, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 1], hspace=0.48, wspace=0.42)

    # (a) log-scale RMSE with CI
    ax = fig.add_subplot(gs[0, :])
    y = np.arange(len(ORDER))[::-1]
    ax.hlines(y, m["RMSE_log_lo"], m["RMSE_log_hi"], color=C.MUTED, lw=2.2)
    ax.scatter(m["RMSE_log"], y, s=55, color=[COL[k] for k in ORDER], zorder=3,
               edgecolor="white", lw=1.2)
    for yi, k in zip(y, ORDER):
        ax.text(m.loc[k, "RMSE_log_hi"] + 0.012, yi,
                f"{m.loc[k, 'RMSE_log']:.3f}   R² = {m.loc[k, 'R2_log']:.3f}".replace("-", "−"),
                va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(k, k) for k in ORDER], fontsize=8.3)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlim(0.55, 1.36)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test RMSE, log1p(comments)   (dot = estimate, bar = 95% bootstrap CI)")
    ax.set_title(f"(a) Frozen models on the untouched test split (n = {len(pred):,}): lower is better")

    # (b) count-scale errors
    ax = fig.add_subplot(gs[1, 0])
    sub = ORDER[1:]
    x = np.arange(len(sub))
    for j, (col_, lab, off) in enumerate((("MAE_count", "mean abs. error", -0.2),
                                          ("MedAE_count", "median abs. error", 0.2))):
        vals = m.loc[sub, col_]
        lo = vals - m.loc[sub, f"{col_}_lo"]
        hi = m.loc[sub, f"{col_}_hi"] - vals
        ax.bar(x + off, vals, width=0.38, color=[COL[k] for k in sub],
               alpha=1 if j == 0 else 0.45, yerr=[lo, hi], ecolor="#555555", capsize=2,
               error_kw={"lw": 1}, label=lab)
        for xi, v, h in zip(x, vals, m.loc[sub, f"{col_}_hi"]):
            ax.text(xi + off, h + 25, f"{v:,.0f}", ha="center", fontsize=6.9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(k, k).replace(" median", "\nmedian") for k in sub], fontsize=7.6)
    ax.set_ylabel("absolute error, comments\n(original count scale)")
    ax.set_ylim(0, 1250)
    ax.set_title("(b) Errors in comment counts")
    leg = ax.legend(loc="upper center", fontsize=7.2, ncol=2, bbox_to_anchor=(0.5, 1.0),
                    handlelength=1.2, columnspacing=1.0)
    for h in leg.legend_handles:
        h.set_color(C.OI["grey"])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"test median post = {np.median(pred[C.TARGET_RAW]):,.0f} comments;\n"
                  "estimates back-transformed with expm1", fontsize=7.6)

    # (c) by content type: dot plot, because RMSE differences between models are
    # small relative to the level and a bar chart would need a truncated axis
    ax = fig.add_subplot(gs[1, 1])
    types = ["image", "link", "text", "video"]
    mods = ["Subreddit median", "Ridge", "Ridge v2", "HGB"]
    bt = by_type.pivot(index="post_type", columns="model", values="RMSE_log").loc[types]
    ns = by_type.groupby("post_type")["n"].first().loc[types]
    yy = np.arange(len(types))[::-1]
    for yi, t in zip(yy, types):
        ax.hlines(yi, bt.loc[t, mods].min(), bt.loc[t, mods].max(), color="#cfcfcf", lw=1.2,
                  zorder=1)
    for i, k in enumerate(mods):           # small vertical dodge so near-ties stay visible
        ax.scatter(bt[k], yy + (1.5 - i) * 0.11, s=36, color=COL[k], edgecolor="white",
                   lw=0.8, zorder=3, label=LABEL.get(k, k))
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{t}\n(n = {n:,})" for t, n in zip(types, ns)], fontsize=7.6)
    ax.set_ylim(-0.6, len(types) - 0.4)
    ax.set_xlim(0.53, 0.80)
    ax.set_xlabel("test RMSE, log1p(comments)")
    ax.set_title("(c) Error by content type")
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    ax.grid(axis="y", visible=False)

    L.save(fig, "Fig_T3_5_test", selected=True)

    # appendix: shrinkage by observed decile on test (repeats Fig 2c on held-out data)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    pred["y_bin"] = pd.qcut(pred[C.TARGET], 10, labels=False) + 1
    rows = []
    for k in ("Ridge", "Ridge v2", "HGB"):
        r = (pred[C.TARGET] - pred[k]).groupby(pred["y_bin"]).mean()
        rows.append(pd.DataFrame({"decile": r.index, "mean_resid": r.values, "model": k}))
        ax.plot(r.index, r.values, "o-", ms=3.8, lw=1.8, color=COL[k], label=LABEL.get(k, k))
    pd.concat(rows).to_csv(C.TABLES / "fig_T3_5d_resid_by_decile.csv", index=False)
    ax.axhline(0, color=C.INK, lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of OBSERVED log1p(comments), test (1 = fewest)")
    ax.set_ylabel("mean residual (obs − est, log)")
    ax.set_title("T3-V09t  Test: extremes still pulled to the middle")
    ax.legend(loc="upper left")
    L.save(fig, "T3_V09t_test_resid_by_decile", appendix=True)

    # appendix: per-subreddit test error
    fig, ax = plt.subplots(figsize=(6.5, 9))
    yy = np.arange(len(by_sub))
    for k, mk in (("Subreddit median", "|"), ("Ridge", "o"), ("Ridge v2", "s"), ("HGB", "D")):
        ax.scatter(by_sub[k], yy, s=18, marker=mk, color=COL[k], label=LABEL.get(k, k), zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels(by_sub["subreddit"], fontsize=7.5)
    ax.set_ylim(-0.8, len(by_sub) - 0.2)
    ax.set_xlabel("test RMSE within subreddit (log)")
    ax.legend(loc="lower right")
    ax.set_title("T3-V22  Test error by community")
    L.save(fig, "T3_V22_test_rmse_by_subreddit", appendix=True)
    print("test figures written")


if __name__ == "__main__":
    main()
