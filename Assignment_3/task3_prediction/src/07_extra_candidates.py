"""Step 7 - candidate views generated, inspected and NOT selected for the main
report (kept so the figure index can justify each omission with evidence).

  T3_V23_resid_time_of_day.png   residual vs hour (UTC) and weekday, Ridge v1
  T3_V24_resid_distribution.png  residual distribution + normal Q-Q, Ridge v2 vs HGB
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import t3_config as C
import t3_lib as L


def main():
    L.style()
    oof = pd.read_csv(C.PREDS / "iter2_train_oof.csv")
    df = L.load_with_split()
    tr = df[df["split"] == "train"][["id", "hour_utc", "weekday"]]
    oof = oof.merge(tr, on="id", how="left", validate="one_to_one")
    res = oof[C.TARGET] - oof["Ridge"]

    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_W, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    rows = []
    for ax, col, lab in ((axes[0], "hour_utc", "hour of creation (UTC)"),
                         (axes[1], "weekday", "weekday (0 = Monday, UTC)")):
        g = res.groupby(oof[col]).agg(["mean", "std", "size"])
        se = g["std"] / np.sqrt(g["size"])
        ax.fill_between(g.index, g["mean"] - 1.96 * se, g["mean"] + 1.96 * se,
                        color=C.OI["blue"], alpha=.18, lw=0)
        ax.plot(g.index, g["mean"], "o-", ms=3.5, color=C.OI["blue"])
        ax.axhline(0, color=C.INK, lw=0.8)
        ax.set_xlabel(lab)
        g.assign(var=col).to_csv(C.TABLES / f"cand_V23_resid_by_{col}.csv")
    axes[0].set_ylabel("mean residual (obs − est), Ridge v1")
    fig.suptitle("T3-V23  Time-of-day / weekday residuals\n(omitted: all bins within ±0.07)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.1)
    L.save(fig, "T3_V23_resid_time_of_day")

    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_W, 3.4), gridspec_kw={"wspace": 0.32})
    for k, col in (("Ridge v2", C.OI["green"]), ("HGB", C.OI["verm"])):
        r = oof[C.TARGET] - oof[k]
        axes[0].hist(r, bins=120, histtype="step", lw=1.5, color=col, density=True,
                     label=f"{k}: skew {stats.skew(r):.2f}, kurt {stats.kurtosis(r):.1f}")
        (osm, osr), _ = stats.probplot(r, dist="norm")
        axes[1].plot(osm[::25], osr[::25], ".", ms=2.5, color=col, label=k)
    axes[0].set_xlabel("residual (obs − est, log)")
    axes[0].set_xlim(-4, 3)
    axes[0].legend(loc="upper left", fontsize=7)
    axes[0].set_ylabel("density")
    lim = (-4.2, 4.2)
    axes[1].plot(lim, [l * 0.64 for l in lim], color=C.INK, lw=0.8, ls="--",
                 label="normal, sd 0.64")
    axes[1].set_xlabel("theoretical normal quantile")
    axes[1].set_ylabel("residual quantile")
    axes[1].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("T3-V24  Residual distribution (omitted: heavy left tail = low-comment\n"
                 "outliers; already conveyed by Fig T3.2c / V09t)", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=1.1)
    L.save(fig, "T3_V24_resid_distribution")
    print("extra candidates written")


if __name__ == "__main__":
    main()
