"""Four static views for the two analysis iterations."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from contrasts import METRICS, MIN_CELL

INK = "#192e3a"
MUTED = "#4d6470"
TEAL = "#0e686d"
ORANGE = "#a54b21"
BLUE = "#305e9a"
LIGHT = "#d9e7e8"
GRID = "#e5ebed"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def title(fig, heading, subtitle):
    fig.text(.06, .945, heading, fontsize=21, fontweight="bold", va="top")
    fig.text(.06, .878, subtitle, color=MUTED, fontsize=11, va="top")


def save(fig, directory, filename):
    fig.savefig(directory / filename, dpi=180)
    plt.close(fig)


def axis_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0)


def pair_labels(frame):
    return [f"{a.title()} − {b.title()}" for a, b in zip(frame["type_a"], frame["type_b"])]


def plot_pooled(summary, directory):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.3))
    fig.subplots_adjust(left=.15, right=.96, top=.77, bottom=.2, wspace=.36)
    title(fig, "How does discussion vary by post type?",
          "All selected top posts pooled across subreddits. Each post contributes once per defined measure.")
    for ax, (metric, label) in zip(axes, METRICS.items()):
        data = summary.loc[summary["metric"].eq(metric)]
        available = data.dropna(subset=["median"])
        boxes = [
            {key: np.log10(1 + getattr(row, name))
             for key, name in zip(("whislo", "q1", "med", "q3", "whishi"),
                                  ("q05", "q25", "median", "q75", "q95"))}
            for row in available.itertuples()
        ]
        positions = np.arange(len(data))
        if boxes:
            ax.bxp(boxes, positions=positions[data["median"].notna()], orientation="horizontal",
                   widths=.44, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": LIGHT, "edgecolor": TEAL},
                   medianprops={"color": TEAL, "linewidth": 2.4},
                   whiskerprops={"color": TEAL}, capprops={"color": TEAL})
        ax.set_yticks(positions, [f"{r.post_type.title()}   {r.n:,}" for r in data.itertuples()])
        ax.set_ylim(-.55, len(data) - .45)
        ax.invert_yaxis()
        left = np.log10(1 + available["q05"].min()) - .19 if boxes else -.06
        right = np.log10(1 + available["q95"].max()) + .16 if boxes else 1.2
        right = max(right, left + .8)
        ticks = [0, *(np.array([1, 3]) * 10.0 ** np.arange(int(np.ceil(right)) + 1)[:, None]).ravel()]
        ticks = [value for value in ticks if left <= np.log10(1 + value) <= right]
        ax.set_xticks(np.log10(1 + np.array(ticks)), [f"{value:,.0f}" for value in ticks])
        ax.set_xlim(left, right)
        ax.set_xlabel(label, labelpad=10)
        axis_grid(ax)
    fig.text(.06, .055, "Usable post counts are shown next to each type. Boxes show the middle 50% and medians. "
             "Whiskers span the 5th–95th percentiles.", color=MUTED, fontsize=9.5)
    save(fig, directory, "01_pooled_discussion.png")


def plot_coverage(coverage, directory):
    n_communities = len(coverage)
    split_at = (n_communities + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 11.2))
    fig.subplots_adjust(left=.176, right=.965, top=.84, bottom=.103, wspace=.54)
    fig.text(.06, .945, "Post-type coverage by subreddit", fontsize=21, fontweight="bold", va="top")
    fig.text(.06, .901, "Each cell counts top posts. A pair enters the main comparison when both cells "
             f"have at least {MIN_CELL} usable posts.", va="top", fontsize=11, color=MUTED)
    colors = ["#f0f2f3", "#d1e3e1", TEAL]
    for ax, frame in zip(axes, (coverage.iloc[:split_at], coverage.iloc[split_at:])):
        if frame.empty:
            ax.set_axis_off()
            continue
        counts = frame.to_numpy()
        levels = (counts > 0).astype(int) + (counts >= MIN_CELL).astype(int)
        ax.imshow(levels, aspect="auto", interpolation="nearest",
                  cmap=ListedColormap(colors), vmin=0, vmax=2)
        ax.set_xticks(range(len(frame.columns)), [name.title() for name in frame.columns])
        ax.set_yticks(range(len(frame)), [f"r/{name}" for name in frame.index], fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xticks(np.arange(-.5, len(frame.columns), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(frame), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", bottom=False, top=False, left=False)
        for (y, x), count in np.ndenumerate(counts):
            ax.text(x, y, f"{count:,}" if count else "·", ha="center", va="center",
                    fontsize=8.8, color="white" if levels[y, x] == 2 else MUTED)
    fig.legend([Patch(color=color) for color in colors],
               ["Absent", f"1–{MIN_CELL - 1} posts", f"{MIN_CELL}+ posts"], loc="lower left",
               bbox_to_anchor=(.06, .027), frameon=False, ncols=3)
    save(fig, directory, "02_subreddit_coverage.png")


def plot_local(summary, local, directory):
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    fig.subplots_adjust(left=.17, right=.81, top=.76, bottom=.205)
    title(fig, "How consistent are the gaps within subreddits?",
          "Each dot is one eligible subreddit’s difference between its two post-type medians.")
    rate = list(METRICS)[1]
    pairs = summary.loc[summary["metric"].eq(rate)]
    if pairs.empty:
        ax.text(.5, .5, "At least two post types are needed.", transform=ax.transAxes, ha="center")
    max_abs = 10.
    for position, row in enumerate(pairs.itertuples()):
        cells = local.loc[local["metric"].eq(rate) & local["type_a"].eq(row.type_a)
                          & local["type_b"].eq(row.type_b)]
        deltas = cells["delta_a_minus_b"].sort_values().to_numpy()
        if len(deltas):
            offsets = np.resize([0, -.17, .17, -.32, .32], len(deltas))
            color = np.where(deltas > 0, TEAL, np.where(deltas < 0, ORANGE, MUTED))
            ax.scatter(deltas, position + offsets, c=color, s=39, edgecolors="white", linewidth=.55, zorder=3)
            max_abs = max(max_abs, np.abs(deltas).max())
        ax.text(1.03, position, f"{row.positive_subreddits} of {row.n_subreddits}",
                transform=ax.get_yaxis_transform(), va="center", color=MUTED)
    ax.text(1.03, 1.015, "First type higher", transform=ax.transAxes, fontsize=10, color=INK)
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlim(-max_abs * 1.24, max_abs * 1.24)
    ticks = [5, *(10. ** np.arange(1, int(np.floor(np.log10(max_abs))) + 1))]
    ticks = [*-np.array(ticks[::-1]), 0, *ticks]
    ax.set_xticks(ticks, [f"{value:,.0f}".replace("-", "−") for value in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(pairs)), pair_labels(pairs))
    ax.set_ylim(max(len(pairs) - .48, .5), -.57)
    ax.set_xlabel("Difference in comments per 1,000 net-score units (first type minus second)", labelpad=12)
    ax.axvline(0, color=MUTED, linewidth=1.2)
    axis_grid(ax)
    fig.text(.06, .055, "The scale compresses differences beyond ±5. Vertical offsets separate nearby dots. "
             "Eligibility requires 20 usable posts of each type.", color=MUTED, fontsize=10)
    save(fig, directory, "03_within_subreddit_differences.png")


def plot_summary(summary, directory):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.4))
    fig.subplots_adjust(left=.18, right=.975, top=.75, bottom=.23, wspace=.35)
    title(fig, "How do pooled gaps compare with within-subreddit gaps?",
          "Each panel uses pairwise median differences. Subreddit counts refer to the within-subreddit estimate.")
    for ax, (metric, label) in zip(axes, METRICS.items()):
        data = summary.loc[summary["metric"].eq(metric)]
        labels = [f"{pair}   ({n})" for pair, n in zip(pair_labels(data), data["n_subreddits"])]
        for y, row in enumerate(data.itertuples()):
            ax.scatter(row.all_posts_pooled_delta, y - .24, marker="s", color=MUTED, s=28, zorder=3)
            if row.n_subreddits:
                ax.scatter(row.overlap_pooled_delta, y, marker="^", color=BLUE, s=41, zorder=3)
                ax.hlines(y + .24, row.ci_low, row.ci_high, color=TEAL, linewidth=1.8, zorder=3)
                ax.scatter(row.within_delta, y + .24, marker="o", color=TEAL, s=42, zorder=4,
                           edgecolors="white", linewidth=.55)
            else:
                ax.text(.99, y, "No overlap", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", color=MUTED)
        ax.axvline(0, color=MUTED, linewidth=1.1)
        ax.set_yticks(range(len(data)), labels, fontsize=9.5)
        ax.set_ylim(max(len(data) - .52, .5), -.51)
        ax.set_xlabel(f"{label}\nFirst type minus second", labelpad=10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis_grid(ax)
    handles = [
        Line2D([], [], marker="s", linestyle="", color=MUTED, label="All posts pooled"),
        Line2D([], [], marker="^", linestyle="", color=BLUE, label="Eligible posts pooled"),
        Line2D([], [], marker="o", color=TEAL, label="Weighted within subreddit + 95% bootstrap interval"),
    ]
    fig.legend(handles=handles, frameon=False, ncols=3, loc="lower left",
               bbox_to_anchor=(.06, .069), fontsize=10)
    fig.text(.06, .044, "Bootstrap intervals resample posts within observed cells, holding subreddit membership "
             "and weights fixed.", color=MUTED, fontsize=9.5)
    save(fig, directory, "04_pooled_vs_within.png")
