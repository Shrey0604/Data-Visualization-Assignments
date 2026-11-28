"""Check whether post age, rather than community, drives the subreddit-relative profiles.

Crossposting launched on Reddit in late 2017, so posts created earlier have almost no
crossposts. This script measures that effect on the saved partitions, then refits the
relative representation with baselines taken within subreddit and period.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

import run as R
from figures import CLUSTER_COLORS, INK, SHORT, configure, heatmap, save, annotation_color

CUTOFF = 2018
PERIODS = [f"pre-{CUTOFF}", f"{CUTOFF}+"]
FIRST_PLOTTED_YEAR = 2014  # 2011-2013 hold eight posts in total.


def load(source, tables):
    posts, _ = R.load_posts(source)
    dates = pd.read_csv(source, usecols=["id", "year", "era"], dtype={"id": "string"})
    posts = posts.merge(dates, on="id", how="left", validate="one_to_one")
    labels = pd.read_csv(tables / "post_clusters.csv", dtype={"id": "string"})
    if not (labels.id.to_numpy() == posts.id.to_numpy()).all():
        raise ValueError("post_clusters.csv must list the same IDs in the same order as the source.")
    posts["period"] = np.where(posts.year >= CUTOFF, PERIODS[1], PERIODS[0])
    return posts, labels


def features(posts):
    absolute = posts[R.RAW].rename(columns=dict(zip(R.RAW, R.FEATURES))).astype(float)
    logs = ["log_score", "log_comments", "log_crossposts"]
    absolute[logs] = np.log1p(absolute[logs])
    return absolute


def matched_names(main, refit):
    """Name refit clusters C1-C3 after the main centered cluster they overlap most."""
    counts = pd.crosstab(main, refit)
    rows, cols = linear_sum_assignment(-counts.to_numpy())
    return {counts.columns[c]: "C" + counts.index[r][1:] for r, c in zip(rows, cols)}


def run(source, tables, images):
    posts, labels = load(source, tables)
    absolute = features(posts)

    by_year = posts.groupby("year").agg(
        n=("id", "size"),
        zero_crosspost_share=("num_crossposts", lambda s: (s == 0).mean()),
        median_crossposts=("num_crossposts", "median"),
        median_upvote_ratio=("upvote_ratio", "median"),
    )
    R.write(by_year, tables / "year_feature_summary.csv", index=True)

    # Refit with baselines taken within each subreddit and period.
    cell = posts.subreddit + "|" + posts.period
    adjusted = absolute - absolute.groupby(cell).transform("median")
    z, _ = R.scaled(adjusted)
    model = R.fit_kmeans(z, R.REPORT_K["centered"])
    names = matched_names(labels.centered_cluster, model.labels_)
    period_labels = pd.Series(model.labels_).map(names).to_numpy()
    seed_aris = [adjusted_rand_score(model.labels_, R.fit_kmeans(z, 3, seed).labels_)
                 for seed in R.SEEDS[1:]]
    sample = R.make_samples(len(posts))[0]
    silhouette = silhouette_samples(z.iloc[sample], period_labels[sample]).mean()

    partitions = {"absolute": labels.absolute_cluster.to_numpy(),
                  "centered": labels.centered_cluster.to_numpy(),
                  "period_adjusted": period_labels}
    composition, association = [], []
    for space, part in partitions.items():
        counts = pd.crosstab(part, posts.period).reindex(columns=PERIODS)
        for cluster, row in counts.iterrows():
            for period in PERIODS:
                composition.append((space, cluster, period, row[period],
                                    row[period] / row.sum(), row[period] / counts[period].sum()))
        association.append((space, *(adjusted_mutual_info_score(posts[f], part)
                                     for f in ["period", "era", "year", "subreddit", "post_type"])))
    R.write(pd.DataFrame(composition, columns=["space", "cluster", "period", "n",
                                               "share_of_cluster", "share_of_period"]),
            tables / "period_composition.csv")
    R.write(pd.DataFrame(association, columns=["space", "period_ami", "era_ami", "year_ami",
                                               "subreddit_ami", "post_type_ami"]),
            tables / "period_association.csv")

    transition = pd.crosstab(labels.centered_cluster.rename("centered"),
                             pd.Series(period_labels, name="period_adjusted"))
    R.write(transition, tables / "period_transition.csv", index=True)

    centroids = pd.DataFrame(model.cluster_centers_, columns=R.FEATURES)
    centroids.insert(0, "cluster", [names[i] for i in range(len(centroids))])
    centroids.insert(1, "n", np.bincount(model.labels_))
    centroids = centroids.sort_values("cluster")
    raw = posts[R.RAW].groupby(period_labels).median().add_prefix("median_")
    R.write(centroids.merge(raw, left_on="cluster", right_index=True),
            tables / "period_adjusted_profiles.csv")

    # Main centered profiles, split by period, in the main centered geometry.
    centered = absolute - absolute.groupby(posts.subreddit).transform("median")
    main_z, _ = R.scaled(centered)
    split = main_z.groupby([labels.centered_cluster.to_numpy(), posts.period.to_numpy()]).mean()
    split.index.names = ["cluster", "period"]
    R.write(split, tables / "centered_profiles_by_period.csv", index=True)

    retained = {b: transition.loc[b, "C" + b[1:]] / transition.loc[b].sum() for b in transition.index}
    summary = pd.DataFrame([{
        "ari_to_centered": adjusted_rand_score(labels.centered_cluster, period_labels),
        "mean_seed_ari": np.mean(seed_aris), "min_seed_ari": min(seed_aris),
        "silhouette_732": silhouette, "n_cells": cell.nunique(),
        "smallest_cell": int(cell.value_counts().min()),
        **{f"retained_{b}": share for b, share in retained.items()},
    }])
    R.write(summary, tables / "period_sensitivity.csv")
    figure(tables, images / "task2_F5_time_check.png")
    print(summary.T.to_string())


def figure(tables, path):
    configure()
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.4), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1.12]})
    years = pd.read_csv(tables / "year_feature_summary.csv")
    years = years[years.year >= FIRST_PLOTTED_YEAR]
    for ax, column, title, fmt in [
        (axes[0, 0], "zero_crosspost_share", "(a) Share of posts with zero crossposts", PercentFormatter(1)),
        (axes[0, 1], "median_upvote_ratio", "(b) Median upvote ratio", None),
    ]:
        ax.axvspan(FIRST_PLOTTED_YEAR - .5, CUTOFF - .5, color="#f1e4d8", lw=0)
        ax.plot(years.year, years[column], color=INK, marker="o", markersize=4, lw=1.6)
        ax.set(xticks=years.year, xlim=(FIRST_PLOTTED_YEAR - .5, years.year.max() + .5), xlabel="Year posted")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y")
        ax.set_title(title)
        if fmt:
            ax.yaxis.set_major_formatter(fmt)
            ax.set_ylim(0, 1.02)
    axes[0, 0].text(CUTOFF - .7, .45, "before crossposting\nwas widely available", ha="right", va="center",
                    fontsize=8.5, color="#884721")

    comp = pd.read_csv(tables / "period_composition.csv")
    ax = axes[1, 0]
    rows = [("centered", p) for p in PERIODS] + [("period_adjusted", p) for p in PERIODS]
    names = {"centered": "Subreddit", "period_adjusted": "Subreddit × period"}
    for i, (space, period) in enumerate(rows):
        data = comp[(comp.space == space) & (comp.period == period)].sort_values("cluster")
        left = 0
        for color, (_, r) in zip(CLUSTER_COLORS["centered"], data.iterrows()):
            ax.barh(i, r.share_of_period, left=left, color=color, height=.66)
            if r.share_of_period >= .08:
                ax.text(left + r.share_of_period / 2, i, f"{r.cluster} {r.share_of_period:.0%}",
                        ha="center", va="center", fontsize=8.5, weight="bold", color=annotation_color(color))
            left += r.share_of_period
    ax.set(yticks=range(len(rows)), yticklabels=[f"{names[s]} · {p}" for s, p in rows], xlim=(0, 1),
           xlabel="Share of the period's posts")
    ax.axhline(1.5, color="white", lw=4)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("(c) Cluster mix by period under each baseline")
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(
        CLUSTER_COLORS["centered"], ["1 · Quieter", "2 · Contested", "3 · Widely shared"])],
        ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2))

    main = pd.read_csv(tables / "centered_profiles.csv", index_col="cluster")
    main = main[[f"fit_z_{f}" for f in R.FEATURES]].set_axis(R.FEATURES, axis=1)
    refit = pd.read_csv(tables / "period_adjusted_profiles.csv", index_col="cluster")[R.FEATURES]
    values = pd.concat([main, refit])
    counts = pd.concat([pd.read_csv(tables / "centered_profiles.csv", index_col="cluster").n,
                        pd.read_csv(tables / "period_adjusted_profiles.csv", index_col="cluster").n])
    ax = axes[1, 1]
    image = heatmap(ax, values.to_numpy(), np.vectorize(lambda v: f"{v:+.2f}")(values.to_numpy()),
                    cmap="BrBG", vmin=-1.75, vmax=1.75, xlabels=[label.replace(" ", "\n") for label in SHORT],
                    ylabels=[f"{c}  ({n:,})" for c, n in counts.items()])
    ax.axhline(2.5, color="white", lw=3)
    ax.set_title("(d) Profiles before and after period baselines")
    fig.colorbar(image, ax=ax, shrink=.85, label="Centroid z in own fit")
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=R.SOURCE)
    parser.add_argument("--tables", type=Path, default=R.TASK / "data/processed")
    parser.add_argument("--images", type=Path, default=R.TASK / "images")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.input.resolve(), args.tables, args.images)
