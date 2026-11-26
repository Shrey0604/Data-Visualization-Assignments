"""Render report figures and selected appendix diagnostics from saved tables."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

SPACES = ["absolute", "centered"]
SPACE_NAMES = ["Absolute engagement", "Subreddit-relative engagement"]
SPACE_COLORS = ["#136971", "#a34f2d"]
CLUSTER_COLORS = {"absolute": ["#006c80", "#b75424", "#7353a3"],
                  "centered": ["#19703f", "#ad4164", "#344c8d"]}
TYPE_COLORS = {"link": "#336b91", "image": "#a65423", "text": "#42744b", "video": "#8b6092"}
FEATURES = ["log_score", "log_comments", "upvote_ratio", "log_crossposts"]
SHORT = ["Log score", "Log comments", "Upvote ratio", "Log crossposts"]
INK = "#1b2a38"


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#e4e8eb", "axes.edgecolor": "#9aa8b2", "axes.axisbelow": True,
        "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    })


def save(fig, path):
    fig.savefig(path, dpi=210, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def annotation_color(background):
    rgb = np.array(to_rgb(background))
    linear_rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = linear_rgb @ [.2126, .7152, .0722]
    return "white" if luminance < .179 else "black"


def heatmap(ax, values, annotations, *, cmap, vmin, vmax, xlabels, ylabels):
    render = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), value in np.ndenumerate(np.asarray(values)):
        color = annotation_color(render.cmap(render.norm(value)))
        ax.text(j, i, annotations[i, j], ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return render


def feature_figure(tables, path):
    fig, (corr_ax, var_ax) = plt.subplots(1, 2, figsize=(11.7, 4.3), layout="constrained",
                                        gridspec_kw={"width_ratios": [1, 1.12]})
    corr = pd.read_csv(tables / "absolute_spearman.csv", index_col=0).loc[FEATURES, FEATURES]
    values = corr.to_numpy()
    annot = np.array([[f"{value:.2f}" if i > j else "" for j, value in enumerate(row)]
                      for i, row in enumerate(values)])
    values = np.where(np.tril(np.ones(values.shape), -1), values, np.nan)
    corr_heat = heatmap(corr_ax, values[1:, :-1], annot[1:, :-1], cmap="RdBu_r", vmin=-1, vmax=1,
                        xlabels=SHORT[:-1], ylabels=SHORT[1:])
    corr_ax.tick_params(axis="x", labelrotation=28)
    corr_ax.set_title("(a) How much do features overlap?", pad=12)
    fig.colorbar(corr_heat, ax=corr_ax, fraction=.06, pad=.03, label="Spearman ρ")

    variance = pd.read_csv(tables / "community_variance.csv").pivot(
        index="feature", columns="space", values="between_subreddit_variance_share").loc[FEATURES]
    for offset, space, label, color in zip([-.16, .16], SPACES, ["Absolute", "Centered"], SPACE_COLORS):
        bars = var_ax.barh(np.arange(4) + offset, variance[space], height=.28, color=color, label=label)
        var_ax.bar_label(bars, labels=[f"{v:.1%}" for v in variance[space]], padding=4, fontsize=9)
    var_ax.set(yticks=np.arange(4), yticklabels=SHORT, xlim=(0, 1),
               xlabel="Share of variance between subreddit means")
    var_ax.invert_yaxis()
    var_ax.xaxis.set_major_formatter(PercentFormatter(1))
    var_ax.grid(axis="x")
    var_ax.legend(loc="lower right", frameon=False)
    var_ax.set_title("(b) How much variation is between subreddits?", pad=12)
    save(fig, path)


def model_figure(tables, path):
    fig = plt.figure(figsize=(11.9, 7.1), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[.85, 1.26], hspace=.09)
    axes = top.subplots(1, 3)
    top.suptitle("(a) Choosing k using separation, size and seed stability", x=.02, ha="left",
                 fontsize=12, weight="bold")
    for space, label, color in zip(SPACES, SPACE_NAMES, SPACE_COLORS):
        table = pd.read_csv(tables / f"{space}_k_validation.csv")
        silhouettes = table.filter(regex=r"^silhouette_")
        values = [silhouettes.iloc[:, 0], table.min_share, table.mean_seed_ari]
        for ax, y in zip(axes, values):
            ax.plot(table.k, y, color=color, marker="o", markersize=4, label=label)
            ax.scatter(table.k[table.selected], y[table.selected], s=94, facecolor="none",
                       edgecolor=color, linewidth=1.4, zorder=4)
            ax.set(xticks=table.k, xlabel="Number of clusters (k)")
            ax.grid(axis="y")
        axes[0].fill_between(table.k, silhouettes.min(axis=1), silhouettes.max(axis=1), color=color,
                             alpha=.14, linewidth=0)
        axes[2].fill_between(table.k, table.min_seed_ari, table.mean_seed_ari, color=color,
                             alpha=.14, linewidth=0)
    for ax, title in zip(axes, ["Sample silhouette", "Smallest cluster", "Seed ARI to seed 0"]):
        ax.set_title(title, fontsize=10)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc="best", frameon=False, fontsize=8)

    for ax, space, name, letter in zip(bottom.subplots(1, 2), SPACES, SPACE_NAMES, "bc"):
        p = pd.read_csv(tables / f"{space}_pca_scores.csv")
        variance = pd.read_csv(tables / f"{space}_pca_components.csv").variance_share
        rng = np.random.default_rng(732)
        p = p.iloc[rng.permutation(len(p))]
        labels = sorted(p.cluster.unique())
        colors = dict(zip(labels, CLUSTER_COLORS[space]))
        ax.scatter(p.pc1, p.pc2, s=4, alpha=.18, edgecolors="none", c=p.cluster.map(colors))
        for label, (x, y) in p.groupby("cluster")[["pc1", "pc2"]].mean().iterrows():
            ax.annotate(label, (x, y), ha="center", va="center", weight="bold",
                        bbox=dict(boxstyle="round,pad=.22", fc="white", ec=colors[label], lw=1.3))
        ax.set(xlabel=f"PC1 ({variance.iloc[0]:.1%} variance)", ylabel=f"PC2 ({variance.iloc[1]:.1%} variance)")
        ax.set_title(f"({letter}) {name} in two components")
        ax.grid(alpha=.6)
    save(fig, path)


def composition_figure(tables, path):
    fig = plt.figure(figsize=(11.9, 6.0), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.45, 1], wspace=.10)
    association = pd.read_csv(tables / "composition_association.csv").pivot(
        index="field", columns="space", values="adjusted_mutual_information")
    left.suptitle("(a) How concentrated are subreddit assignments?", x=.02, ha="left",
                  fontsize=12, weight="bold")
    ax_left = left.subplots(1, 2, sharey=True)
    for ax, space, title in zip(ax_left, SPACES, ["Absolute", "Centered"]):
        data = pd.read_csv(tables / f"{space}_subreddit_composition.csv")
        shares = data.pivot(index="subreddit", columns="cluster", values="share_of_category")
        if space == "absolute":
            corpus = data.groupby("cluster").n.sum() / data.n.sum()
            # Fix the shown communities before comparing the centered solution.
            shown = (shares - corpus).abs().sum(axis=1).nlargest(10).index
        shares = shares.loc[shown]
        image = heatmap(ax, shares.to_numpy(), np.vectorize(lambda x: f"{x:.0%}")(shares), cmap="Blues",
                        vmin=0, vmax=1, xlabels=shares.columns, ylabels=shares.index)
        ax.set_title(f"{title} · AMI {association.loc['subreddit', space]:.3f}", fontsize=10)
        ax.set_xlabel("Share of a subreddit's posts")
    left.colorbar(image, ax=list(ax_left), orientation="horizontal", shrink=.62, pad=.06, format=PercentFormatter(1))

    right.suptitle("(b) What content types make up each cluster?", x=.02, ha="left",
                   fontsize=12, weight="bold")
    type_axes = right.subplots(2, 1, sharex=True)
    for ax, space, title in zip(type_axes, SPACES, ["Absolute", "Centered"]):
        data = pd.read_csv(tables / f"{space}_post_type_composition.csv")
        shares = data.pivot(index="cluster", columns="post_type", values="share_of_cluster")
        colors = {kind: color for kind, color in TYPE_COLORS.items() if kind in shares}
        extra_colors = plt.get_cmap("tab20").colors
        for i, kind in enumerate(shares.columns.difference(TYPE_COLORS)):
            colors[kind] = extra_colors[i % len(extra_colors)]
        corpus = data.groupby("post_type").n.sum() / data.n.sum()
        shares.loc["Corpus"] = corpus
        base = np.zeros(len(shares))
        for post_type, color in colors.items():
            widths = shares[post_type].to_numpy()
            ax.barh(shares.index, widths, left=base, color=color, height=.68)
            text_color = annotation_color(color)
            for i, (start, width) in enumerate(zip(base, widths)):
                if width >= .095:
                    ax.text(start + width / 2, i, f"{width:.0%}", ha="center", va="center",
                            color=text_color, fontsize=8, weight="bold")
            base += widths
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f"{title} · AMI {association.loc['post_type', space]:.3f}", fontsize=10)
    type_axes[0].legend(handles=[Patch(color=c, label=k.title()) for k, c in colors.items()],
                        ncol=min(4, len(colors)), frameon=False, loc="lower center",
                        bbox_to_anchor=(.5, -.30), fontsize=8)
    type_axes[1].set_xlabel("Share of posts within cluster")
    save(fig, path)


def comparison_figure(tables, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 6.9), layout="constrained",
                             gridspec_kw={"height_ratios": [1.2, .95]})
    profiles = pd.concat([pd.read_csv(tables / f"{s}_profiles.csv", index_col="cluster") for s in SPACES])
    label = [f"{idx}  ({count:,})" for idx, count in profiles.n.items()]
    raw_columns = ["median_score", "median_num_comments", "median_upvote_ratio", "median_num_crossposts"]
    native = profiles[raw_columns].to_numpy()
    annot = np.array([[f"{value:,.1f}".removesuffix(".0") if j < 2 else f"{value:g}"
                       for j, value in enumerate(row)] for row in native])
    same_axes = [profiles[[f"{s}_z_{f}" for f in FEATURES]].to_numpy() for s in SPACES]
    color_max = max(1.5, np.ceil(max(np.abs(v).max() for v in same_axes) * 2) / 2)
    for ax, values, texts, title in zip(
        axes[0], same_axes, [annot, np.vectorize(lambda v: f"{v:+.2f}")(same_axes[1])],
        ["(a) Raw medians across both partitions", "(b) Local deviations across both partitions"],
    ):
        image = heatmap(ax, values, texts, cmap="BrBG", vmin=-color_max, vmax=color_max,
                        xlabels=SHORT, ylabels=label)
        ax.axhline(sum(profiles.index.str.startswith("A")) - .5, c="white", lw=3)
        ax.set_title(title)
    axes[0, 0].set_xticklabels(["Score", "Comments", "Upvote ratio", "Crossposts"])
    fig.colorbar(image, ax=list(axes[0]), shrink=.84, label="Mean z in indicated geometry")

    counts = pd.read_csv(tables / "transition_counts.csv", index_col=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    annot = np.array([[f"{n:,}\n{p:.1%}" for n, p in zip(nrow, prow)]
                      for nrow, prow in zip(counts.to_numpy(), shares.to_numpy())])
    ax = axes[1, 0]
    heatmap(ax, shares.to_numpy(), annot, cmap="Purples", vmin=0, vmax=1,
            xlabels=counts.columns, ylabels=counts.index)
    ax.set_title("(c) Where do the same posts go?")
    ax.set(xlabel="Centered partition", ylabel="Absolute partition")

    cross = pd.read_csv(tables / "cross_space_silhouette.csv")
    seed0 = cross.sample_seed.iloc[0]
    cross = cross[cross.sample_seed == seed0].pivot(index="geometry", columns="partition", values="silhouette")
    ax = axes[1, 1]
    for offset, space, label, color in zip([-.17, .17], SPACES, ["Absolute labels", "Centered labels"], SPACE_COLORS):
        vals = cross.loc[SPACES, space]
        bars = ax.barh(np.arange(2) + offset, vals, height=.29, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3, fontsize=8)
    ax.set(yticks=[0, 1], yticklabels=["Absolute space", "Centered space"],
           xlim=(min(-.08, cross.min().min() - .08), max(.36, cross.max().max() + .06)),
           xlabel="Sample silhouette")
    ax.invert_yaxis()
    ax.axvline(0, color="#9aa8b2", lw=1)
    ax.grid(axis="x")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.29), ncol=2)
    ax.set_title("(d) How does each partition score in each space?")
    save(fig, path)


def appendix_figures(tables, path):
    df = pd.read_csv(tables / "feature_ecdf.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11.7, 2.9), layout="constrained", sharey=True)
    for ax, feature, title in zip(axes, FEATURES, SHORT):
        data = df[df.feature == feature]
        ax.step(data.value, data.cumulative_share, where="post", color=SPACE_COLORS[0], lw=1.7)
        ax.set(xlabel=title, ylim=(0, 1.02))
        ax.grid(axis="y")
    axes[0].set_ylabel("Cumulative share of posts")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, path / "task2_A1_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained", sharey=True)
    bins = np.arange(-1, 1.001, .035)
    for ax, space, name in zip(axes, SPACES, SPACE_NAMES):
        s = pd.read_csv(tables / f"{space}_selected_silhouette.csv")
        for (label, rows), color in zip(s.groupby("cluster"), CLUSTER_COLORS[space]):
            neg = (rows.silhouette < 0).mean()
            ax.hist(rows.silhouette, bins=bins, weights=np.full(len(rows), 1 / len(rows)),
                    histtype="step", color=color, lw=1.8, label=f"{label} · {neg:.1%} below 0")
        ax.set(xlim=(-.65, .8), xlabel="Sample silhouette for a post")
        ax.axvline(0, color="#9aa8b2", ls="--", lw=1)
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Share of sampled cluster")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, path / "task2_A2_silhouette_distributions.png")

    fig, ax = plt.subplots(figsize=(8.5, 2.75), layout="constrained")
    s = pd.read_csv(tables / "representation_sensitivity.csv")
    labels = ["Absolute · omit crossposts", "Centered · omit crossposts", "Centered · mean baseline"]
    bars = ax.barh(labels, s.ari_to_main, color=[SPACE_COLORS[0], *[SPACE_COLORS[1]]*2], height=.6)
    ax.bar_label(bars, labels=[f"{val:.3f}" for val in s.ari_to_main], padding=5)
    ax.set(xlim=(0, 1.05), xlabel="ARI to main partition in same representation")
    ax.grid(axis="x")
    ax.invert_yaxis()
    save(fig, path / "task2_A3_sensitivity.png")


def make_figures(tables, images):
    configure()
    images.mkdir(parents=True, exist_ok=True)
    feature_figure(tables, images / "task2_F1_feature_evidence.png")
    model_figure(tables, images / "task2_F2_model_and_pca.png")
    composition_figure(tables, images / "task2_F3_composition.png")
    comparison_figure(tables, images / "task2_F4_profiles_and_changes.png")
    appendix_figures(tables, images)


if __name__ == "__main__":
    task = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=task / "data/processed")
    parser.add_argument("--images", type=Path, default=task.parent / "images/task2")
    args = parser.parse_args()
    make_figures(args.tables, args.images)
