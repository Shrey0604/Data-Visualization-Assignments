"""Reproduce the two post-level clustering iterations and their report assets."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")

from figures import make_figures

TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parents[1]
SOURCE = REPO / "Assignment_1/data/processed/reddit_top_posts_clean.csv"
COUNTS = ["score", "num_comments", "num_crossposts"]
RAW = ["score", "num_comments", "upvote_ratio", "num_crossposts"]
FEATURES = ["log_score", "log_comments", "upvote_ratio", "log_crossposts"]
META = ["id", "subreddit", "post_type"]
K_RANGE = range(2, 7)
SEEDS = range(10)
N_INIT = 10
SILHOUETTE_N = 6000
SILHOUETTE_SEEDS = [732, 733, 734]
# Compare the same level of detail in both representations. See the feedback log.
REPORT_K = {"absolute": 3, "centered": 3}
PREFIX = {"absolute": "A", "centered": "B"}


def write(table, path, *, index=False):
    table.to_csv(path, index=index, float_format="%.10g")


def load_posts(source):
    header = pd.read_csv(source, nrows=0).columns.tolist()
    missing = sorted(set(META + RAW) - set(header))
    if missing:
        raise ValueError(f"Missing required columns in {source}: {missing}")
    posts = pd.read_csv(source, usecols=META + RAW, dtype={col: "string" for col in META})
    if not posts[META].notna().all().all() or posts.id.duplicated().any():
        raise ValueError("Post IDs must be unique and all join/context fields must be present.")
    if not np.isfinite(posts[RAW].to_numpy(dtype=float)).all():
        raise ValueError("Engagement features must contain only finite numeric values.")
    if (posts[COUNTS] < 0).any().any() or not posts.upvote_ratio.between(0, 1).all():
        raise ValueError("Counts must be nonnegative and upvote ratios must fall in [0, 1].")
    if len(posts) <= max(K_RANGE):
        raise ValueError("Too few posts for the configured k grid.")
    return posts.sort_values("id").reset_index(drop=True), header


def make_samples(n):
    return [
        np.sort(np.random.default_rng(seed).choice(n, min(n, SILHOUETTE_N), replace=False))
        for seed in SILHOUETTE_SEEDS
    ]


def scaled(features):
    scaler = StandardScaler().fit(features)
    if (scaler.var_ == 0).any():
        raise ValueError("A model feature is constant and cannot be standardized.")
    return pd.DataFrame(scaler.transform(features), columns=features.columns), scaler


def fit_kmeans(z, k, seed=0):
    model = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed, algorithm="lloyd").fit(z)
    if len(np.unique(model.labels_)) != k:
        raise ValueError(f"K-means at k={k} did not find {k} distinct clusters.")
    return model


def assess_models(z, samples, space, output):
    validation, stability, candidates = [], [], []
    for k in K_RANGE:
        model = fit_kmeans(z, k)
        order = np.argsort(model.cluster_centers_[:, FEATURES.index("log_comments")])
        labels = np.empty(k, dtype=object)
        labels[order] = [f"{PREFIX[space]}{i}" for i in range(1, k + 1)]
        sizes = np.bincount(model.labels_)[order]
        silhouettes = [silhouette_samples(z.iloc[ix], model.labels_[ix]) for ix in samples]
        aris = []
        for seed in SEEDS[1:]:
            rerun = fit_kmeans(z, k, seed)
            ari = adjusted_rand_score(model.labels_, rerun.labels_)
            aris.append(ari)
            stability.append((space, k, seed, ari, rerun.inertia_))
        validation.append(
            (space, k, " ".join(map(str, sizes)), sizes.min() / len(z), model.inertia_,
             *(v.mean() for v in silhouettes), np.mean(aris), min(aris), k == REPORT_K[space])
        )
        for number, idx in enumerate(order):
            candidates.append((space, k, labels[idx], sizes[number], *model.cluster_centers_[idx]))
        if k == REPORT_K[space]:
            selected = labels[model.labels_]
            sample_details = pd.DataFrame({
                "row": samples[0], "cluster": selected[samples[0]], "silhouette": silhouettes[0],
            })
    write(pd.DataFrame(validation, columns=[
        "space", "k", "sizes_in_label_order", "min_share", "inertia",
        *(f"silhouette_{seed}" for seed in SILHOUETTE_SEEDS), "mean_seed_ari",
        "min_seed_ari", "selected",
    ]), output / f"{space}_k_validation.csv")
    write(pd.DataFrame(stability, columns=["space", "k", "seed", "ari_to_seed_0", "inertia"]),
          output / f"{space}_seed_stability.csv")
    write(pd.DataFrame(candidates, columns=["space", "k", "cluster", "n", *FEATURES]),
          output / f"{space}_candidate_centroids.csv")
    return selected, sample_details


def community_eta_squared(features, communities):
    means = features.groupby(communities).transform("mean")
    total = ((features - features.mean()) ** 2).sum()
    return ((means - features.mean()) ** 2).sum() / total


def composition(posts, labels, space, output):
    rows = []
    for field in ["subreddit", "post_type"]:
        counts = pd.crosstab(posts[field], labels, colnames=["cluster"])
        long = counts.stack().rename("n").reset_index()
        long["share_of_category"] = long["n"] / long[field].map(counts.sum(axis=1))
        long["share_of_cluster"] = long["n"] / long.cluster.map(counts.sum())
        write(long, output / f"{space}_{field}_composition.csv")
        ami = adjusted_mutual_info_score(posts[field], labels)
        rows.append((space, field, ami))
    return rows


def project(z, labels, ids, output, space):
    pca = PCA(n_components=z.shape[1], svd_solver="full").fit(z)
    coords = pca.transform(z)
    write(pd.DataFrame({
        "id": ids, "cluster": labels, "pc1": coords[:, 0], "pc2": coords[:, 1],
    }), output / f"{space}_pca_scores.csv")
    components = pd.DataFrame(pca.components_, columns=z.columns)
    components.insert(0, "variance_share", pca.explained_variance_ratio_)
    components.insert(0, "pc", np.arange(1, len(components) + 1))
    write(components, output / f"{space}_pca_components.csv")


def compare_partitions(features, labels, z, samples, posts, output):
    absolute, centered = labels["absolute"], labels["centered"]
    counts = pd.crosstab(absolute, centered, rownames=["absolute"], colnames=["centered"])
    write(counts, output / "transition_counts.csv", index=True)
    row_ind, col_ind = linear_sum_assignment(-counts.to_numpy())
    matched = counts.to_numpy()[row_ind, col_ind].sum()
    write(pd.DataFrame({
        "absolute": counts.index[row_ind], "centered": counts.columns[col_ind],
        "n_matched": counts.to_numpy()[row_ind, col_ind],
    }), output / "transition_match.csv")
    cross_silhouette = []
    for partition, partition_labels in labels.items():
        for geometry, matrix in z.items():
            for seed, idx in zip(SILHOUETTE_SEEDS, samples):
                score = silhouette_samples(matrix.iloc[idx], partition_labels[idx]).mean()
                cross_silhouette.append((partition, geometry, seed, score))
    write(pd.DataFrame(cross_silhouette, columns=["partition", "geometry", "sample_seed", "silhouette"]),
          output / "cross_space_silhouette.csv")
    # Ablations use the main k and reference seed. The mean version redefines all local baselines.
    centered_mean = features["absolute"] - features["absolute"].groupby(posts.subreddit).transform("mean")
    sensitivities = [
        ("absolute", "omit_crossposts", features["absolute"].drop(columns="log_crossposts")),
        ("centered", "omit_crossposts", features["centered"].drop(columns="log_crossposts")),
        ("centered", "mean_baseline", centered_mean),
    ]
    rows = []
    for space, check, matrix in sensitivities:
        check_z, _ = scaled(matrix)
        check_labels = fit_kmeans(check_z, REPORT_K[space]).labels_
        rows.append((
            space, check, adjusted_rand_score(labels[space], check_labels),
            adjusted_mutual_info_score(posts.subreddit, check_labels),
            adjusted_mutual_info_score(posts.post_type, check_labels),
        ))
    write(pd.DataFrame(rows, columns=["space", "check", "ari_to_main", "subreddit_ami", "post_type_ami"]),
          output / "representation_sensitivity.csv")
    return {"cross_iteration_ari": adjusted_rand_score(absolute, centered),
            "best_one_to_one_match_n": int(matched), "best_one_to_one_match_share": matched / len(posts)}


def run(source, output, images):
    posts, header = load_posts(source)
    output.mkdir(parents=True, exist_ok=True)
    absolute = posts[RAW].rename(columns=dict(zip(RAW, FEATURES))).astype(float)
    log_cols = ["log_score", "log_comments", "log_crossposts"]
    absolute[log_cols] = np.log1p(absolute[log_cols])
    baselines = absolute.groupby(posts.subreddit).median()
    write(baselines, output / "subreddit_feature_medians.csv", index=True)
    centered = absolute - absolute.groupby(posts.subreddit).transform("median")
    features = {"absolute": absolute, "centered": centered}
    samples = make_samples(len(posts))
    write(pd.concat([posts.loc[idx, ["id"]].assign(sample_seed=seed)
                     for seed, idx in zip(SILHOUETTE_SEEDS, samples)]),
          output / "silhouette_sample_ids.csv")
    labels = {}
    scaled_features = {space: scaled(matrix) for space, matrix in features.items()}
    z = {space: matrix for space, (matrix, _) in scaled_features.items()}
    associations, scaling, separation = [], [], []
    comparison = posts[META].copy()
    common = pd.concat([absolute.add_prefix("abs_"), centered.add_prefix("rel_")], axis=1)
    common_z = pd.concat([matrix.add_prefix(f"{space}_z_") for space, matrix in z.items()], axis=1)
    for space, matrix in features.items():
        _, scaler = scaled_features[space]
        scaling.extend(zip([space] * len(FEATURES), FEATURES, scaler.mean_, scaler.scale_))
        eta2 = community_eta_squared(matrix, posts.subreddit)
        separation.extend((space, col, eta2[col]) for col in FEATURES)
        write(matrix.corr(method="spearman"), output / f"{space}_spearman.csv", index=True)
        write(pd.concat([posts[["id"]], matrix.add_prefix("value_"), z[space].add_prefix("z_")], axis=1),
              output / f"{space}_features.csv")
        labels[space], details = assess_models(z[space], samples, space, output)
        details.insert(0, "id", posts.id.iloc[details.pop("row")].to_numpy())
        write(details, output / f"{space}_selected_silhouette.csv")
        comparison[f"{space}_cluster"] = labels[space]
        associations.extend(composition(posts, labels[space], space, output))
        project(z[space], labels[space], posts.id, output, space)
        counts = pd.Series(labels[space]).value_counts().sort_index().rename("n")
        raw = posts[RAW].groupby(labels[space])
        fit_means = z[space].groupby(labels[space]).mean().add_prefix("fit_z_")
        profile = pd.concat([
            counts, (counts / len(posts)).rename("share"),
            raw.median().add_prefix("median_"),
            raw.quantile(.25).add_prefix("q25_"),
            raw.quantile(.75).add_prefix("q75_"),
            common.groupby(labels[space]).median(), fit_means,
            common_z.groupby(labels[space]).mean(),
        ], axis=1)
        write(profile.rename_axis("cluster"), output / f"{space}_profiles.csv", index=True)
    write(comparison, output / "post_clusters.csv")
    write(pd.DataFrame(scaling, columns=["space", "feature", "mean", "sd"]),
          output / "scaler_parameters.csv")
    write(pd.DataFrame(separation, columns=["space", "feature", "between_subreddit_variance_share"]),
          output / "community_variance.csv")
    write(pd.DataFrame(associations, columns=["space", "field", "adjusted_mutual_information"]),
          output / "composition_association.csv")
    quantiles = posts[RAW].quantile([0, .01, .25, .50, .75, .99, 1])
    write(quantiles.rename_axis("quantile"), output / "input_quantiles.csv", index=True)
    ecdfs = []
    for feature in FEATURES:
        counts = absolute[feature].value_counts().sort_index()
        ecdfs.append(pd.DataFrame({"feature": feature, "value": counts.index,
                                   "cumulative_share": counts.cumsum().to_numpy() / len(posts)}))
    write(pd.concat(ecdfs), output / "feature_ecdf.csv")
    summary = compare_partitions(features, labels, z, samples, posts, output)
    summary.update({
        "source": SOURCE.relative_to(REPO).as_posix() if source == SOURCE else str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n_posts": len(posts), "n_subreddits": int(posts.subreddit.nunique()),
        "post_type_counts": {str(k): int(v) for k, v in posts.post_type.value_counts().items()},
        "zero_counts": {k: int((posts[k] == 0).sum()) for k in COUNTS},
        "source_columns": header,
        "report_k": REPORT_K, "n_init": N_INIT, "fit_seeds": list(SEEDS),
        "silhouette_sample_seeds": SILHOUETTE_SEEDS, "silhouette_sample_n": len(samples[0]),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    })
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    make_figures(output, images)
    print(f"Clustered {len(posts):,} posts. Tables: {output}. Figures: {images}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--tables", type=Path, default=TASK / "data/processed")
    parser.add_argument("--images", type=Path, default=TASK.parent / "images/task2")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.input.resolve(), args.tables, args.images)
