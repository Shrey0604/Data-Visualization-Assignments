"""Descriptive median contrasts on pair-specific subreddit overlap."""

from itertools import combinations

import numpy as np
import pandas as pd

METRICS = {
    "num_comments": "Comments",
    "comments_per_1000_net_score": "Comments per 1,000 net-score units",
}
MIN_CELL = 20
MIN_ERA_CELL = 10
BOOTSTRAPS = 4000
SEED = 73203


def type_summary(posts):
    rows = []
    for post_type, group in posts.groupby("post_type", sort=True):
        counts = group["subreddit"].value_counts()
        for metric in METRICS:
            values = group[metric].dropna()
            q05, q25, median, q75, q95 = values.quantile([.05, .25, .50, .75, .95])
            rows.append({
                "post_type": post_type, "metric": metric, "n": len(values),
                "q05": q05, "q25": q25, "median": median, "q75": q75, "q95": q95,
                "n_subreddits": len(counts), "largest_subreddit": counts.index[0],
                "largest_subreddit_share": counts.iloc[0] / len(group),
                "median_net_score": group["score"].median(),
            })
    return pd.DataFrame(rows)


def coverage_diagnostics(posts, coverage):
    cells = posts.groupby(["subreddit", "post_type"])
    counts = cells.agg(
        n=("id", "size"),
        n_rate=("comments_per_1000_net_score", "count"),
        median_comments=("num_comments", "median"),
        median_rate=("comments_per_1000_net_score", "median"),
        median_net_score=("score", "median"),
    ).reindex(coverage.stack().index)
    counts[["n", "n_rate"]] = counts[["n", "n_rate"]].fillna(0).astype(int)
    counts["share_of_subreddit_posts"] = counts["n"] / counts.groupby(level=0)["n"].transform("sum")
    return counts.reset_index()


def pair_cells(groups, metric, strata, type_a, type_b, minimum):
    rows = []
    blocks = []
    for stratum, cells in groups:
        a = cells.get(type_a, np.array([]))
        b = cells.get(type_b, np.array([]))
        if min(len(a), len(b)) < minimum:
            continue
        median_a, median_b = np.median(a), np.median(b)
        rows.append({
            "metric": metric, "type_a": type_a, "type_b": type_b,
            **dict(zip(strata, stratum)),
            "n_a": len(a), "n_b": len(b),
            "median_a": median_a, "median_b": median_b,
            "delta_a_minus_b": median_a - median_b,
            "raw_weight": len(a) * len(b) / (len(a) + len(b)),
        })
        blocks.append((a, b))
    return pd.DataFrame(rows), blocks


def index_cells(posts, metric, strata):
    """Index finite observations by stratum and post type, with stable ordering."""
    groups = {}
    eligible = posts.dropna(subset=[metric])
    for key, cell in eligible.groupby([*strata, "post_type"], sort=True):
        *stratum, post_type = key
        groups.setdefault(tuple(stratum), {})[post_type] = cell[metric].to_numpy()
    return list(groups.items())


def bootstrap_medians(values, rng):
    draws = np.empty(BOOTSTRAPS)
    # Bound peak memory for larger cells.
    for start in range(0, BOOTSTRAPS, 250):
        batch = draws[start:start + 250]
        indices = rng.integers(0, len(values), size=(len(batch), len(values)))
        batch[:] = np.median(values[indices], axis=1)
    return draws


def weighted_delta(cells):
    if cells.empty:
        return np.nan
    return float(np.average(cells["delta_a_minus_b"], weights=cells["raw_weight"]))


def sensitivity_rows(metric, type_a, type_b, primary, groups, era_groups):
    def row(check, cells, estimate, **details):
        return {
            "metric": metric, "type_a": type_a, "type_b": type_b, "check": check,
            "n_strata": len(cells),
            "n_subreddits": cells["subreddit"].nunique() if len(cells) else 0,
            "n_a": cells["n_a"].sum() if len(cells) else 0,
            "n_b": cells["n_b"].sum() if len(cells) else 0,
            "estimate": estimate, **details,
        }

    if not primary.empty:
        gaps = primary["delta_a_minus_b"]
        yield row("equal_subreddit_weights", primary, gaps.mean())
        if len(primary) > 1:
            for index, subreddit in primary["subreddit"].items():
                retained = primary.drop(index)
                yield row("leave_one_subreddit_out", retained, weighted_delta(retained),
                          omitted_subreddit=subreddit)
        else:
            yield row("leave_one_subreddit_out", primary.iloc[:0], np.nan)
    else:
        yield row("equal_subreddit_weights", primary, np.nan)
        yield row("leave_one_subreddit_out", primary, np.nan)
    for minimum in (10, 50):
        cells, _ = pair_cells(groups, metric, ["subreddit"], type_a, type_b, minimum)
        yield row(f"min_{minimum}_per_type", cells, weighted_delta(cells))
    strata = ["subreddit", "era"]
    cells, blocks = pair_cells(era_groups, metric, strata, type_a, type_b, MIN_ERA_CELL)
    era_estimate = np.nan
    if blocks:
        # Use exactly the same posts for the era-stratified and subreddit-only
        # variants, so support changes can be distinguished from stratification.
        overlap = {}
        for subreddit, (a, b) in zip(cells["subreddit"], blocks):
            grouped_a, grouped_b = overlap.setdefault(subreddit, ([], []))
            grouped_a.append(a)
            grouped_b.append(b)
        same_posts = [
            ((subreddit,), {type_a: np.concatenate(a), type_b: np.concatenate(b)})
            for subreddit, (a, b) in overlap.items()
        ]
        region_cells, _ = pair_cells(same_posts, metric, ["subreddit"], type_a, type_b, 1)
        era_estimate = weighted_delta(region_cells)
    yield row("same_era_overlap_min_10", cells, weighted_delta(cells))
    yield row("same_posts_subreddit_only", cells, era_estimate,
              n_strata=cells["subreddit"].nunique() if len(cells) else 0)


def compare(posts, types):
    rng = np.random.default_rng(SEED)
    summaries, local, sensitivity = [], [], []
    for metric in METRICS:
        groups = index_cells(posts, metric, ["subreddit"])
        era_groups = index_cells(posts, metric, ["subreddit", "era"])
        medians = posts.groupby("post_type")[metric].median()
        for type_a, type_b in combinations(types, 2):
            cells, blocks = pair_cells(groups, metric, ["subreddit"], type_a, type_b, MIN_CELL)
            summary = {
                "metric": metric, "type_a": type_a, "type_b": type_b,
                "n_subreddits": len(cells), "n_a": 0, "n_b": 0,
                "all_posts_pooled_delta": medians[type_a] - medians[type_b],
                "overlap_pooled_delta": np.nan, "within_delta": np.nan,
                "ci_low": np.nan, "ci_high": np.nan,
                "positive_subreddits": 0, "negative_subreddits": 0, "tied_subreddits": 0,
                "largest_weight_subreddit": "", "largest_weight_share": np.nan,
                "effective_subreddits": np.nan,
            }
            if blocks:
                cells["weight_share"] = cells["raw_weight"] / cells["raw_weight"].sum()
                weights = cells["weight_share"].to_numpy()
                draws = np.zeros(BOOTSTRAPS)
                for weight, (a, b) in zip(weights, blocks):
                    draws += weight * (bootstrap_medians(a, rng) - bootstrap_medians(b, rng))
                low, high = np.quantile(draws, [.025, .975])
                all_a, all_b = zip(*blocks)
                gaps = cells["delta_a_minus_b"]
                summary.update(
                    n_a=int(cells["n_a"].sum()), n_b=int(cells["n_b"].sum()),
                    overlap_pooled_delta=np.median(np.concatenate(all_a)) - np.median(np.concatenate(all_b)),
                    within_delta=weighted_delta(cells), ci_low=low, ci_high=high,
                    positive_subreddits=int((gaps > 0).sum()),
                    negative_subreddits=int((gaps < 0).sum()),
                    tied_subreddits=int((gaps == 0).sum()),
                    largest_weight_subreddit=cells.loc[weights.argmax(), "subreddit"],
                    largest_weight_share=weights.max(),
                    effective_subreddits=1 / np.sum(weights**2),
                )
                local.append(cells)
            summaries.append(summary)
            sensitivity.extend(sensitivity_rows(metric, type_a, type_b, cells, groups, era_groups))
    local_columns = [
        "metric", "type_a", "type_b", "subreddit", "n_a", "n_b", "median_a", "median_b",
        "delta_a_minus_b", "raw_weight", "weight_share",
    ]
    local_table = pd.concat(local, ignore_index=True) if local else pd.DataFrame(columns=local_columns)
    return pd.DataFrame(summaries), local_table, pd.DataFrame(sensitivity)
