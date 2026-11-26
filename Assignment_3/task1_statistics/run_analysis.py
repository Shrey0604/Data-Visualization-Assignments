"""Build Person 1's tables, input audit and figures from the canonical A1 CSV."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform

import matplotlib
import numpy as np
import pandas as pd

from contrasts import BOOTSTRAPS, MIN_CELL, SEED, compare, coverage_diagnostics, type_summary
from figures import plot_coverage, plot_local, plot_pooled, plot_summary

TASK = Path(__file__).resolve().parent
A3 = TASK.parent
INPUT_REL = Path("Assignment_1/data/processed/reddit_top_posts_clean.csv")
REQUIRED = ["id", "subreddit", "post_type", "score", "num_comments", "era"]
KEY_FIELDS = ["id", "subreddit", "post_type", "era"]
RATE = "comments_per_1000_net_score"


def audit_input(path):
    if not path.is_file():
        raise FileNotFoundError(f"Canonical A1 CSV is missing: {path}")
    posts = pd.read_csv(path, dtype=dict.fromkeys(KEY_FIELDS, "string"), keep_default_na=False)
    missing = set(REQUIRED).difference(posts)
    if missing or posts.empty:
        raise ValueError(f"Input must have rows and all required columns. Missing columns: {sorted(missing)}")

    schema = []
    for column, values in posts.items():
        blank = values.isna()
        if pd.api.types.is_string_dtype(values):
            blank |= values.str.fullmatch(r"\s*", na=False)
        schema.append({
            "column": column, "read_dtype": str(values.dtype), "blank_or_missing": int(blank.sum()),
            "distinct_nonblank_values": values[~blank].nunique(), "task1_required": column in REQUIRED,
        })
    schema = pd.DataFrame(schema)

    for field in KEY_FIELDS:
        values = posts[field]
        if values.isna().any() or values.str.strip().eq("").any() or values.ne(values.str.strip()).any():
            raise ValueError(f"{field} has blank or whitespace-padded values. Repair the source before analysis.")
    duplicates = int(posts["id"].duplicated().sum())
    if duplicates:
        raise ValueError(f"Expected a unique id per post. Found {duplicates} duplicate rows by id.")

    for field in ("score", "num_comments"):
        numbers = pd.to_numeric(posts[field], errors="coerce")
        if not np.isfinite(numbers).all() or numbers.mod(1).ne(0).any():
            raise ValueError(f"{field} must contain finite whole numbers. Repair the source before analysis.")
        posts[field] = numbers
    if posts["num_comments"].lt(0).any():
        raise ValueError("num_comments must be nonnegative.")

    positive_score = posts["score"].gt(0)
    posts[RATE] = 1000.0 * posts["num_comments"] / posts["score"].where(positive_score)
    legacy_diagnostic = "Legacy cpi column unavailable."
    if "cpi" in posts:
        a1_expected = posts["num_comments"] / posts["score"].clip(lower=1)
        legacy = pd.to_numeric(posts["cpi"], errors="coerce")
        matches = np.isclose(legacy, a1_expected, rtol=1e-10, atol=1e-14).sum()
        legacy_diagnostic = (
            f"A1 cpi agrees with its clipped-denominator formula for {matches:,}/{len(posts):,} rows. "
            "On positive-score rows, the A3 rate is 1,000 times the unscaled A1 formula."
        )

    if "created_dt" in posts:
        timestamps = pd.to_datetime(posts["created_dt"], errors="coerce", format="ISO8601", utc=True)
        dates = f"{timestamps.min()} through {timestamps.max()} ({timestamps.isna().sum():,} invalid dates)"
    else:
        dates = "created_dt column unavailable."
    digest = sha256(path.read_bytes()).hexdigest()
    source = INPUT_REL.as_posix() if path.resolve() == (A3.parent / INPUT_REL).resolve() else f"override `{path.name}`"
    log = f"""# Task 1 preprocessing and input audit

- Input: {source}
- SHA-256: `{digest}`
- Shape: {len(posts):,} posts × {len(schema):,} source columns across {posts["subreddit"].nunique()} subreddits.
- Post key: {posts["id"].nunique():,} unique ids, {duplicates} duplicates. Ids are loaded as strings and exported as supplied.
- Blank or missing fields: {schema["blank_or_missing"].sum():,} across the source schema. Malformed required fields stop the run.
- Post types: {", ".join(sorted(posts["post_type"].unique()))}.
- Creation dates: {dates}.
- Net score range: {posts["score"].min():,} to {posts["score"].max():,}. Comment count range: {posts["num_comments"].min():,} to {posts["num_comments"].max():,}.
- Raw comments include all {len(posts):,} posts and retain {posts["num_comments"].eq(0).sum():,} zero counts.
- Comments per 1,000 net-score units = `1000 * num_comments / score` for positive score. {int(positive_score.sum()):,} rates defined. {int((~positive_score).sum()):,} rows have undefined rates and stay in the raw-count analysis and post export.
- {legacy_diagnostic}
- A1 merged the 50 source files, parsed two date formats, dropped uninformative or sparse fields, and retained its extreme observations. A3 preserves all accepted input rows and does no imputation or winsorisation. [A1 report](../../Assignment_1/report/report.md) · [A1 preparation code](../../Assignment_1/src/02_prepare.py) · [A1 log](../../Assignment_1/data/processed/preprocessing_log.md)
- Runtime: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, Matplotlib {matplotlib.__version__}.
- Primary overlap cutoff: at least {MIN_CELL} usable posts per type in a subreddit, separately by outcome. Bootstrap: {BOOTSTRAPS:,} draws, seed {SEED}.
"""
    return posts.sort_values("id", kind="stable"), schema, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=A3.parent / INPUT_REL, help="Override the canonical CSV path.")
    parser.add_argument("--first-pass", action="store_true", help="Generate the audit, coverage and first two figures only.")
    args = parser.parse_args()
    posts, schema, audit_log = audit_input(args.input)
    types = sorted(posts["post_type"].unique())
    if len(types) < 2 and not args.first_pass:
        parser.error("The full analysis requires at least two post types. Use --first-pass for an input audit.")
    tables = TASK / "tables"
    images = A3 / "images" / "task1"
    tables.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    coverage = pd.crosstab(posts["subreddit"], posts["post_type"]).reindex(columns=types)
    summary = type_summary(posts)
    diagnostics = coverage_diagnostics(posts, coverage)

    schema.to_csv(tables / "input_schema.csv", index=False)
    (TASK / "preprocessing_log.md").write_text(audit_log, encoding="utf-8")
    posts[[*REQUIRED, RATE]].to_csv(tables / "post_metrics.csv", index=False)
    summary.to_csv(tables / "post_type_summary.csv", index=False)
    coverage.to_csv(tables / "subreddit_type_coverage.csv")
    diagnostics.to_csv(tables / "subreddit_type_diagnostics.csv", index=False)
    plot_pooled(summary, images)
    plot_coverage(coverage, images)
    if not args.first_pass:
        contrasts, local, sensitivity = compare(posts, types)
        contrasts.to_csv(tables / "pairwise_summary.csv", index=False)
        local.to_csv(tables / "subreddit_contrasts.csv", index=False)
        sensitivity.to_csv(tables / "sensitivity.csv", index=False)
        plot_local(contrasts, local, images)
        plot_summary(contrasts, images)
    print(f"Audited {len(posts):,} posts from {len(coverage)} subreddits. Outputs: {tables} and {images}")


if __name__ == "__main__":
    main()
