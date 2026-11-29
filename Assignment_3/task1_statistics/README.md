# Task 1 · Statistical Analysis — Content-Type Contrasts Within Communities

## Research Question

> Do content-type differences in discussion persist when the selected top posts are compared within the same subreddit?

**Short answer:** Text posts had higher median discussion than links within most eligible subreddits on both measures (raw comment count and comments per 1,000 net-score units). However, full-corpus pooling gives links the higher raw comment median, illustrating how compositional differences across communities can reverse a summary. The answer depends on the pair, the outcome and which communities contribute.

## Dataset

The analysis reads the canonical A1 clean CSV (`Assignment_1/data/processed/reddit_top_posts_clean.csv`) unchanged — 49,266 all-time top posts from 50 subreddits, spanning September 2011 to September 2024. No rows are dropped. The join key is the original post `id`. See the [data contract](data_contract.md) for field definitions and integration rules.

Two outcome measures are analysed:

| Outcome | Definition |
|---|---|
| `num_comments` | Raw comment count at collection (zero is valid) |
| `comments_per_1000_net_score` | `1000 × num_comments / score` — discussion relative to net score |

## Method Summary

1. **Pooled comparison** — box plots of both outcomes by post type across the full corpus (Figure 1).
2. **Coverage audit** — heatmap of post counts per subreddit × type cell, with a minimum of 20 posts per cell for eligibility (Figure 2).
3. **Within-subreddit contrasts** — for each eligible pair and outcome, compute medians within each qualifying subreddit and subtract. Aggregate with normalised weights ∝ `n_a × n_b / (n_a + n_b)` (Figures 3–4).
4. **Uncertainty** — 95% percentile bootstrap intervals (4,000 draws), resampling posts within cells.
5. **Sensitivity checks** — varying weights, minimum cell size (10, 20, 50), leave-one-out subreddit removal, and era-stratified comparisons.

## Reproduce

Run from the **repository root** with Python 3.12+:

```sh
python -m pip install -r Assignment_3/task1_statistics/requirements.txt
python Assignment_3/task1_statistics/run_analysis.py
```

| Flag | Effect |
|---|---|
| `--first-pass` | Regenerate only the audit, joinable data, pooled summaries, coverage diagnostics, and Figures 1–2 |
| `--input PATH` | Use an alternate CSV (rerun with the canonical CSV before citing report numbers) |

**Validation reference:** canonical data at repository revision `9774a498`, with the exact input checksum recorded in the [preprocessing log](preprocessing_log.md).

## Dependencies

```
numpy==2.3.5
pandas==3.0.1
matplotlib==3.10.8
```

## Project Structure

```
task1_statistics/
├── run_analysis.py          # Main entry point — builds all tables and figures
├── contrasts.py             # Statistical engine: coverage, weighted contrasts, bootstrap
├── figures.py               # All four matplotlib figures
├── data_contract.md         # Shared A3 data contract (fields, joins, caveats)
├── preprocessing_log.md     # Input checksum and audit trail
├── requirements.txt         # Pinned dependencies
├── report/
│   └── task1_statistics.md  # Report section with four embedded figures
├── images/
│   ├── 01_pooled_discussion.png
│   ├── 02_subreddit_coverage.png
│   ├── 03_within_subreddit_differences.png
│   └── 04_pooled_vs_within.png
└── tables/
    ├── input_schema.csv              # One row per source column (type, blanks, distinct count)
    ├── post_metrics.csv              # One row per post with id and derived rate
    ├── post_type_summary.csv         # Pooled quantiles by type
    ├── subreddit_type_coverage.csv   # Post counts per subreddit × type
    ├── subreddit_type_diagnostics.csv# Medians and shares per subreddit × type cell
    ├── subreddit_contrasts.csv       # Per-subreddit signed gaps for each pair and outcome
    ├── pairwise_summary.csv          # Weighted estimates with bootstrap limits
    └── sensitivity.csv              # Sensitivity checks (weights, cutoffs, leave-one-out)
```

## Figures

| # | File | Description |
|---|---|---|
| 1 | `01_pooled_discussion.png` | Pooled comment distributions by post type (raw counts and per 1,000 net score) |
| 2 | `02_subreddit_coverage.png` | Heatmap of subreddit × post-type cell counts with eligibility threshold |
| 3 | `03_within_subreddit_differences.png` | Normalised median differences per eligible subreddit and type pair |
| 4 | `04_pooled_vs_within.png` | Full-corpus pooled vs restricted pooled vs within-subreddit weighted contrasts with bootstrap CIs |

## Key Findings

- Text exceeds link on median comments in all 9 eligible subreddits and on the normalised rate in all 9.
- The raw link–text difference reverses: pooled +351 → within-subreddit −623 comments.
- The image–link normalised gap shrinks from 22.2 (pooled) to 3.2 (within-subreddit, in favour of links).
- Text–video coverage is limited to 2 subreddits (anime carrying 84% of weight).
- Sensitivity checks confirm the text–link result across cutoffs and leave-one-out tests; the link–video gap is fragile (turns positive when r/interestingasfuck is omitted).

## Read and Integrate

- [Report section](report/task1_statistics.md) — four figures with captions, full analysis, and interpretation.
- [Data contract](data_contract.md) — shared measures and join rules for cross-task integration.
- [Preprocessing log](preprocessing_log.md) — input audit and checksum.

> **Note:** Type pairs are ordered alphabetically and deltas are always `type_a − type_b`. Empty estimates indicate unavailable support. Each pair has its own supported community set, so the deltas cannot be combined into an adjusted ranking across all four types.
