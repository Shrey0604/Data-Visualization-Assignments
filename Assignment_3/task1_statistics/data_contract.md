# Shared A3 data contract

**Canonical source** is `Assignment_1/data/processed/reddit_top_posts_clean.csv`. It has 49,266 rows at one row per post across 50 score-selected subreddit lists. Join on the exact string `id`, which is unique and complete in this file. Check expected join cardinality before joining. Keep source `subreddit` capitalization and source `post_type` values.

| Field | Meaning and handling |
| --- | --- |
| `id` | Immutable post identifier. Load as a string and preserve it on export. |
| `subreddit` | Community label from the source. |
| `post_type` | Recorded content form. Observed values are `image`, `link`, `text`, and `video`. |
| `score` | Whole-number net score at collection, in upvotes minus downvotes. |
| `num_comments` | Whole-number comment count at collection. Zero is valid. |
| `comments_per_1000_net_score` | A3 derived value, `1000 * num_comments / score` when `score > 0`. Otherwise missing. It uses net score as a denominator. |
| `created_dt`, `era` | A1's parsed UTC post creation timestamp and five creation-year bins. Task 1 uses `era` for sensitivity. |
| `cpi` | Legacy A1 unscaled ratio with the denominator clipped at 1. On all 49,266 canonical rows, it equals the A3 rate divided by 1,000 within numerical tolerance. |

The post-level export `tables/post_metrics.csv` carries `id`, the Task 1 source fields, and the derived rate. For estimating comments, both the derived rate and A1 `cpi` leak the target. Features measured at collection, such as net score, support snapshot estimation and require a separate availability check for any earlier prediction time.

The source represents selected all-time top posts as collected in September 2024. Coverage and associations apply to this corpus. Figures label the denominator as **net score** throughout.
