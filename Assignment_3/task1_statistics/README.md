# Person 1 · Statistical analysis

Do content-type differences in discussion persist when the selected top posts are compared within the same subreddit?

## Reproduce

Run from the repository root with Python 3.12 or 3.13.

```sh
python -m pip install -r Assignment_3/task1_statistics/requirements.txt
python Assignment_3/task1_statistics/run_analysis.py
```

The script reads the canonical A1 CSV and writes to `Assignment_3/task1_statistics/`. Add `--first-pass` to regenerate only the audit, joinable data, pooled summaries and coverage diagnostics, and Figures 1–2. A full run writes all outputs. `--input PATH` is available for another checkout or a validation fixture. Rerun with the canonical CSV before using the supplied report numbers.

Validation used the canonical data from repository revision `9774a498e13256571a2c866b1c205a47f4969d76`, with the exact input checksum in the [preprocessing log](preprocessing_log.md). The DAS732 A3 brief was unavailable in the chat and repository. The deliverables follow the supplied Person 1 requirements, and brief-specific submission requirements remain unverified.

## Read and integrate

- [Person 1 report section](report/task1_statistics.md) with four embedded figures and captions.
- [Shared data contract](data_contract.md) for measures and joins.
- [Preprocessing log](preprocessing_log.md) and [feedback log](feedback_log.md).
- [Demo segment](demo_script.md) and [viva notes](viva_notes.md).

## Output tables

| Table in `tables/` | Grain and purpose |
| --- | --- |
| `input_schema.csv` | One row per source column with read type, blank count and distinct count |
| `post_metrics.csv` | One row per post, keyed by original `id` |
| `post_type_summary.csv` | One row per outcome and type with pooled quantiles, post counts and community coverage |
| `subreddit_type_coverage.csv` | One row per subreddit with a post count for each type |
| `subreddit_type_diagnostics.csv` | One row per subreddit and type, including empty cells, with post counts, share and outcome/net-score medians |
| `subreddit_contrasts.csv` | One row per outcome, pair and eligible subreddit, with cell counts, medians, signed gap and weights |
| `pairwise_summary.csv` | One row per outcome and ordered pair, with three signed estimates, bootstrap limits and support diagnostics |
| `sensitivity.csv` | One row per outcome, pair and check, with support and signed estimate. The leave-one-out check has a row per omission. |

Type pairs are ordered alphabetically and deltas are always `type_a − type_b`. Empty estimates indicate unavailable support. Each pair has its own supported community set, so the deltas cannot be combined into an adjusted ranking across all four types.
