# Task 3 · Supervised Estimation of Discussion Volume

## Research Question

> Given only what is known about a top post when it is created (community, content type, title length, question format, NSFW flag, creation time), how accurately can we recover `log1p(num_comments)`, and where does a model systematically fail?

**Scope:** Retrospective estimation inside the all-time-top corpus of 50 subreddits, **not** forecasting.

## Headline Results (frozen test, n = 7,389)

| Model | RMSE (log) | R² (log) | MAE (comments) | MedAE (comments) | MdAPE |
|---|---|---|---|---|---|
| Global median | 1.123 | −0.002 | 1,441 | 723 | 61.9% |
| Subreddit median | 0.680 | 0.633 | 941 | 402 | 39.3% |
| Ridge v1 | 0.663 | 0.651 | 938 | 402 | 39.9% |
| **Ridge v2** | **0.638** | **0.677** | **911** | **393** | **38.2%** |
| HGB | 0.629 | 0.686 | 889 | 382 | 37.6% |

Ridge v2 − Ridge v1 = **−0.025** [−0.032, −0.018] (paired bootstrap 95% CI on RMSE, log scale).

## Dataset & Split

**Input:** A1's `reddit_top_posts_clean.csv` (49,266 posts × 24 columns), read unchanged. `id` is the join key throughout.

| Split | Posts | Method |
|---|---|---|
| Train | 34,488 | `StratifiedGroupKFold(20, shuffle, seed 732)` |
| Validation | 7,389 | Groups = content group (shared title/URL) |
| Test | 7,389 | Strata = subreddit (14.8–15.2% per community) |

**Predictors:** `subreddit` (50), `post_type` (4), `is_question`, `is_nsfw`, `title_len`, `year_frac` (+ sin/cos month, hour, weekday).

**Exclusions:** `num_comments`, `cpi`, `score`, `upvote_ratio`, `num_crossposts`, `subscribers` — all either co-determined with the target or not available at creation time.

## Visual Analytics Workflow

The pipeline follows a **two-iteration Keim diamond**:

1. **Iteration 1:** Fit Ridge v1 and HGB → visualise residuals → identify five evidence-linked gaps (E1–E5).
2. **Feedback loop:** Transform features based on residual patterns (year spline, title spline, subreddit × type, subreddit × question, per-subreddit year slope).
3. **Iteration 2:** Fit Ridge v2 → verify that the patterns are resolved → ablation confirms each block.
4. **Frozen test:** Single evaluation on the untouched test split.

![Workflow](images/Fig_T3_0_workflow.png)

## Models

| Model | Description | Key setting |
|---|---|---|
| Global median | Floor baseline | Training median of *y* |
| Subreddit median | Community-only reference | Training median of *y* per subreddit |
| Ridge v1 | Regularised linear, additive | One-hot subreddit + post type, standardised numerics, α = 1 |
| HGB | Histogram gradient boosting | lr 0.05, 31 leaves, min 20 samples/leaf, early stop (309 trees) |
| Ridge v2 | Iteration 2 — evidence-driven | v1 + year spline + log-title spline + subreddit × type + subreddit × question + per-community year slope, α = 1 (281 named features) |

Hyper-parameters are tuned by 5-fold grouped CV within the training split. The validation split is used only for visual diagnostics.

## Reproduce

**Requirements:** Python 3.13+ with `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib` (versions pinned in `requirements.txt`).

```sh
python Assignment_1/src/02_prepare.py               # only if the canonical CSV is missing
python Assignment_3/task3_prediction/run_all.py      # ~3 minutes
python -m unittest discover -s Assignment_3/task3_prediction/tests -v
```

**Test discipline:** `05_final_test.py` reads only `outputs/models/frozen_spec.json`. Rerunning the pipeline reproduces the test numbers exactly (all seeds and the split are fixed). Nothing is tuned on test results.

## Dependencies

```
pandas==3.0.5
numpy==2.5.3
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.1
```

## Project Structure

```
task3_prediction/
├── run_all.py                    # Reproduces everything (~3 min)
├── requirements.txt              # Pinned versions
├── src/
│   ├── t3_config.py              # Paths, seed, feature lists, exclusions, palette
│   ├── t3_lib.py                 # Loading, content grouping, metrics, bootstrap, styling
│   ├── t3_models.py              # Baselines + Ridge/HGB pipelines + interaction encoders
│   ├── 01_audit_split.py         # Input audit, repeated-content audit, frozen split
│   ├── 02_iteration1.py          # Tune (grouped CV on train), fit, OOF + validation preds
│   ├── 03_iteration1_figures.py  # Fig T3.1–T3.3 + appendix views
│   ├── 04_iteration2.py          # Evidence-driven feature transformation, ablation, freeze spec
│   ├── 04b_iteration2_figures.py # Fig T3.4 + appendix views
│   ├── 05_final_test.py          # SINGLE frozen test evaluation
│   ├── 05b_test_figures.py       # Fig T3.5 (reads saved outputs only)
│   ├── 06_workflow_diagram.py    # Fig T3.0 (Keim diamond + unrolled workflow)
│   └── 07_extra_candidates.py    # Omitted candidate views (kept for the index)
├── tests/
│   └── test_task3.py             # 10 checks: split leakage, excluded predictors, consistency
├── outputs/
│   ├── split_manifest.csv        # id → fold → split (+ content group)
│   ├── predictions/              # iter1 val + OOF, iter2 val + OOF, test (all keyed by id)
│   ├── tables/                   # Metrics, ablation, diagnostics, data behind every figure
│   └── models/                   # iter1_params.json, frozen_spec.json
├── logs/
│   ├── preprocessing_log.md      # Data contract, exclusions, split, population
│   ├── feedback_log.md           # Figure → inference → transformation → result
│   └── test_run_log.md           # Frozen test results
├── images/                       # Report figures Fig T3.0–T3.5
│   └── appendix/                 # 10 appendix views
├── candidates/                   # Every generated view (main + appendix + omitted)
└── report/
    ├── task3.md                  # Report section (figures, captions, inferences)
    └── figure_index.md           # All 24 candidate views with status + reason
```

## Report Figures

| Figure | File | Views | Description |
|---|---|---|---|
| T3.0 | `Fig_T3_0_workflow.png` | — | Keim diamond + unrolled workflow diagram |
| T3.1 | `Fig_T3_1_iteration1.png` | V04, V05 | Iteration-1 RMSE comparison + observed-vs-estimated hexbins |
| T3.2 | `Fig_T3_2_diagnostics.png` | V06, V08, V09 | Residual diagnostics: year, permutation importance, target decile |
| T3.3 | `Fig_T3_3_community.png` | V10, V11 | Subreddit × type and subreddit × era residual matrices |
| T3.4 | `Fig_T3_4_iteration2.png` | V13, V14, V16 | Ablation ladder, year residual fix, partial-dependence curves |
| T3.5 | `Fig_T3_5_test.png` | V19, V20, V21 | Frozen test: RMSE, count-scale MAE, error by content type |

See the complete [figure index](report/figure_index.md) for all 24 candidate views with selection status, research questions and reproduction tables.

## Key Inferences

1. **Community explains most of what can be explained.** A subreddit-median lookup reaches test R² 0.633; all creation-time characteristics add only ~0.05.
2. **Content type matters within a community, but not uniformly.** Text posts in r/anime vs r/movies have opposite residual signs (the additive assumption fails).
3. **Creation time has a non-linear, community-specific relationship** with comment volume in this corpus. Older surviving top posts carry more comments, and communities drift in opposite directions.
4. **A transparent model gets most of the way.** Evidence-driven transformation closes 77% of the Ridge–HGB gap while keeping 281 named, interpretable features.
5. **Extreme threads cannot be recovered** from community, type, title shape or timing.

## Limitations

- Evaluation covers held-out posts from the same 50 communities and 2011–2024 window only.
- Score and other engagement outcomes are excluded (not known at creation time).
- Intervals reflect evaluation-sample variability only; a single split seed is used.
- The r/Art block (257 posts from 31 Aug 2023+) is a known collection artefact — it remains in every split.
- Per-community year trends are constrained to linear slopes.
- Title content is represented only by length and question-mark presence.

## Read and Integrate

- [Report section](report/task3.md) — full analysis with 6 figures, 10 appendix views and references.
- [Figure index](report/figure_index.md) — 24 candidate views with status, reason and data files.
- [Feedback log](logs/feedback_log.md) — figure → inference → transformation → result chain.
- [Preprocessing log](logs/preprocessing_log.md) — data contract, exclusions, split details.
- [Test run log](logs/test_run_log.md) — frozen test results for reproducibility verification.
