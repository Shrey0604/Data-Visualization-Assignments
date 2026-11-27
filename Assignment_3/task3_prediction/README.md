# A3 Task 3: Supervised estimation of discussion volume (Person 3)

**Question.** Given only what is known about a top post when it is created (community, content type, title length, question format, NSFW flag, creation time), how accurately can we recover `log1p(num_comments)`, and where does a model systematically fail?

**Scope.** Retrospective estimation inside the all-time-top corpus of 50 subreddits, not forecasting.

## Headline (frozen test, n = 7,389, RMSE on the log scale)

| Global median | Subreddit median | Ridge v1 | **Ridge v2 (after feedback loop)** | HGB |
|---|---|---|---|---|
| 1.123 | 0.680 | 0.663 | **0.638** | 0.629 |

Ridge v2 − Ridge v1 = −0.025 [−0.032, −0.018] (paired bootstrap 95% CI).

## Layout

```
task3_prediction/
├── run_all.py                    # reproduces everything (about 3 min)
├── requirements.txt              # pinned versions (same as A1)
├── src/
│   ├── t3_config.py              # paths, seed, feature lists, exclusions, palette
│   ├── t3_lib.py                 # loading, content grouping, metrics, bootstrap, styling
│   ├── t3_models.py              # baselines + Ridge/HGB pipelines + interaction encoders
│   ├── 01_audit_split.py         # input audit, repeated-content audit, frozen split
│   ├── 02_iteration1.py          # tune (grouped CV on train), fit, OOF + validation preds
│   ├── 03_iteration1_figures.py  # Fig T3.1–T3.3 + appendix views
│   ├── 04_iteration2.py          # evidence-driven feature transformation, ablation, freeze spec
│   ├── 04b_iteration2_figures.py # Fig T3.4 + appendix views
│   ├── 05_final_test.py          # SINGLE frozen test evaluation
│   ├── 05b_test_figures.py       # Fig T3.5 (reads saved outputs only)
│   ├── 06_workflow_diagram.py    # Fig T3.0 (Keim diamond + unrolled workflow)
│   └── 07_extra_candidates.py    # omitted candidate views (kept for the index)
├── tests/test_task3.py           # leakage / split / consistency checks
├── outputs/
│   ├── split_manifest.csv        # id → fold → split (+ content group)
│   ├── predictions/              # iter1 val + OOF, iter2 val + OOF, test (all keyed by id)
│   ├── tables/                   # metrics, ablation, diagnostics, data behind every figure
│   └── models/                   # iter1_params.json, frozen_spec.json
├── logs/
│   ├── preprocessing_log.md      # data contract, exclusions, split, population
│   ├── feedback_log.md           # figure → inference → transformation → result
│   └── test_run_log.md           # frozen test results
├── images/                       # report figures Fig T3.0–T3.5 (+ appendix/)
├── candidates/                   # every generated view (main, appendix, omitted)
└── report/
    ├── task3.md                  # report section (figures, captions, inferences)
    ├── figure_index.md           # all candidate views with status + reason
    ├── demo_segment.md           # video script for this segment
    └── viva_notes.md
```

Report figures are written to `task3_prediction/images/`, and appendix views to `task3_prediction/images/appendix/`. Every figure is drawn at about 7.5 in wide and saved at 300 dpi, so it should be inserted at **full text width**; the text then prints close to its design size (7–9 pt).

## Reproduce

Requirements: Python 3.13+ with `pandas numpy scipy scikit-learn matplotlib` (the versions are pinned in `task3_prediction/requirements.txt`, the same as A1).

```
python Assignment_1/src/02_prepare.py               # only if the canonical CSV is missing
python Assignment_3/task3_prediction/run_all.py
python -m unittest discover -s Assignment_3/task3_prediction/tests -v
```

**Input contract.** The only input is `Assignment_1/data/processed/reddit_top_posts_clean.csv` (49,266 rows, unique `id`), which is never modified. Every output table keeps `id` as the join key.

**Test discipline.** `05_final_test.py` reads only `outputs/models/frozen_spec.json`. Rerunning the pipeline reproduces the test numbers exactly, because all seeds and the split are fixed. Nothing is tuned on test results.
