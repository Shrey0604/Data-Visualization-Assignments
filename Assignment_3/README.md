# DAS732 Assignment 3 · Reddit Visual Analytics

**Team Silica**

## Overview

This assignment investigates discussion patterns, engagement profiles, and comment-count estimation among Reddit's all-time top posts. The dataset comprises **49,266 posts** across **50 subreddits**, spanning September 2011 to September 2024, sourced from the canonical A1 clean CSV. All three tasks follow a visual analytics methodology with evidence-driven feedback loops.

## Shared Data Contract

Every pipeline reads the [canonical A1 CSV](../Assignment_1/data/processed/reddit_top_posts_clean.csv) unchanged and keeps the post `id` as the join key. No task modifies the shared input. Cross-task integration rules are documented in the [Task 1 data contract](task1_statistics/data_contract.md).

## Tasks

| Task | Research Question | Folder | Report | Figures |
|---|---|---|---|---|
| 1 · Statistical Analysis | Do content-type differences in discussion persist within the same subreddit? | [task1_statistics/](task1_statistics/README.md) | [task1_statistics.md](task1_statistics/report/task1_statistics.md) | [images/](task1_statistics/images/) |
| 2 · Post-Level Clustering | Which combinations of approval, discussion, consensus and spread recur, once each post is judged against its own community? | [task2_clustering/](task2_clustering/README.md) | [task2.md](task2_clustering/report/task2.md) | [images/](task2_clustering/images/) ([index](task2_clustering/images/FIGURE_INDEX.md)) |
| 3 · Supervised Regression | How accurately can creation-time characteristics estimate log1p(num_comments), and where does a model systematically fail? | [task3_prediction/](task3_prediction/README.md) | [task3.md](task3_prediction/report/task3.md) | [images/](task3_prediction/images/) ([index](task3_prediction/report/figure_index.md)) |

## Key Findings at a Glance

### Task 1 — Statistical Analysis
- **Text posts generate more discussion than links** within matched subreddits (weighted gap −623 comments [−709, −557]), even though pooled raw counts show links ahead.
- The result is robust to weight variations, cutoff changes and leave-one-out subreddit removal, but link–video is fragile (flips sign when r/interestingasfuck is removed).
- Coverage varies widely: image–link compares in 22 subreddits, text–video in only 2.

### Task 2 — Clustering
- Three **subreddit-relative engagement profiles**: Quieter (47%), Contested (25%), and Widely Shared (28%).
- Contested and Widely Shared posts have nearly identical raw median comments (~1,700), but differ sharply on consensus and spread — only the community-relative view separates them.
- A **post-age check** shows the contested group's low crosspost count was mostly an artefact of posts predating the crosspost feature; the high-discussion, low-consensus core survives period-matched baselines.

### Task 3 — Prediction
- **Community alone explains R² = 0.633** on test; all creation-time features together add only ~0.05 (best model HGB: R² = 0.686).
- An **evidence-driven feedback loop** (residual-based feature transformations) closes 77% of the gap between Ridge regression and gradient boosting, yielding 281 interpretable features.
- The typical absolute prediction error is **~380–400 comments** (median), but extreme threads cannot be recovered from creation-time characteristics alone.

## Reproduce Everything

From the **repository root**, with Python 3.12+ (Task 3 requires 3.13+):

```sh
# Task 1
python -m pip install -r Assignment_3/task1_statistics/requirements.txt
python Assignment_3/task1_statistics/run_analysis.py

# Task 2
python -m venv /tmp/das732-task2
/tmp/das732-task2/bin/python -m pip install -r Assignment_3/task2_clustering/requirements.txt
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/run.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/time_check.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/workflow.py

# Task 3
python -m pip install -r Assignment_3/task3_prediction/requirements.txt
python Assignment_3/task3_prediction/run_all.py
python -m unittest discover -s Assignment_3/task3_prediction/tests -v
```

Each task produces its figures, tables, and intermediate outputs independently. See individual task READMEs for flags, options, and detailed output descriptions.

## Repository Structure

```
Assignment_3/
├── README.md                               # This file
├── DAS732_A3_Team_Silica_IEEE_Report.pdf    # Team report (IEEE format)
├── DAS732-T1-26-27-AI-Disclosure-Statement_BT2024027.docx
├── DAS732-T1-26-27-AI-Disclosure-Statement_BT2024083.docx
├── DAS732-T1-26-27-AI-Disclosure-Statement_BT20240125.docx
├── task1_statistics/                        # Statistical analysis
│   ├── run_analysis.py
│   ├── contrasts.py
│   ├── figures.py
│   ├── report/, images/, tables/
│   └── ...
├── task2_clustering/                        # Post-level clustering 
│   ├── src/run.py, figures.py, time_check.py, workflow.py
│   ├── report/, images/, data/processed/
│   └── ...
└── task3_prediction/                        # Supervised regression
    ├── run_all.py
    ├── src/ (01–07 pipeline scripts + config/lib/models)
    ├── tests/, report/, images/, outputs/, logs/
    └── ...
```

## Dependencies

Each task pins its own dependencies in its `requirements.txt`. The core stack across all tasks:

| Package | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| numpy | 2.3.5 | 2.5.5 | 2.5.3 |
| pandas | 3.0.1 | 3.1.1 | 3.0.5 |
| matplotlib | 3.10.8 | 3.11.2 | 3.11.1 |
| scipy | — | 1.18.1 | 1.18.1 |
| scikit-learn | — | 1.9.1 | 1.9.1 |

