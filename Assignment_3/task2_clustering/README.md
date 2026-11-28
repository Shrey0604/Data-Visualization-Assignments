# DAS732 A3 · Task 2 post-level clustering

Start with the [report section](report/task2.md), [feedback log](notes/feedback_log.md), and [figure index](images/FIGURE_INDEX.md). The figure index links five report figures, three appendix diagnostics and the task workflow. The [demo script](demo/demo_segment.md), [captioned demo](demo/task2_demo.mp4), and [viva notes](notes/viva_notes.md) cover the same analysis.

## Reproduce

From the repository root, use Python 3.12 and the pinned analysis environment.

```sh
python -m venv /tmp/das732-task2
/tmp/das732-task2/bin/python -m pip install -r Assignment_3/task2_clustering/requirements.txt
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/run.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/time_check.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/workflow.py
```

The pipeline reads `Assignment_1/data/processed/reddit_top_posts_clean.csv` and writes tables to `Assignment_3/task2_clustering/data/processed/` and figures to `Assignment_3/task2_clustering/images/`. Run `Assignment_3/task2_clustering/src/figures.py` to render analytical figures directly from the saved tables. `time_check.py` reads the saved labels, writes the post-age tables and renders Figure T2.5. The canonical input hash, dependency versions, seeds and row counts are recorded in [run_summary.json](data/processed/run_summary.json).

| Outputs | Contents |
| --- | --- |
| `absolute_features.csv`, `centered_features.csv` | One row per ID with pre-scaling values and the exact feature columns used to fit K-means, exported to ten significant digits. |
| `scaler_parameters.csv`, `subreddit_feature_medians.csv` | Transform parameters for both fits. |
| `post_clusters.csv` | Both labels, joined by unique A1 post ID, with subreddit and post type for context. |
| `*_k_validation.csv`, `*_seed_stability.csv`, `*_candidate_centroids.csv` | k grid, repeated-seed ARIs, sample silhouettes, sizes and standardized candidate centroids. |
| `*_profiles.csv`, `*_pca_*.csv`, `*_composition.csv` | Raw medians and IQRs, profiles in both geometries, PCA scores and components, and composition counts with both share denominators. |
| `community_variance.csv`, `composition_association.csv`, `transition_*.csv`, `cross_space_silhouette.csv`, `representation_sensitivity.csv` | Diagnostic and comparison summaries. |
| `year_feature_summary.csv`, `period_*.csv`, `centered_profiles_by_period.csv` | Post-age check: crosspost and upvote-ratio trends by year, cluster mix and AMI by period, and the subreddit × period refit (C1–C3) with its profiles, transitions and stability. |
| `*_selected_silhouette.csv`, `silhouette_sample_ids.csv`, `*_spearman.csv`, `feature_ecdf.csv`, `input_quantiles.csv` | Figures’ supporting inputs and the shared evaluation IDs. |

## Combined workflow handoff

The cloned repository contained A1 and A2. The A3 brief was supplied as `../DAS732_T1-26-27_A3.pdf` relative to the clone. A shared A3 report, global figure numbering, and the other two members’ completed feedback steps were unavailable. The report section and figures use Task 2 identifiers until integration. The brief asks for the A1 report as an appendix to the group submission.

Use [workflow_task2.json](workflow/workflow_task2.json) as the schema for each teammate’s verified record. Each record needs the first preparation, analysis and visualization steps, an actual observation, the resulting transformation, the second analysis and visualization steps, and the resulting finding. The evidence should include a concrete observation or computed value. Keep node text short enough for the labels. If the second iteration uses visualization alone, describe its actual analytical checks. When both records arrive, render the team figure with the three records and add its final number and caption to the team index.

```sh
python Assignment_3/task2_clustering/src/workflow.py --combined \
  /path/to/task1.json Assignment_3/task2_clustering/workflow/workflow_task2.json /path/to/task3.json \
  --output Assignment_3/images/team_workflow.png
```

The rendered [Task 2 workflow](images/task2_workflow.png) already shows the two iterations and the **Feedback loop** label.
