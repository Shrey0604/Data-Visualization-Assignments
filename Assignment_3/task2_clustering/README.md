# DAS732 A3 · Task 2 post-level clustering

Start with the [report section](report/task2.md), and [figure index](images/FIGURE_INDEX.md). The figure index links five report figures, three appendix diagnostics and the task workflow.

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

