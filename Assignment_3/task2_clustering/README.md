# Task 2 · Post-Level Clustering — Absolute vs Subreddit-Relative Engagement Profiles

## Research Question

> Among Reddit's all-time top posts, which combinations of approval, discussion, consensus and spread recur, once each post is judged against its own community?

**Short answer:** Three engagement profiles emerge. **Contested** posts draw more comments than their community's typical top post but have much lower consensus (upvote ratio). **Widely shared** posts draw more comments *and* more score and crossposts. **Quieter** posts sit below their community baseline on discussion. Raw comment counts cannot tell contested and widely shared apart — both groups have a median of ~1,700 comments — only the community-relative view separates them. A post-age check confirms the core distinction survives period-matched baselines, though the contested group's low crosspost count was largely an artefact of posts predating the crosspost feature.

## Dataset

The canonical A1 clean CSV (`Assignment_1/data/processed/reddit_top_posts_clean.csv`) — 49,266 posts × 50 subreddits, read unchanged. Every post is a unit of analysis, keyed by `id`.

**Four engagement features:**

| Feature | Meaning | Transform |
|---|---|---|
| `log1p(score)` | Net approval | Log-compressed count |
| `log1p(num_comments)` | Discussion volume | Log-compressed count |
| `upvote_ratio` | Consensus | Proportion (0–1) |
| `log1p(num_crossposts)` | Cross-community spread | Log-compressed count |

Each column is standardised to unit variance for Euclidean K-means. `cpi` is excluded to avoid double-weighting score and comments.

## Method Summary

### Iteration 1 — Absolute Engagement
- K-means (*k* = 2–6) on the four standardised features.
- Model selection via silhouette score, minimum cluster share, and seed-stability ARI.
- **Selected:** *k* = 3 (silhouette 0.314, mean seed ARI 0.997).
- **Finding:** Clusters mostly separate communities rather than engagement styles (subreddit AMI = 0.180).

### Feedback Decision
- Between-subreddit variance dominates (87.6% of log-score, 62.9% of log-comment variance).
- **Transformation:** Subtract each feature's subreddit median, then re-standardise. This median-centering preserves within-subreddit order and converts logged counts to log fold changes against the community baseline.

### Iteration 2 — Subreddit-Relative Engagement
- Refit K-means (*k* = 3) on the centred features (silhouette 0.231, mean seed ARI 0.983).
- Subreddit AMI drops from 0.180 to 0.006 — the transformation achieved its goal.
- Cross-iteration ARI = 0.154; only 55.7% of posts keep the same group under best label matching.

### Post-Age Check
- 17.8% of posts predate 2018; crossposting became available in late 2017.
- B2 (contested) holds 61% of pre-2018 posts — its low spread is partly a platform artefact.
- Refit with subreddit × period (pre-2018 / 2018+) baselines: period AMI falls to 0.0004; the contested vs widely shared distinction persists with sharper profiles.

## Reproduce

From the **repository root**, using Python 3.12 and the pinned environment:

```sh
python -m venv /tmp/das732-task2
/tmp/das732-task2/bin/python -m pip install -r Assignment_3/task2_clustering/requirements.txt
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/run.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/time_check.py
/tmp/das732-task2/bin/python Assignment_3/task2_clustering/src/workflow.py
```

| Script | Purpose |
|---|---|
| `src/run.py` | Full pipeline — features, K-means, profiles, PCA, composition, diagnostics |
| `src/figures.py` | Render analytical figures from saved tables (can run standalone) |
| `src/time_check.py` | Post-age analysis — writes period tables and renders Figure T2.5 |
| `src/workflow.py` | Generates the workflow diagram |

The canonical input hash, dependency versions, seeds and row counts are recorded in [`data/processed/run_summary.json`](data/processed/run_summary.json).

## Dependencies

```
numpy==2.5.5
pandas==3.1.1
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.2
threadpoolctl==3.5.0
```

## Project Structure

```
task2_clustering/
├── src/
│   ├── run.py              # Main pipeline entry point
│   ├── figures.py          # All analytical figure renderers
│   ├── time_check.py       # Post-age confound analysis
│   └── workflow.py         # Workflow diagram generator
├── report/
│   └── task2.md            # Report section (88 lines, 5 figures, 3 appendix views)
├── images/
│   ├── FIGURE_INDEX.md     # Complete index of 14 analytical views + 3 appendix + workflow
│   ├── task2_F1_feature_evidence.png
│   ├── task2_F2_model_and_pca.png
│   ├── task2_F3_composition.png
│   ├── task2_F4_profiles_and_changes.png
│   ├── task2_F5_time_check.png
│   ├── task2_A1_distributions.png
│   ├── task2_A2_silhouette_distributions.png
│   ├── task2_A3_sensitivity.png
│   └── task2_workflow.png
├── data/processed/
│   ├── run_summary.json              # Reproducibility metadata (hash, seed, versions)
│   ├── post_clusters.csv             # Both label sets joined by post id
│   ├── {absolute,centered}_features.csv
│   ├── {absolute,centered}_profiles.csv
│   ├── {absolute,centered}_pca_*.csv
│   ├── {absolute,centered}_k_validation.csv
│   ├── {absolute,centered}_seed_stability.csv
│   ├── {absolute,centered}_*_composition.csv
│   ├── scaler_parameters.csv
│   ├── subreddit_feature_medians.csv
│   ├── cross_space_silhouette.csv
│   ├── transition_counts.csv
│   ├── community_variance.csv
│   ├── composition_association.csv
│   ├── representation_sensitivity.csv
│   ├── year_feature_summary.csv
│   ├── period_*.csv
│   └── centered_profiles_by_period.csv
├── workflow/
│   └── workflow_task2.json
├── requirements.txt
└── README.md
```

## Report Figures

| Figure | File | Views | Description |
|---|---|---|---|
| T2.1 | `task2_F1_feature_evidence.png` | V01, V02 | Feature correlations and between-subreddit variance shares |
| T2.2 | `task2_F2_model_and_pca.png` | V03, V04 | K-means validation by *k* and paired PCA scatterplots |
| T2.3 | `task2_F3_composition.png` | V05, V06 | Subreddit assignment shares and content-type composition |
| T2.4 | `task2_F4_profiles_and_changes.png` | V07–V10 | Profiles, post flow, and cross-space silhouette validation |
| T2.5 | `task2_F5_time_check.png` | V15–V17 | Post-age effects on features, cluster mix, and period-adjusted profiles |
| A1 | `task2_A1_distributions.png` | V11 | Transformed engagement distributions (ECDF) |
| A2 | `task2_A2_silhouette_distributions.png` | V12 | Per-cluster silhouette distributions |
| A3 | `task2_A3_sensitivity.png` | V13 | Sensitivity to crosspost removal and mean vs median centering |

See the complete [figure index](images/FIGURE_INDEX.md) for all 14 analytical views with research questions, encodings, findings and reproduction tables.

## Key Results

| Metric | Absolute (*k* = 3) | Centred (*k* = 3) |
|---|---|---|
| Silhouette (seed-732 sample) | 0.314 | 0.231 |
| Mean / Min seed ARI | 0.997 / 0.991 | 0.983 / 0.963 |
| Cluster sizes | 17,816 · 20,315 · 11,135 | 23,372 · 12,147 · 13,747 |
| Subreddit AMI | 0.180 | 0.006 |

**Centred cluster profiles (z-scores):**

| Cluster | Comments | Upvote Ratio | Crossposts | Score | Interpretation |
|---|---|---|---|---|---|
| B1 Quieter | −0.52 | +0.19 | −0.07 | −0.30 | Below community baseline on discussion |
| B2 Contested | +0.45 | −1.10 | −0.86 | −0.08 | High discussion, low consensus and spread |
| B3 Widely Shared | +0.69 | +0.16 | +0.78 | +0.85 | Above baseline on all four features |

## Scope of Inference

These profiles describe the top tail of 50 subreddits as collected in September 2024. They reflect which posts made each top list, how long each post had to accumulate engagement, and the geometry imposed by scaling and K-means. Seed ARI measures optimiser sensitivity on this fixed corpus, not generalisation to new posts. Observed comments enter both fits — these labels would **leak the target** if used as inputs to Task 3's comment-count model.

## Read and Integrate

- [Report section](report/task2.md) — full analysis with five main figures and three appendix views.
- [Figure index](images/FIGURE_INDEX.md) — every analytical view with status, encoding, finding and table links.
- [Run summary](data/processed/run_summary.json) — exact reproducibility metadata.
