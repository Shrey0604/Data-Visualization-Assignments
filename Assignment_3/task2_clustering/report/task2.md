## Task 2. Post-level engagement profiles

**Sidhanth Prabhu (BT2024027)**

Among Reddit’s all-time top posts, which combinations of approval, discussion, consensus and spread recur? How do the groupings change when each post is compared with its own subreddit’s top-post list? A1 clustered 50 subreddit summaries and found substantial differences in community engagement and content mix. A2 used seven post-level axes from a 2,000-post sample to bundle parallel-coordinate lines. Here, all 49,266 posts are the units of analysis, and we test how subreddit baselines affect the inferred engagement profiles. The A1 report documents corpus collection and preparation. Its PDF is available for the team report’s appendix. [A1 report](../../Assignment_1/report/report.md) · [A1 report PDF](../../Assignment_1/report/DV_Assignment_1.pdf) · [A2 bundling implementation](../../Assignment_2/infovis/common/a1_preprocess.py)

### Iteration 1. Absolute engagement

The canonical A1 CSV contains 49,266 unique IDs, 50 subreddits and four content types. All four engagement variables are present. We used `log1p(score)` for net approval, `log1p(num_comments)` for discussion volume, `upvote_ratio` for the fraction of votes cast as upvotes, and `log1p(num_crossposts)` for observed cross-subreddit spread. The logs compress the count tails and retain eight zero-comment posts and 10,683 zero-crosspost posts. We standardized each column to unit population variance for Euclidean K-means. Score and comments enter once each. Including comments per score or raw versions of the logged features would give those counts additional weight. ID, subreddit and post type are available for joins and diagnostic comparisons. The subreddit enters the second iteration only as the reference for centering features. [Canonical CSV](../../Assignment_1/data/processed/reddit_top_posts_clean.csv)

![Task 2 Figure 1. Engagement feature correlations and between-subreddit variance shares.](../images/task2/task2_F1_feature_evidence.png)

**Figure T2.1.** (a) The triangular Spearman matrix shows the direction and strength of monotonic associations. Score and crossposts correlate at 0.65, and comments and upvote ratio at −0.45. Crossposts also capture a dimension that is only weakly associated with vote ratio (0.10). Correlation implies some shared influence on distances even after scaling, so we checked a fit with crossposts removed. (b) Paired bars quantify the share of total sum of squares attributable to differences between subreddit means. In the initial inputs these shares are 87.6% for log score, 62.9% for log comments, 45.9% for log crossposts and 26.1% for upvote ratio. This is pooled, descriptive variance decomposition. It includes the effects of community-specific top-post selection.

We fit K-means for *k* = 2 through 6, with ten starts for each fit. Seed 0 supplies the reported memberships. For each *k*, nine reruns were compared with seed 0 using adjusted Rand index (ARI) across all post IDs. Silhouette was calculated in four dimensions on three fixed 6,000-post samples of the fitted labels. We used the same sampled IDs in both iterations. Sample ranges show sensitivity to the evaluation subset. With two clusters, both partitions primarily distinguish lower from higher engagement counts. With three, both identify a discussion-heavy, lower-upvote-ratio profile alongside a higher-spread profile. The smallest of the three profiles contains at least 22.6% of posts in each representation. At *k* = 4, sample silhouette declines. In the centered space, *k* = 5 and *k* = 6 each isolate a cluster of about 0.5% of posts. We chose three clusters for both representations so we could compare assignments at the same resolution.

| Representation | *k* = 2 silhouette | *k* = 3 silhouette | *k* = 3 mean / min seed ARI | *k* = 3 sizes in label order |
| --- | ---: | ---: | ---: | --- |
| Absolute | 0.314 | 0.314 | 0.997 / 0.991 | 17,816 · 20,315 · 11,135 |
| Subreddit-relative | 0.232 | 0.231 | 0.983 / 0.963 | 23,372 · 12,147 · 13,747 |

The table uses the seed-732 sample for silhouette.

![Task 2 Figure 2. K-means validation by k and paired PCA views of the selected partitions.](../images/task2/task2_F2_model_and_pca.png)

**Figure T2.2.** (a) Lines compare *k* by silhouette, the smallest cluster’s share, and mean seed ARI. Rings mark the three-cluster fits. Bands span the three sample silhouettes and the interval from minimum to mean seed ARI, respectively. At *k* = 2 the centered mean/minimum ARIs are 0.939/0.894, compared with 0.983/0.963 at *k* = 3. (b–c) Each dot is one post, colored by its four-dimensional K-means assignment. Callouts sit at the mean of each cluster’s projected posts. The first two PCs account for 81.9% of absolute and 70.3% of centered variance. The absolute first PC loads positively on all three counts. Each projection uses independently fitted axes. Apparent gaps, overlap and axis positions in 2D provide a partial view of the fit.

### Feedback decision

The first partition grouped many posts by absolute volume in communities with very different top-list baselines. Over 99% of r/listentothis posts fell into A1, the lower-count profile, and over 99% of r/memes posts fell into A2, the high-score, high-spread profile. Adjusted mutual information (AMI) between cluster assignment and subreddit was 0.180 across all 50 communities. Along with the variance decomposition in Figure T2.1b, this suggested a second question about performance relative to a post’s community. We retained the absolute partition for comparisons of observed totals and changed the reference point for iteration 2.

For every feature, we subtracted the median of that feature among posts in the same subreddit, then standardized the four resulting columns again. For a count *x*, the difference between `log1p(x)` and its group median is a log fold difference on the *x* + 1 scale. For upvote ratio, subtraction gives a proportion difference. The median is resistant to count tails. The same within-subreddit shift preserves the feature ordering among posts in that subreddit. We kept all four features because score, comments, consensus and spread answer different questions. The crosspost ablation quantifies the sensitivity to that decision.

![Task 2 workflow. Two visual analytics iterations linked by the Feedback loop edge.](../images/task2/task2_workflow.png)

**Task 2 workflow.** The first K-means fit and its visual diagnostics reveal differences tied to subreddit baselines. The **Feedback loop** edge leads to median centering and a new fit. The second set of visuals checks composition, profiles and membership against the first fit.

![Task 2 Figure 3. Subreddit assignment shares and cluster content-type composition.](../images/task2/task2_F3_composition.png)

**Figure T2.3.** (a) Row-normalized heatmaps show assignment for the ten subreddits whose absolute cluster shares differed most from the corpus shares, ranked by the sum of absolute differences. The same ten are shown after centering. For example, r/memes shifts from 99.5% A2 to a split of 53.2% B1, 17.9% B2 and 28.8% B3. The all-post subreddit AMI falls to 0.006. (b) The 100% stacked bars show content shares within clusters relative to the corpus mix. Text made up 12% of A2 and 36% of A3. The centered profiles have 25–28% text, and post-type AMI falls from 0.052 to 0.004. AMI measures association, with adjustment for chance. Content format and subreddit are related, so these composition changes do not identify independent content effects.

### Iteration 2. What changed after centering?

![Task 2 Figure 4. Before and after profiles, post flow, and validation in both spaces.](../images/task2/task2_F4_profiles_and_changes.png)

**Figure T2.4.** (a) All six profiles are summarized in the original units. Cell text shows raw medians and color shows mean standardized absolute features. A1 has 445 median comments, A2 has 76,645 median score and 12 median crossposts, and A3 has 2,173 median comments and a 0.84 median upvote ratio. (b) Both partitions are also profiled on common standardized centered features. B1 has lower relative comments, B2 combines elevated relative comments with below-baseline consensus and spread, and B3 combines higher relative score, comments and spread. (c) The transition heatmap records counts and percentages within each absolute cluster, joining on post ID. (d) Bars evaluate each partition in both feature spaces on the same 6,000 IDs. Each partition has a higher silhouette in its own geometry.

B2 and B3 have similar raw median comments (1,718 and 1,713). Their local profiles separate them. B2’s median upvote ratio is five percentage points below its subreddit baseline, and its median crosspost deviation corresponds to half the baseline on the crossposts-plus-one scale. B3’s median crosspost deviation corresponds to about 1.94 times its baseline on the same scale. These are summaries of per-post deviations from different community baselines. B1 has a median comment deviation equivalent to about 0.69 times its local baseline on the comments-plus-one scale.

Membership changed substantially. The cross-iteration ARI is 0.154. Even under the best one-to-one label match, 27,431 of 49,266 posts agree (55.7%). A3 moves mostly to B2 (69.4%). A2 splits mainly between B1 (51.3%) and B3 (40.7%). For example, r/memes post `jnwxws` has a score of 195,197, 795 comments and 14 crossposts. It moves from A2 to B1. Its comment count is below its subreddit’s top-list baseline and its crosspost count equals the local median. Assignment follows joint Euclidean distance across the four features.

The selected silhouette is 0.314 in the absolute geometry and 0.231 in the centered geometry. These scores describe separation using different distances. A comparison within one geometry holds the distances fixed. In absolute space the centered labels score 0.049, and in centered space the absolute labels score 0.031. The decrease in subreddit AMI addresses the stated objective of reducing association with community identity. Centering directly reduces location differences and can leave differences in shape, variability and sampling. With mean instead of median centering, ARI against the centered result is 0.851 and subreddit AMI stays near zero (0.004). Omitting crossposts yields ARIs of 0.571 and 0.604 against the respective absolute and centered fits, so assignments depend on including spread.

### Scope of inference

These profiles summarize the scored top tail of 50 subreddits as of the September 2024 collection. They reflect selection, time available for engagement to accumulate, and the geometry imposed by scaling and K-means. Seed ARI measures optimizer sensitivity on a fixed corpus. Generalization to new posts requires a separate check, and borderline posts remain uncertain. The absolute profiles summarize differences in observed totals. The centered profiles clarify differences within the sampled community top lists. Because observed comments enter both fits and the local baselines are estimated from the full descriptive corpus, these labels would leak the target if used as inputs to a comment-count estimator. The team’s supervised analysis should evaluate its own features and splits.

Supporting views and the figure-to-table map are in the [candidate and figure index](../images/task2/FIGURE_INDEX.md). The transformation and its validation are documented in the [feedback log](../task2_clustering/notes/feedback_log.md).
