## Task 2. Post-level engagement profiles

**Sidhanth Prabhu (BT2024027)**

**Question.** Among Reddit’s all-time top posts, which combinations of approval, discussion, consensus and spread recur, once each post is judged against its own community?

**Answer.** Measured against their own subreddit’s top list, heavily discussed posts split into two distinct kinds. **Contested** posts draw more comments than their community’s typical top post but have a much lower upvote ratio. **Widely shared** posts draw more comments *and* more score and crossposts. Raw comment counts cannot tell them apart: both groups have a median of about 1,700 comments (1,718 and 1,713). A third, **quieter** group sits below its community baseline on discussion. A post-age check shows that the contested group’s low spread was largely an artefact of posts made before crossposting existed, but its high-discussion, low-consensus core survives period-matched baselines.

A1 clustered 50 subreddit summaries. A2 bundled a 2,000-post sample on seven axes. Here every one of the 49,266 posts is a unit of analysis. [A1 report](../../../Assignment_1/report/report.md) · [A1 report PDF](../../../Assignment_1/report/DV_Assignment_1.pdf) · [A2 bundling implementation](../../../Assignment_2/infovis/common/a1_preprocess.py)

### Iteration 1. Absolute engagement

The canonical A1 CSV has 49,266 unique IDs across 50 subreddits and four content types, with no missing engagement values. We model four features: `log1p(score)` for net approval, `log1p(num_comments)` for discussion, `upvote_ratio` for consensus and `log1p(num_crossposts)` for spread. The logs compress long count tails and keep the eight zero-comment and 10,683 zero-crosspost posts. Each column is standardized to unit variance for Euclidean K-means. We leave out A1’s `cpi`, because it reuses score and comments and would double their weight. Subreddit and post type are kept only for diagnostics. [Canonical CSV](../../../Assignment_1/data/processed/reddit_top_posts_clean.csv)

![Task 2 Figure 1. Engagement feature correlations and between-subreddit variance shares.](../images/task2_F1_feature_evidence.png)

**Figure T2.1.** (a) Spearman correlations between the four inputs. Score and crossposts are related (ρ = 0.65), so we later test a fit without crossposts. Crossposts are almost unrelated to upvote ratio (ρ = 0.10), so they add a separate dimension. (b) Share of each feature’s variance that lies between subreddit means. Before centering, subreddit alone explains 87.6% of log-score and 62.9% of log-comment variance.

We fitted K-means for *k* = 2 to 6 with ten starts each. Stability is the adjusted Rand index (ARI) between the seed-0 fit and nine reruns. Silhouette is computed on three fixed 6,000-post samples, reused in both iterations. At *k* = 2 both fits simply split low from high engagement. At *k* = 3 a discussion-heavy, low-consensus group appears next to a high-spread group, and the smallest cluster still holds at least 22.6% of posts. Silhouette is nearly the same for *k* = 2 and 3, and drops at *k* = 4. In the centered space, *k* = 5 and 6 each create a cluster of about 0.5% of posts. We used *k* = 3 in both iterations so the partitions are comparable.

| Representation | *k* = 2 silhouette | *k* = 3 silhouette | *k* = 3 mean / min seed ARI | *k* = 3 sizes |
| --- | ---: | ---: | ---: | --- |
| Absolute | 0.314 | 0.314 | 0.997 / 0.991 | 17,816 · 20,315 · 11,135 |
| Subreddit-relative | 0.232 | 0.231 | 0.983 / 0.963 | 23,372 · 12,147 · 13,747 |

Silhouette values use the seed-732 sample.

![Task 2 Figure 2. K-means validation by k and paired PCA views of the selected partitions.](../images/task2_F2_model_and_pca.png)

**Figure T2.2.** (a) Silhouette, smallest-cluster share and seed ARI by *k*. Rings mark the chosen *k* = 3. Bands show the range across silhouette samples and between minimum and mean seed ARI. The centered fit is more stable at *k* = 3 (mean ARI 0.983) than at *k* = 2 (0.939). (b–c) Every post projected onto the first two principal components of each space, colored by its K-means cluster. These views keep 81.9% (absolute) and 70.3% (centered) of the variance. PCA is for display only. Clustering uses all four dimensions.

The three absolute clusters are **A1 lower-volume** (median 445 comments), **A2 high-score, high-spread** (median score 76,645, 12 crossposts) and **A3 discussion-heavy** (median 2,173 comments, upvote ratio 0.84).

### Feedback decision

The absolute clusters largely sort communities rather than posts. Over 99% of r/listentothis posts fall in A1 and over 99% of r/memes posts in A2. Cluster and subreddit share an adjusted mutual information (AMI) of 0.180. Together with Figure T2.1b, this shows that “high engagement” in iteration 1 mostly means “from a big, high-scoring subreddit”. We kept the absolute partition for questions about raw totals, and changed the reference point for iteration 2.

**Transformation.** For each feature, we subtract the median of that feature among posts in the same subreddit, then standardize the four deviation columns again. For a logged count, the deviation is a log fold change against the community’s typical top post. For upvote ratio, it is a difference in proportion. The median resists count tails, and the shift preserves the order of posts within each subreddit.

![Task 2 workflow. Two visual analytics iterations linked by the Feedback loop edge.](../images/task2_workflow.png)

**Task 2 workflow.** Iteration 1 fits K-means on absolute features and inspects it visually. The observed community dominance leads, through the **Feedback loop** edge, to median centering, a refit and a second round of visual checks, including the post-age check.

![Task 2 Figure 3. Subreddit assignment shares and cluster content-type composition.](../images/task2_F3_composition.png)

**Figure T2.3.** (a) Cluster shares for the ten subreddits that departed most from the corpus mix in iteration 1, shown before and after centering. r/memes moves from 99.5% A2 to 53.2% B1, 17.9% B2 and 28.8% B3. (b) Content-type mix within each cluster. A2 is 12% text and A3 is 36% text. After centering, all three groups have 25–28% text.

Centering is designed to remove subreddit location effects, so subreddit AMI falling from 0.180 to 0.006 confirms that the transformation worked. It is not a finding in itself. The findings come from what the new groups look like.

### Iteration 2. Engagement relative to the community

![Task 2 Figure 4. Before and after profiles, post flow, and validation in both spaces.](../images/task2_F4_profiles_and_changes.png)

**Figure T2.4.** (a) Raw medians for all six clusters, colored by mean standardized absolute features. (b) The same clusters described by their deviations from community baselines. (c) How the same post IDs move from absolute to centered clusters. (d) Silhouette of each partition in each feature space, on the same 6,000 posts.

The three centered clusters are:

- **B1 quieter** (23,372 posts). Fewer comments than the community’s typical top post (median about 0.69 times the local baseline on the comments + 1 scale) and slightly higher consensus.
- **B2 contested** (12,147). More comments than the baseline (+0.45 z) together with clearly lower consensus (−1.10 z, a median upvote ratio five points below its community) and fewer crossposts (−0.86 z).
- **B3 widely shared** (13,747). Above baseline on score (+0.85 z), comments (+0.69 z) and crossposts (+0.78 z, a median of about 1.94 times the local baseline).

B2 and B3 have nearly identical raw median comments (1,718 and 1,713). In absolute space they are indistinguishable on discussion. Only the community-relative view shows that one group is debated and the other is broadly endorsed and shared.

Membership changed substantially (cross-iteration ARI 0.154). Even under the best one-to-one label match, only 55.7% of posts keep the same group. Most of A3 (69.4%) becomes B2, while A2 splits between B1 (51.3%) and B3 (40.7%). For example, r/memes post `jnwxws` has a score of 195,197 but 795 comments, below the r/memes top-list median of 904. It moves from A2 (high absolute engagement) to B1 (quieter than its community).

### Time check. Does post age drive the profiles?

The corpus spans 2011–2024, and 17.8% of posts predate 2018. Two platform changes affect the inputs. Crossposting became widely available in late 2017, so 69–92% of posts from 2014–2017 have zero crossposts, against 7–20% from 2018 on. Median upvote ratio also rises from 0.89 before 2018 to 0.91–0.93 afterwards. Subreddit centering cannot remove these effects, because each subreddit’s list mixes old and new posts.

![Task 2 Figure 5. Post-age effects on crossposts, upvote ratio and the centered profiles.](../images/task2_F5_time_check.png)

**Figure T2.5.** (a–b) Zero-crosspost share and median upvote ratio by year posted. The shaded years are before 2018; 2011–2013 hold only eight posts and are omitted. (c) Share of each period’s posts in each cluster, under subreddit baselines (B) and subreddit-by-period baselines (C). (d) Cluster centroids in each fit’s own standardized space.

The check finds a real confound. B2 holds 61% of pre-2018 posts but only 17% of later ones. 43.8% of B2 predates 2018, against 17.8% of the corpus. The centered labels are about fifteen times more associated with period (AMI 0.087) than with subreddit (0.006). Among pre-2018 B2 posts, the crosspost deviation is −1.41 z, compared with −0.44 z after 2018. The low spread that partly defines B2 is mostly an old-post effect.

To correct for this, we recomputed every baseline as the median within each subreddit **and** period (pre-2018 or 2018+), then refitted K-means with *k* = 3. Period AMI falls to 0.0004 and subreddit AMI stays near zero (0.005). Each period now has the same cluster mix: 49–52% C1, 17% C2 and 31–34% C3. The refit is stable (mean seed ARI 0.986) and separates about as well (silhouette 0.242).

The profiles survive in a sharper form. **C2 contested** (8,239 posts) keeps high relative discussion (+0.65 z) and low consensus (−1.63 z, median upvote ratio 0.83), but its crosspost deficit shrinks to −0.25 z. **C3 widely shared** keeps elevated score, comments and spread. B1 and B3 are stable: 89.7% and 87.0% of their posts stay in C1 and C3. Only 54.2% of B2 stays in C2, and 69% of the posts that leave predate 2018. Among B2 posts from 2018 onward, 75% remain contested. ARI between B and C is 0.530. The contested-versus-shared distinction is real. B2’s low spread was not.

### Validation and sensitivity

The selected silhouettes are 0.314 in absolute space and 0.231 in centered space. These are modest, so the clusters are best read as regions of a continuous distribution rather than sharply separated types. The two values use different distances and cannot be compared directly. Within one geometry, each partition scores higher than the other partition (Figure T2.4d). In the appendix, centering on means instead of medians gives ARI 0.851 with the main centered fit (subreddit AMI 0.004). Dropping crossposts gives ARIs of 0.571 (absolute) and 0.604 (centered). Spread therefore matters to membership, which is why the period check above was necessary.

### Scope of inference

These profiles describe the top tail of 50 subreddits as collected in September 2024. They reflect which posts made each top list, how long each post had to accumulate engagement, and the geometry imposed by scaling and K-means. Subreddit-by-period cells range from 4 to 984 posts, and five of the 98 cells hold fewer than 20, so those baselines are noisy. Seed ARI measures optimizer sensitivity on this fixed corpus, not generalization to new posts. Observed comments enter both fits, and the baselines use the full corpus. These labels would therefore leak the target if used as inputs to Task 3’s comment-count model.

Supporting views and the figure-to-table map are in the [figure index](../images/FIGURE_INDEX.md). The transformation and its checks are logged in the [feedback log](../notes/feedback_log.md).
