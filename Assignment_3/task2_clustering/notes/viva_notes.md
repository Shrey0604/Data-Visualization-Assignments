# Task 2 viva notes

**What is the contribution?** A1 clustered 50 subreddit summaries. A2 bundled a 2,000-post parallel-coordinate sample on seven axes. A3 models approval, discussion, consensus and spread across all 49,266 individual posts, diagnoses the impact of subreddit baselines, then reruns the visual analytics workflow in a relative representation.

**What do the inputs measure?** Score is net approval. Comment count is discussion volume. Upvote ratio is the fraction of votes cast as upvotes. Crossposts are a record of observed spread across subreddits. We use natural `log1p` for the three counts and then standardize feature scales. We leave the ratio in proportion units before scaling. The log compresses count tails and preserves zeros. Because `cpi` combines score and comments already in the feature matrix, including it would increase their influence.

**Why include crossposts at ρ = 0.65 with score?** It captures spread with only 0.10 association with upvote ratio and 0.33 with comments. A2 has median 12 crossposts compared with 2 for the more discussion-heavy A3. We checked its effect directly. Dropping it changes the fits materially, with ARI 0.571 absolute and 0.604 centered. Unit variances balance marginal scales while correlation still contributes to the shape of distances.

**Why K-means and why k=3?** Four standardized continuous features support a Euclidean centroid summary. Both k=2 fits mainly divide posts along overall count magnitude. At k=3, the centroids distinguish a combined low-consensus/high-discussion pattern from a high-spread pattern, with all clusters above 22%. Silhouette is close at k=2 and k=3, and centered mean seed ARI is 0.939 at k=2 versus 0.983 at k=3. k=4 reduces separation, and centered k=5 and k=6 each isolate about 0.5% of posts. K-means imposes hard partitions and favors compact groups.

**Could the PCA have found the groups?** PCA is fitted for display after K-means. The absolute plot retains 81.9% of variance and the centered plot 70.3%. Each uses the components of its own four-dimensional input. K-means and silhouette use all four features.

**What evidence triggered feedback?** Between-subreddit means account for 87.6% of log-score and 62.9% of log-comment variance. Over 99% of r/memes went to A2. Subreddit AMI across the full corpus was 0.180. Centering replaces the question about totals with one about where each post sits relative to its community’s observed top-list baseline.

**How should I interpret a centered feature?** Subtract the sample median after transforming. For a count, exponentiate the resulting deviation to get the fold difference on the count-plus-one scale. For vote ratio, a deviation of −0.05 is five percentage points below the local median. The final scaler centers and scales each deviation column over all posts for fitting.

**What is the main finding?** Relative to their own community, heavily discussed top posts are either contested (more comments, much lower upvote ratio) or widely shared (more score, comments and crossposts). Both groups have about 1,700 median comments, so absolute counts cannot separate them.

**Isn’t the AMI drop automatic?** Yes. Subtracting subreddit medians is designed to remove community location, so AMI falling from 0.180 to 0.006 only confirms the transform worked. The finding is the B2/B3 distinction.

**What did centering accomplish?** The subreddit AMI falls to 0.006. About 69.4% of A3 becomes B2, and A2 splits mostly among B1 and B3. B2 and B3 have similar raw median comment counts but their centered consensus and spread differ. Centering can leave community differences in variance or distribution shape. Mean rather than median baselines give 0.851 ARI with the centered partition and AMI 0.004.

**Why can’t I call the new clusters better?** The silhouette is 0.314 absolute and 0.231 centered. These summarize different distance matrices. Under one fixed geometry the paired checks favor the fit optimized in that space. Centering better serves the chosen objective of lower community association. The second fit is more overlapping while being highly repeatable across initialization seeds.

**What are ARI and AMI here?** ARI compares two partitions of the same post IDs, is invariant to label permutations, and adjusts for chance. Seed ARI assesses sensitivity on the same data. Cross-iteration ARI is 0.154. AMI measures association between cluster and an observed categorical field, accounting for chance. Subreddit AMI quantifies how informative those labels are about one another in this corpus.

**Does post age matter?** Yes, for crossposts. Crossposting arrived in late 2017, so 69–92% of 2014–2017 posts have zero crossposts versus 7–20% later, and median upvote ratio rises from 0.89 to 0.91–0.93. B2 held 61% of pre-2018 posts, and centered labels were fifteen times more associated with period (AMI 0.087) than with subreddit. Recomputing baselines within subreddit × period (pre-2018 / 2018+) drops period AMI to 0.0004. The contested profile survives (C2: +0.65 z comments, −1.63 z upvote ratio) but its low spread shrinks from −0.86 to −0.25 z. 75% of B2’s 2018+ posts stay contested. Seed ARI 0.986, silhouette 0.242, ARI to B 0.530.

**Why only two periods?** Crossposting is a single platform change, and finer splits make small cells: already five of 98 subreddit × period cells have fewer than 20 posts.

**How far can we generalize?** The corpus comprises high-scoring posts from 50 communities. Posts had different amounts of time to accumulate engagement before the September 2024 snapshot. External validity and future-post performance require new data. A3 profiles use observed comment count, so feeding these labels to the prediction task would disclose information about its target.
