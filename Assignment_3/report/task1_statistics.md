# Task 1 · Does discussion differ by content type within subreddits?

Text posts had higher median discussion than links within most eligible subreddits on both measures. Full-corpus pooling gave links the higher raw comment median. The much smaller link–image gap after matching, and the sensitivity of the raw link–video gap, show why the answer depends on the pair, outcome and communities compared.

## Data and first iteration

The analysis uses the canonical A1 clean CSV, which contains 49,266 all-time top posts selected by net score from 50 subreddits. The posts were created from September 2011 through September 2024. The audit found 49,266 unique post IDs, no blank fields, eight zero comment counts, and positive net scores throughout. Every post contributes to both outcomes. The second outcome is the **per-post** ratio `1000 × num_comments / score`. It describes discussion relative to net score. Score is upvotes minus downvotes and serves as a denominator here. A post with zero or negative score would stay in the raw-count analysis and have a missing ratio.

![Figure 1. Pooled comment distributions by post type, in raw counts and relative to net score.](../images/task1/01_pooled_discussion.png)

**Figure 1. Pooled distributions.** Horizontal boxes compare medians and middle halves. The 5th–95th percentile whiskers show spread, and axes use a log(1 + value) display with original-unit labels. Links lead on median comments (1,467), followed by video (1,159), text (1,116) and image (755). Text leads relative to net score (55.4 comments per 1,000 net-score units), followed by link (38.3), video (18.5) and image (16.1). The different orders motivate retaining both outcomes. These distributions mix communities and the whiskers describe post-to-post variation.

![Figure 2. Heatmap of post counts for every subreddit and post type.](../images/task1/02_subreddit_coverage.png)

**Figure 2. Coverage for within-subreddit comparisons.** The heatmap shows exact cell counts and highlights cells with at least 20 posts. Of 200 cells, 65 are empty, 43 contain 1–19 posts, and 92 reach 20. Only 27 subreddits have at least two types that meet the cutoff. AskReddit contributes 987 text posts to Figure 1 and has no second type in the corpus. Image–link overlaps in 22 subreddits, while text–video overlaps in two. Empty cells describe the selected top-post lists and give no information about content outside those lists.

## Second iteration and uncertainty

For every pair and outcome, retain each subreddit with at least 20 usable posts in **each** type. Compute the two medians in that subreddit and subtract the second from the first. Aggregate the subreddit differences with normalized weights proportional to `n_a × n_b / (n_a + n_b)`. For a given total cell size, this weight is largest when both types have similar counts. When one type is rare, its count limits the weight. The cutoff and weighting are analysis choices. We check their influence below.

Figure 4 includes two pooled benchmarks. The first subtracts the two type medians in the full corpus. The second pools the eligible posts only. Comparing those benchmarks reveals how restricting the support changes the pooled difference. Comparing the second benchmark with the weighted within-subreddit estimate shows the change when the same eligible posts are summarized as matched differences. Pooled median differences and weighted averages of local median differences summarize different distributions. The three values are descriptive comparisons, with no causal decomposition.

The 95% percentile bootstrap intervals use 4,000 draws. Each draw resamples posts with replacement within every observed subreddit × type cell at its original size, recomputes the medians, and applies the fixed primary weights. Intervals show how the aggregate varies under within-cell resampling of these posts, treating posts within cells as exchangeable. Each interval covers a single contrast. They leave community selection, eligibility, score-based corpus selection and potential dependence between posts outside the uncertainty calculation. Breadth across communities is assessed using the coverage, sign counts, weight shares and sensitivity checks.

![Figure 3. Normalized median differences for each supported subreddit and content-type pair.](../images/task1/03_within_subreddit_differences.png)

**Figure 3. Where the gaps agree and vary.** A dot plot keeps one normalized difference visible per eligible subreddit and type pair. Text exceeds link in all nine eligible subreddits and image in all four. Image exceeds link in eight of 22, even though the weighted average favours link. The compressed scale beyond ±5 keeps small and large differences visible. Dots show observed differences with equal visual emphasis. They vary in support, and some pairs have few communities.

![Figure 4. Full and restricted pooled contrasts alongside weighted within-subreddit contrasts with bootstrap intervals.](../images/task1/04_pooled_vs_within.png)

**Figure 4. What changes on shared support.** Squares show full-corpus pooled differences, triangles show pooled differences from eligible posts, and circles and lines show within-subreddit weighted estimates and conditional 95% bootstrap intervals. For raw comments, link minus text moves from +351 to −414 on overlap and to −623 within subreddits. For normalized discussion, the link–image difference shrinks from 22.2 in the full corpus to 3.2 within subreddits, in favour of links. The text–video comparison covers only anime and travel, with anime carrying 84% of its weight. Its interval reflects resampling posts in those two communities.

| Pair (first minus second) | Eligible subreddits | Comments, weighted gap [95% interval] | Comments per 1,000 net-score units, weighted gap [95% interval] |
| --- | ---: | ---: | ---: |
| Image − Link | 22 | −110 [−145, −73] | −3.2 [−3.8, −2.6] |
| Image − Text | 4 | −1,395 [−1,611, −1,214] | −104.9 [−118.2, −94.4] |
| Image − Video | 11 | −275 [−343, −199] | −1.8 [−2.9, −0.8] |
| Link − Text | 9 | −623 [−709, −557] | −59.4 [−65.3, −53.9] |
| Link − Video | 11 | −142 [−214, −72] | +1.3 [+0.3, +2.6] |
| Text − Video | 2 | +2,072 [+1,791, +2,332] | +166.7 [+150.8, +185.6] |

## Sensitivity and interpretation

- **Varying weights and minimum cell size.** For text versus link, the raw text advantage is 628 comments with equal subreddit weight and 651 or 640 at thresholds of 10 or 50 per type. The corresponding normalized advantages are 54.5, 56.8 and 62.3. Support ranges from six to 12 subreddits across the cutoff checks. Text–video drops to anime alone at 50 per type.
- **Omitting one subreddit at a time.** The raw text advantage over link stays between 501 and 696 comments. The raw link-minus-video estimate spans −198 to +68, turning positive when r/interestingasfuck is removed. The primary raw link–video interval sits below zero because its bootstrap holds that community in the comparison.
- **Checking era overlap.** Require at least 10 usable posts of each type in the same subreddit and A1 creation-era bin, then apply the same weighting formula to the eligible subreddit–era differences. As a check, also combine the exact same posts by subreddit alone. For link minus text the raw gaps are −647 with era stratification and −654 using the same posts by subreddit. For link minus video they are +73 and +72. Since both are positive, the result shifts with the selected support in this check before era stratification contributes much.

The clearest result in this corpus is that the normalized text advantage over links persists within the eligible communities. Raw text also exceeds link in eight of nine of those subreddits. The varying overlap across pairs rules out a single within-community ranking shared by all 50 subreddits. Topic, era, moderation, audience and time available for comments can still differ among posts in the same subreddit. The ratio uses a snapshot of net score and does not equal a rate per viewer or voting exposure. These comparisons characterize a selected top-post corpus and do not establish what changing a post's format would do.

[Data contract and reproducible outputs](../task1_statistics/README.md) · [First-pass feedback log](../task1_statistics/feedback_log.md)
