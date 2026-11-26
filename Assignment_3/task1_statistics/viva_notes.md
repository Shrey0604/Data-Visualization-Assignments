# Person 1 viva notes

**What question did you test?** We compared the typical discussion of two content types among top posts from the same subreddit. The analysis is descriptive. We report the direction, magnitude, overlap and stability of the observed differences.

**What prompted the second iteration?** Figure 1 put link first in raw comments and text first relative to net score. Figure 2 showed that 108 of 200 cells were empty or had fewer than 20 posts. Some subreddits contributed to just one type. This motivated a pairwise comparison that explicitly shows where both types occur in usable numbers.

**What exactly is the estimate?** For a supported pair in a subreddit, take the first type’s median minus the second’s. Average the subreddit gaps using weights proportional to `n_a*n_b/(n_a+n_b)`. With a fixed total, more balanced cells receive more weight. A group of 20 and 100 posts gets a raw weight of 16.7. A group of 60 and 60 gets 30. The weighting uses only counts and makes no claim of inverse-variance optimality for medians.

**Why use medians and 20 posts per cell?** The distributions are skewed and include very large comment counts, so medians describe typical posts. The cutoff filters very small cells and is an analysis choice. Both 10 and 50 are checked. Each pair has its own eligible communities.

**Why plot three estimates?** Full pooling describes the original type mixes. Eligible pooling uses the same posts as the within-subreddit estimate but still pools each type. Then the matched summary combines the paired medians. Link versus text in raw comments changes direction at overlap restriction (+351 to −414), with a further change to −623 after matched aggregation.

**Was this Simpson’s paradox?** We describe the observed sign change and its stage. In the nine eligible communities, eight raw gaps favour text and one favours link. Different support and summarization both affect comparisons.

**What do the intervals quantify?** A fixed-support percentile bootstrap with 4,000 draws measures variation from independently resampling observed posts within each cell, assuming exchangeability within the cell. The intervals are per contrast, with no simultaneous coverage claim. Community selection, between-community generalization, score-based selection, causal effects and unmodelled dependence are outside the intervals.

**What was robust and what was fragile?** Text led link on normalized discussion in all nine eligible communities and the aggregate direction survived the sensitivity checks. Raw link minus video was −142 with an interval below zero, yet reached +68 when r/interestingasfuck was omitted. The same-era support analysis also gives a positive gap whether stratified or aggregated by subreddit on the same posts. Text versus video covers anime and travel only, and anime receives 84% of the weight.

**Does dividing by score control for popularity?** The ratio describes comments relative to a snapshot of net score. It differs from comparing posts at the same score and cannot be interpreted per upvote or viewer. Scores must be positive for this ratio. Preserve zero comment counts on both outcomes when scores are positive.

**What should the other tasks reuse?** The audited source identity and string post `id` are shared. The derived ratio can inform descriptive engagement profiles. A comment-estimation model must exclude both this ratio and the legacy `cpi` because they use the target.
