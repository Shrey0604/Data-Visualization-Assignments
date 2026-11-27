# Task 3 demo segment: video script (about 3 min 10 s, about 430 spoken words)

**On screen:** one slide per beat, built from `task3_prediction/images/` (no new visuals needed). The **[cue]** lines say what to show or point at, and the quoted text is what to say. All numbers come from `logs/test_run_log.md` and `logs/feedback_log.md`.

---

**0:00–0:20 · Question** *[cue: title slide "How well do post characteristics estimate comments?"]*
"My part asks: if we know only what a post looks like when it is created (its community, content type, title, and when it was posted), how many comments did it get? The target is log comments. This is estimation *inside* the top-post corpus, not a forecast for ordinary posts."

**0:20–0:45 · Data handling** *[cue: appendix V02, then point at the split numbers]*
"We split 70/15/15, but not randomly. 1,142 posts share a title or a link with another post, sometimes across communities, so we grouped them. A copy can never sit in both training and test. Every one of the 50 communities is in every split. Score, upvote ratio and crossposts are excluded; they are outcomes, not characteristics."

**0:45–1:10 · Iteration 1** *[cue: Fig T3.1a, then T3.1b]*
"Three models plus baselines. The surprise: a linear Ridge model barely beats just looking up the community median, 0.674 against 0.693 RMSE. Gradient boosting reaches 0.635. So something learnable is missing from the linear model. The scatter shows that both models squeeze the extremes toward the middle."

**1:10–1:50 · Visual diagnosis** *[cue: Fig T3.2a → T3.2b → T3.3, pointing at the anime-text and NoStupidQuestions cells]*
"We visualised the residuals to find out what was missing. Over creation year, Ridge leaves a U-shape; boosting is flat. Shuffling *year* hurts boosting fifteen times more than Ridge. The heatmaps show the additive assumption breaking: text posts in r/anime get 2.7 times more comments than estimated, and in r/movies far fewer. And communities drift in opposite directions over time: personalfinance down, NoStupidQuestions up."

**1:50–2:00 · Not fixable** *[cue: Fig T3.2c]*
"One pattern we did *not* act on: both models under-estimate the biggest threads by the same amount. That is unexplained variance, not a missing feature."

**2:00–2:35 · Feedback loop** *[cue: Fig T3.0 (highlight the orange "Feedback loop" edge), then Fig T3.4a and T3.4b]*
"That is the feedback loop. Each inference became a transformation of the features: a year spline, a title spline, community-by-type and community-by-question cells, and a time trend per community. We fixed the rule before running: keep a block only if cross-validated error drops. All five passed, and four of them also help on validation. The second-iteration Ridge closes 77% of the gap to boosting, and the year U-shape is gone."

**2:35–3:00 · Frozen test** *[cue: Fig T3.5a, then T3.5c]*
"We froze everything and touched the test set once. Ridge v2: 0.638, against 0.663 for v1, a difference whose confidence interval excludes zero. Boosting stays slightly ahead at 0.629. Typical error is about 390 comments on a median post of 1,110. Text posts are the hardest."

**3:00–3:10 · Takeaway** *[cue: Fig T3.4d]*
"In short: community explains most of it; content type and timing matter differently in each community; and no creation-time feature can tell you which top post becomes a huge discussion."

---

*Hand-off line to the next segment:* "…which is exactly the kind of structure the clustering and statistics segments describe from the other side."
