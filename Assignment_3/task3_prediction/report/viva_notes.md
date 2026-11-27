# Task 3 viva notes (Person 3: supervised regression)

Short answers, each with the number to quote and the file it comes from.

## Design choices

**Why log1p(num_comments)?** Counts are heavily skewed (skewness 7.1, max 73,733). The log makes the target near-symmetric (−0.21) and errors relative: missing by 100 comments matters more on a 200-comment post than on a 20,000-comment one. log1p keeps the 8 zero-comment posts. *(preprocessing_log.md)*

**Why not use score? It would predict comments much better.** Score is net score (not upvotes) and is an outcome determined at the same time as comments. It is not known when the post is created. Our question is what *post characteristics* tell us, so score, upvote ratio and crossposts are excluded, along with cpi, which is computed from comments. Using them would answer an easier, different question.

**Why a grouped split?** 1,142 posts in 513 groups share a title or external URL (183 groups cross subreddits). With a random split, near-copies would land in training and test and inflate the scores. `tests/test_task3.py` asserts that no group straddles splits.

**Why stratify by subreddit?** Subreddit is the strongest predictor. Stratifying guarantees all 50 communities in every split (test share 14.8–15.2%), so the test score represents every community.

**What population does the test score represent?** Unseen top posts from the *same* 50 communities and the *same* 2011–2024 period. It does not cover new communities, future posts, or non-top posts.

**How did you avoid test leakage?** (1) All preprocessing is fitted inside pipelines on training rows. (2) Hyper-parameters are tuned by grouped CV within training. (3) Feedback decisions use OOF and validation only. (4) `frozen_spec.json` is written before the test is read. (5) Step 05 runs once; rerunning reproduces it exactly.

**Why Ridge?** It is interpretable: each coefficient is a named effect. With 50 one-hot communities plus interaction cells, L2 regularisation stabilises rarely populated levels. α was chosen by grouped CV (α = 1 for both v1 and v2).

**Why HistGradientBoosting as the non-linear model?** It captures interactions and curvature without specifying them, handles categorical splits natively, is fast on 35k rows, and early stopping limits overfitting. Its role is to *reveal* what the linear model misses.

**Why the two median baselines?** The global median is the floor. The subreddit median shows what "knowing the community" alone gives (test R² 0.633), and that turns out to be most of the achievable signal.

## The feedback loop

**What was the feedback?** Residual visualisations from iteration 1 (U-shape over year; 9/86 subreddit × type cells and 42/203 subreddit × era cells with |mean| ≥ 0.2; a ×15 importance gap on year) led to inferences E1–E5. Those led to a transformation of the feature representation (splines plus interaction cells). Iteration 2 was then visualised again (ablation, before/after residuals, learned effects).

**Isn't adding features just tuning?** Each block was tied to a specific visual finding, and a keep/drop rule was declared before running (ΔCV-RMSE ≤ −0.001 on training). Validation confirmed the result with paired CIs but did not choose. We also *refused* to act on one finding (E6, shrinkage), because the evidence showed it was not a feature problem.

**Why didn't you transform HGB too?** Its diagnostics showed none of E1–E5. There was no evidence to act on, and changing it anyway would be tuning without a reason.

**Did the cell heatmaps improve only by construction?** Partly, yes, and we say so. v2 has parameters for those cells, so OOF cell means shrink. The honest test is held-out validation (−0.030 RMSE, CI [−0.037, −0.024]) and test (−0.025, CI [−0.032, −0.018]).

**Was iteration 2 better everywhere?** No. On validation, 44 of 50 communities improved, but AskReddit worsened (+0.053), and relationship_advice and science slightly. On test, 41 of 50 improved. The title spline added essentially nothing on validation.

## Results

**Headline test numbers (log RMSE, n = 7,389):** global median 1.123, subreddit median 0.680, Ridge v1 0.663, **Ridge v2 0.638**, HGB 0.629. R²: 0.651 → 0.677 vs 0.686.

**In comments?** Ridge v2 MAE is 911 comments (HGB 889), and the median absolute error is about 393 (HGB 382), for a median post of 1,110 comments. On the count scale the v1→v2 improvement (938 → 911) has overlapping unpaired CIs, so it is modest.

**Why is MAE in counts so large compared with MedAE?** A few threads have tens of thousands of comments. Errors there dominate the mean. That is also why count-scale RMSE (about 2,150) is not used for decisions.

**What do the confidence intervals mean?** Variation of the score if we had drawn a different set of held-out posts from the same corpus (row bootstrap, 2,000 resamples, paired across models). They do **not** include refitting variability, split-seed variability, or anything about other communities or periods.

**What did the model learn about time?** Holding community fixed, posts from 2014–16 sit +0.37 to +0.60 log units above the 2020 trough (≈ 1.4–1.8×). HGB agrees independently. Each community trends differently: NoStupidQuestions rises by about 1.7 log units over 2018–2023, while personalfinance falls by about 1.0 over 2016–2022. The causal reading is confounded (survivor selection into all-time lists, accumulation time, platform growth); we report an association only.

**Why can't any model get the biggest threads?** Both models under-estimate the top decile by about +0.7 log units and over-estimate the bottom decile by about −0.5 to −0.6. With about 32% of variance unexplained, a conditional-mean model must shrink toward the middle. Whatever makes a top post a mega-thread is not in these characteristics.

**Which content type is hardest?** Text (test RMSE about 0.70); video is easiest (about 0.55). Iteration 2 helped image (0.633 → 0.594) and text (0.735 → 0.698) the most; on text, Ridge v2 effectively matches HGB (0.698 vs 0.696).

## Possible challenges

- *"Your R² of 0.68 is mostly the subreddit."* Correct, and it is a finding (I1): the community explains most of it. The interesting part is the remaining structure and its community-specific shape.
- *"Hour of day should matter."* Timestamps are UTC (mixed time zones), and within top posts the hour adds nothing: HGB importance is ≤ 0.0022 per sin/cos pair, and residuals stay within ±0.07 by hour (candidate V23).
- *"Why not per-community splines for time?"* About 700 training posts per community spread over up to 5 eras would mostly fit noise. We noted it as future work and did not try it after seeing the test results.
- *"The CIs in Fig T3.1a / T3.5a overlap, so how can one model be better?"* Those are separate (unpaired) intervals for each model. Every model is scored on the same posts, and most of the width comes from which posts happen to be in the sample, which affects all models alike. The paired bootstrap removes that shared part: HGB − Ridge v1 = −0.039 [−0.046, −0.032] on validation, and Ridge v2 − Ridge v1 = −0.025 [−0.032, −0.018] on test. Both exclude 0.
- *"Why not a time-based split?"* Our question is retrospective estimation inside a fixed corpus, not forecasting, so the test set must represent every community and era (stratified by subreddit). A time-based split would answer a different question ("does this extrapolate to later posts?") and would mix that with the accumulation-time effect: recent posts have had less time to collect comments (A1 F5). We state the population explicitly as interpolation within 2011–2024.
- *"Your r/Art trend falls 2.7 log units. Is that real?"* No, and we flag it. Task 2 found 257 r/Art posts from 31 Aug 2023 onward that sit far below the rest of that list, a collection artefact. Without them, Art's Ridge v1 residual is flat (+0.42 to +0.56 in every era). They also cause HGB's dip at 2023.5: 99 of the 263 training posts from the second half of 2023 are this block. E5 does not rest on Art: 38 of the 199 non-Art era cells still reach \|mean\| ≥ 0.2. We did not drop the posts and refit, because the test run had already happened.
- *"Is 0.0085 RMSE between Ridge v2 and HGB meaningful?"* It is statistically non-zero (paired CI [0.003, 0.014]) but practically small: about 22 comments of MAE. We prefer Ridge v2 for explanation and HGB for raw accuracy.

## Where things are

- Code: `task3_prediction/src/01…07*.py`, and `run_all.py` to run everything.
- Split manifest: `outputs/split_manifest.csv`. Frozen spec: `outputs/models/frozen_spec.json`.
- Predictions: `outputs/predictions/` (iteration-1 val and OOF, iteration-2 val and OOF, test).
- Logs: `logs/preprocessing_log.md`, `logs/feedback_log.md`, `logs/test_run_log.md`.
- Figure index: `report/figure_index.md`.
