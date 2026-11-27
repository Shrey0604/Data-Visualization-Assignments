# Task 3 feedback log — from first-iteration evidence to the second iteration

All numbers below are read from files in `outputs/tables/` (named in brackets).
Feedback decisions used **development data only**: training out-of-fold (OOF)
residuals from 5-fold grouped CV, and the validation split. The test split was
not loaded until the specification had been frozen (`outputs/models/frozen_spec.json`).

Residual convention: **observed − estimated** on the log1p scale. A residual of
+0.69 means the post drew about 2× more comments than estimated.

---

## 1. Initial figures and what they showed

| ID | Figure (iteration 1) | Observation | Source table |
|---|---|---|---|
| O1 | Fig_T3_1a | Validation RMSE (log): global median 1.132, subreddit median 0.693, **Ridge v1 0.674**, **HGB 0.635**. Ridge v1 adds only 0.019 over a subreddit-median lookup; HGB adds 0.058. | `iter1_val_metrics.csv` |
| O2 | Fig_T3_2b | Permutation importance on validation: shuffling **year** raises HGB's RMSE by 0.060 but Ridge's by only 0.004 (×15). For **title length** the gap is ×33 (0.013 vs 0.0004), and for **question mark** ×3 (0.020 vs 0.0065). | `fig_T3_2c_permutation_importance.csv` |
| O3 | Fig_T3_2a | Ridge v1 mean residual by creation year forms a **U**: +0.21 (2014), +0.22 (2015), −0.06 to −0.09 (2018–2020), +0.17 (2022). The 95% CIs exclude 0 for 2014–16, 2018–20 and 2022. HGB's residuals stay within ±0.03. | `fig_T3_2a_resid_by_year.csv` |
| O4 | Appendix V07 | Ridge v1 residual vs title-length decile: −0.08 for the shortest titles (≤ 28 chars), up to +0.03 mid-range, −0.02 for the longest. Small but systematic; HGB is flat. | `fig_T3_2b_resid_by_title_len.csv` |
| O5 | Fig_T3_3a/b | Subreddit × post-type cells (n ≥ 30): **9 of 86** Ridge cells have mean \|residual\| ≥ 0.2 (anime-text +0.99, movies-text −0.55, television-text −0.52, interestingasfuck-video +0.48, listentothis-text +0.45). HGB: **0 of 86**. | `fig_T3_3ab_cells_sub_x_type.csv` |
| O6 | Fig_T3_3c | Subreddit × era cells: **42 of 203** Ridge cells have mean \|residual\| ≥ 0.2, with opposite drifts. Art runs +0.50 → −0.81 from 2017-18 to 2022-24; NoStupidQuestions runs −0.73 → +0.68. | `fig_T3_3c_cells_sub_x_era.csv` |
| O7 | (table) | The question-mark effect depends on community. askscience non-question posts −0.49, books question posts −0.37, history question posts −0.18 (Ridge, n ≥ 30). | `iter2_cell_diagnostics.csv` (subreddit × question, 3 of 60 cells ≥ 0.2) |
| O8 | Fig_T3_2c | Residual vs **observed** decile rises from −0.63 to +0.75 for Ridge and from −0.52 to +0.67 for HGB. The two curves are nearly identical. | `fig_T3_2d_resid_by_target_decile.csv` |

## 2. Inferences drawn

- **E1 (from O2, O3).** The year effect is non-monotone. A single linear `year_frac` term cannot represent it, and HGB's advantage on `year` comes from this curvature.
- **E2 (from O2, O4).** Title length acts non-linearly, but the effect is an order of magnitude smaller than year.
- **E3 (from O1, O5).** The additive "subreddit + post type" assumption is wrong for specific communities. Post type means different things in different communities: text posts in anime are discussion threads, while text posts in movies/television are announcement-style.
- **E4 (from O7).** A question mark signals discussion only in some communities.
- **E5 (from O6).** Each community's all-time list ages differently: the comment level of its top posts drifts at a different rate across eras. This matches the A1 finding F8 that lists age at different speeds.
- **E6 (from O8).** The shrinkage toward the middle is shared by a linear and a tree model. It is the expected behaviour of a conditional-mean estimator when about 32% of variance is unexplained, not a missing feature. **No transformation is applied for E6.** It is reported as a limitation.
- **Not acted on.** Hour, weekday and month carry almost no signal: HGB permutation importance ≤ 0.0022 for each sin/cos pair, and the OOF residual by hour and weekday stays within ±0.07 (candidate V23). Adding interactions with them was not justified.

## 3. Transformation (the feedback edge)

The **feature representation** of the linear model was transformed, one evidence-linked block at a time. All blocks are fitted on training rows only, inside the scikit-learn pipeline:

| Block | Evidence | Implementation |
|---|---|---|
| year spline | E1 | cubic B-spline on `year_frac`, 6 knots at training quantiles, linear extrapolation |
| log-title spline | E2 | cubic B-spline on `log1p(title_len)`, 6 quantile knots |
| subreddit × post type | E3 | one-hot of the `subreddit|post_type` key; cells with < 20 training posts pooled, unseen cells fall back to the main effects |
| subreddit × question | E4 | one-hot of the `subreddit|is_question` key, same pooling rule |
| subreddit × year slope | E5 | one standardised `year_frac` column per subreddit (a community-specific linear trend) |

**Acceptance rule, declared before running.** Blocks are added cumulatively in the order E1→E5. A block is kept only if the 5-fold grouped-CV RMSE on the training split improves by ≥ 0.001. Validation then confirms the result with a paired bootstrap, but it is not used to choose blocks. Ridge's α is retuned on training CV at every step.

**HGB was not transformed.** Its diagnostics show none of E1–E5, so there was no evidence-motivated change to make. It is carried forward unchanged as the non-linear reference. This is deliberate and is not a missed step.

## 4. Second-iteration result (development data) — `iter2_ablation.csv`

| Step | α | grouped-CV RMSE | Δ CV | val RMSE | Δ val vs v1 [95% paired CI] | kept |
|---|---|---|---|---|---|---|
| Ridge v1 | 1 | 0.6709 | — | 0.6744 | — | — |
| + year spline (E1) | 0.01 | 0.6646 | −0.0063 | 0.6658 | −0.0086 [−0.0109, −0.0064] | yes |
| + title spline (E2) | 0.01 | 0.6634 | −0.0013 | 0.6658 | −0.0087 [−0.0111, −0.0062] | yes |
| + subreddit × type (E3) | 0.1 | 0.6560 | −0.0073 | 0.6586 | −0.0158 [−0.0213, −0.0109] | yes |
| + subreddit × question (E4) | 1 | 0.6546 | −0.0014 | 0.6573 | −0.0172 [−0.0227, −0.0123] | yes |
| + subreddit × year slope (E5) | 1 | 0.6409 | −0.0138 | **0.6442** | **−0.0302 [−0.0370, −0.0237]** | yes |

- Ridge v2 validation R² (log) is 0.675, against 0.644 for v1 and 0.684 for HGB. Iteration 2 closes **77%** of the v1-to-HGB gap.
- The title spline barely moves validation RMSE (−0.0001 on top of the year spline). It passed the CV rule by 0.0003 and was kept, as the rule requires. Its effect is honestly small.
- Before/after diagnostics (Fig_T3_4b, appendix V15). The year U-shape disappears (Ridge v2 within ±0.09, and within ±0.04 for 2016–2022). Subreddit × era cells with \|mean\| ≥ 0.2 fall from 42 to 11 (HGB: 3). **Caveat:** the subreddit × type and subreddit × question cell counts drop to 0 *partly by construction*, because v2 now has a parameter for those cells. The held-out validation gain in the table above is the real test of that change.
- Iteration 2 is not uniformly better. On validation it improves 44 of 50 subreddits; **AskReddit gets worse** (+0.053 RMSE), as do relationship_advice and science slightly (`appx_val_rmse_change_by_subreddit.csv`).
- New knowledge (Fig_T3_4c/d). Holding community fixed, Ridge v2 places posts created in 2014–16 +0.37 to +0.60 log units above the 2020 trough (≈ 1.4–1.8× more comments; HGB agrees at +0.36 to +0.49). The effect partly rebounds in 2021–23 and falls again for the youngest posts. Community-specific trends are large: Art's top posts carry progressively fewer comments relative to its baseline, NoStupidQuestions' progressively more.

- **Post-hoc caveat (added 27 Nov 2026, after the test run; no model was refitted).** The r/Art trend above is a collection artefact. Task 2 found 257 r/Art posts from 31 Aug 2023 onward far below the rest of that list. Without them, Art's Ridge v1 OOF residual is flat (+0.42 to +0.56 per era), and Ridge v2's 2023 residual is −0.01 rather than −0.08. Excluding r/Art, 38 of 199 era cells still reach \|mean\| ≥ 0.2, so E5 stands. HGB's 2023.5 dip in Fig_T3_4c is driven by the same block (99 of 263 training posts from the second half of 2023).

## 5. Frozen comparison on test (`logs/test_run_log.md`)

The specification was frozen and refitted on train + validation, then evaluated once on test (n = 7,389). Ridge v2 − Ridge v1: ΔRMSE −0.025 [−0.032, −0.018]. Ridge v2 − HGB: +0.0085 [+0.003, +0.014]. The direction and size of every validation conclusion held on test.

## 6. What the feedback loop did NOT fix

- **Shrinkage of extremes (E6).** It is unchanged in iteration 2 and on test (appendix V09t).
- **Residual community × time structure.** 11 of 203 subreddit × era cells remain at ≥ 0.2. HGB's flatter, step-like within-community curves suggest the drift is not linear. Per-community splines were **not** tried: with about 700 training posts per community and up to 5 eras, they would mostly fit noise. This is listed as future work rather than run after seeing the test data.
