# Task 3 — index of candidate analytical views

**Counts.** 24 candidate views were generated (V01–V24, plus V09t, a test-split repeat of V09). **12 views** are in the main report, arranged in **5 numbered analytical figures** (Fig T3.1–T3.5) plus the workflow diagram (Fig T3.0, which is not an analytical view). **10** are in the appendix and **2** were omitted. Two further ideas were considered but not generated (bottom of table).

The main report holds 12 views rather than 8–10 because the brief explicitly requires each of the following: observed-vs-estimated plots, residuals by community, content type and target range, an evidence-linked second iteration, and test metrics on both the log and the original count scale. Each of the 12 answers a different question.

Every PNG is in `task3_prediction/candidates/`. Main-report figures are also in `task3_prediction/images/`, and appendix views in `task3_prediction/images/appendix/`. The *Data* column names the CSV that reproduces the view (`outputs/tables/` unless stated otherwise).

| View | Question it answers | Status | Location | Selection reason | Data |
|---|---|---|---|---|---|
| V01 | Why model log1p(comments) rather than raw counts? | Appendix | `appendix/T3_V01_target_distribution.png` | Justifies the target (skew 7.1 → −0.21), but the choice is standard and is stated in text | canonical CSV column `num_comments` (no derived table) |
| V02 | Is the split representative of every community, of the target and of the content-type mix? | Appendix | `appendix/T3_V02_split_audit.png` | A validity check (all 50 subreddits at 14.8–15.2% test share), not a finding | `split_balance_subreddit.csv`, `split_balance_summary.csv`, `split_manifest.csv` |
| V03 | What do the predictors look like marginally (training rows only)? | Appendix | `appendix/T3_V03_eda_train.png` | Initial exploration. The text/image gap already appears in A1 Fig C13 | computed from `split_manifest.csv` + corpus |
| V04 | Which iteration-1 model estimates best on validation, with uncertainty? | **Main** | Fig T3.1a | First-iteration result. Shows that Ridge v1 barely beats a subreddit lookup | `iter1_val_metrics.csv` |
| V05 | Where along the range are estimates right or wrong? | **Main** | Fig T3.1b–c | The brief's observed/estimated requirement. Shows compression of the extremes | `../predictions/iter1_val_predictions.csv` |
| V06 | Does Ridge leave a systematic error over creation time? | **Main** | Fig T3.2a | **Motivates E1** (year spline), the clearest single diagnostic | `fig_T3_2a_resid_by_year.csv` |
| V07 | Does Ridge leave a systematic error over title length? | Appendix | `appendix/T3_V07_resid_title_len.png` | Motivates E2, but the effect is small (±0.08). Moved to the appendix to keep the main report focused | `fig_T3_2b_resid_by_title_len.csv` |
| V08 | Which signals does the non-linear model use that the linear one cannot? | **Main** | Fig T3.2b | Locates the Ridge–HGB gap (year ×15, title ×33, question ×3) and so links O1 to E1/E2/E4 | `fig_T3_2c_permutation_importance.csv` |
| V09 | Is the error tied to the target range, and can features fix it? | **Main** | Fig T3.2c | The brief's target-range requirement. Identifies E6 as a limitation, **not** a transformation | `fig_T3_2d_resid_by_target_decile.csv` |
| V09t | Does the shrinkage persist on test? | Appendix | `appendix/T3_V09t_test_resid_by_decile.png` | Confirms V09 on held-out data. Redundant in the main text | `fig_T3_5d_resid_by_decile.csv` |
| V10 | Is the additive community + content-type assumption violated? | **Main** | Fig T3.3a–b | **Motivates E3.** Residuals by community *and* content type, Ridge (9/86 cells) vs HGB (0/86) | `fig_T3_3ab_cells_sub_x_type.csv` |
| V11 | Does each community drift differently across eras? | **Main** | Fig T3.3c | **Motivates E5** (42/203 cells) and links to A1 F8 | `fig_T3_3c_cells_sub_x_era.csv` |
| V12 | Which communities are hardest to estimate (validation)? | Appendix | `appendix/T3_V12_val_rmse_by_subreddit.png` | A useful diagnostic, but V10/V11 carry the actionable part | `appx_val_rmse_by_subreddit.csv` |
| V13 | Does each evidence-linked block improve held-out error, and by how much? | **Main** | Fig T3.4a | Core second-iteration result: the ablation with paired CIs, 77% of the gap closed | `iter2_ablation.csv` |
| V14 | Did the transformation remove the pattern that motivated it? | **Main** | Fig T3.4b | Directly validates E1 (the U-shape is gone) | `fig_T3_4b_resid_by_year.csv` |
| V15 | Are structured residual cells absorbed? | Appendix | `appendix/T3_V15_V17_iter2_supporting.png` (left) | Partly true **by construction** (v2 has parameters for those cells), so it is weak evidence. V13 is the honest test | `iter2_cell_diagnostics.csv` |
| V16 | What has the second iteration learned about time, overall and per community? | **Main** | Fig T3.4c–d | The knowledge output of iteration 2. Shows where the linear slope assumption is an approximation | `iter2_effects_year.csv` |
| V17 | What shape does the learned title-length effect have? | Appendix | `appendix/T3_V15_V17_iter2_supporting.png` (right) | A real but small effect (range 0.20 vs 0.59 for year) | `iter2_effects_title.csv` |
| V18 | In which communities did iteration 2 help or hurt (validation)? | Appendix | `appendix/T3_V18_val_rmse_change_by_subreddit.png` | Supports the honest caveat (AskReddit worse). Cited in text | `appx_val_rmse_change_by_subreddit.csv` |
| V19 | How do the frozen models compare on untouched test data? | **Main** | Fig T3.5a | Final, single evaluation with bootstrap CIs | `test_metrics.csv` |
| V20 | What does the error mean in comments (original scale)? | **Main** | Fig T3.5b | The brief requires clearly labelled count-scale metrics | `test_metrics.csv` |
| V21 | Is the error different across content types on test? | **Main** | Fig T3.5c | The content-type residual requirement on held-out data. Text posts are hardest | `test_metrics_by_type.csv` |
| V22 | Per-community test error | Appendix | `appendix/T3_V22_test_rmse_by_subreddit.png` | Supporting detail (Ridge v2 improves 41/50 communities on test) | `test_metrics_by_subreddit.csv` |
| V23 | Is there residual structure by hour or weekday? | **Omitted** | `candidates/T3_V23_resid_time_of_day.png` | No signal (all bins within ±0.07). Redundant with V08 | `cand_V23_resid_by_hour_utc.csv`, `cand_V23_resid_by_weekday.csv` |
| V24 | What is the residual distribution's shape? | **Omitted** | `candidates/T3_V24_resid_distribution.png` | A heavy low-comment tail that V09 already conveys. A Q–Q plot adds no decision | computed from `../predictions/iter2_train_oof.csv` |
| — | Learning curve (error vs training size) | Considered, not generated | — | Would not change any decision. The split is fixed at 70% | — |
| — | SHAP values for HGB | Considered, not generated | — | Permutation importance (V08) answers the decision question with fewer assumptions and no extra dependency | — |

## Numbered report figures

| Figure | File | Views |
|---|---|---|
| Fig T3.0 | `images/Fig_T3_0_workflow.png` | workflow diagram (not an analytical view) |
| Fig T3.1 | `images/Fig_T3_1_iteration1.png` | V04, V05 |
| Fig T3.2 | `images/Fig_T3_2_diagnostics.png` | V06, V08, V09 |
| Fig T3.3 | `images/Fig_T3_3_community.png` | V10, V11 |
| Fig T3.4 | `images/Fig_T3_4_iteration2.png` | V13, V14, V16 |
| Fig T3.5 | `images/Fig_T3_5_test.png` | V19, V20, V21 |
