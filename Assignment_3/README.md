# DAS732 Assignment 3 · Reddit visual analytics

**Team Silica.** The shared question concerns discussion patterns, engagement profiles, and comment-count estimation among Reddit’s all-time top posts. Each task is self-contained in its own folder, with its own report section, images, code, notes and demo.

| Task | Owner | Folder | Report section | Images |
| --- | --- | --- | --- | --- |
| 1 · Statistical analysis: content-type contrasts within communities | Parthsarathi Samanta | [task1_statistics/](task1_statistics/README.md) | [task1_statistics.md](task1_statistics/report/task1_statistics.md) | [images/](task1_statistics/images/) |
| 2 · Post-level clustering: absolute vs subreddit-relative engagement profiles | Sidhanth Prabhu | [task2_clustering/](task2_clustering/README.md) | [task2.md](task2_clustering/report/task2.md) | [images/](task2_clustering/images/) ([index](task2_clustering/images/FIGURE_INDEX.md)) |
| 3 · Supervised regression of log1p(comments) with an evidence-driven feedback loop | Shrey Modi | [task3_prediction/](task3_prediction/README.md) | [task3.md](task3_prediction/report/task3.md) | [images/](task3_prediction/images/) ([index](task3_prediction/report/figure_index.md)) |

Every pipeline reads the [canonical A1 CSV](../Assignment_1/data/processed/reddit_top_posts_clean.csv) unchanged and keeps the post `id` as the join key. The video running order and delivery spec are in [VIDEO_ASSEMBLY.md](VIDEO_ASSEMBLY.md).

Team assembly still requires the combined workflow diagram with verified steps from all three tasks, final figure numbering, and the [A1 report appendix](../Assignment_1/report/DV_Assignment_1.pdf).
