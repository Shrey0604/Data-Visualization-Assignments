# Task 2 demo segment

**Length** 1:50 · **Presenter** Sidhanth Prabhu

The [captioned clip](task2_demo.mp4) follows these timings. Use the spoken lines for the live demo or when adding team narration. The clip has on-screen captions and no audio track.

| Time | Show and point to | Spoken lines |
| --- | --- | --- |
| 0:00–0:12 | Task 2 workflow. Point to the two iterations and the Feedback loop edge. | “Our unit is an individual top post: 49,266 of them. We ask which engagement profiles recur once each post is judged against its own community.” |
| 0:12–0:28 | T2.2. Point to the k grid, then the absolute PCA. | “We fit K-means on scaled score, comments, upvote ratio and crossposts. Three clusters give a lower-volume group, a high-score high-spread group and a discussion-heavy group.” |
| 0:28–0:44 | T2.1b. Point to the 87.6% bar. | “But those clusters mostly sort communities: 87.6% of log-score variation is between subreddits. So we subtract each subreddit’s median on every feature, rescale and fit again.” |
| 0:44–0:58 | T2.3a. Follow the r/memes row. | “r/memes moves from one cluster to a three-way split, and subreddit association drops to near zero. That just confirms the transform worked. The finding is what comes next.” |
| 0:58–1:18 | T2.4a–b. Compare the B2 and B3 rows. | “B2 and B3 both have about 1,700 median comments. B2 is contested: more comments than its community but a much lower upvote ratio. B3 is widely shared: higher score, comments and crossposts. Raw counts can’t tell them apart.” |
| 1:18–1:38 | T2.5a, then T2.5c and d. | “Crossposting only arrived in late 2017, and B2 held 61% of older posts. When we set baselines within subreddit and period, the contested profile survives, with an even lower upvote ratio, but its low spread disappears. That part was an age effect.” |
| 1:38–1:50 | T2.A3, or T2.4d live. | “Silhouettes of 0.31 and 0.23 mean overlapping regions, not sharp types. The labels use observed comments, so Task 3 must not use them as inputs.” |

For a live ID lookup, open [post_clusters.csv](../data/processed/post_clusters.csv) and search for `jnwxws`. It maps from A2 to B1. Its 795 comments are below the r/memes top-list median of 904, and its 14 crossposts equal that subreddit’s median.

To rebuild the clip, install `imageio-ffmpeg==0.8.1` in the analysis environment and run `python Assignment_3/task2_clustering/src/make_demo.py` from the repository root.
