# Task 2 demo segment

**Length** 1:42 · **Presenter** Sidhanth Prabhu

The [captioned clip](task2_demo.mp4) follows these timings. Use the spoken lines for the live demo or when adding team narration. The clip has on-screen captions and no audio track.

| Time | Show and point to | Spoken lines |
| --- | --- | --- |
| 0:00–0:12 | Task 2 workflow. Point to the two iterations. | “A1 grouped 50 communities. Our unit here is an individual top post. We ask which engagement profiles recur across 49,266 posts and how those profiles change when we compare a post with its own subreddit.” |
| 0:12–0:30 | T2.2. Point to the k grid and the absolute PCA. | “We fit K-means on four standardized measures of score, comments, upvote ratio and crossposts. PCA is just the display. Two and three groups score similarly on silhouette. Three keeps a high-spread group and exposes a high-discussion group with lower consensus.” |
| 0:30–0:48 | T2.1. Point to the 87.6% bar, then the 6.7% bar. | “Subreddit mean differences account for nearly 88 percent of log-score variation. So we subtract each subreddit’s median on each transformed feature, rescale, and fit again. A centered value now starts with a comparison against that community’s own top-post list.” |
| 0:48–1:05 | T2.3. Follow the r/memes row. | “Almost every top post in r/memes was in A2. After centering, they spread across three profiles. The overall subreddit association drops from about 0.18 to 0.006. The content mix is more similar across the new groups too.” |
| 1:05–1:26 | T2.4. Compare B2 and B3, then trace A2 to B1. | “B2 and B3 both have about 1,700 median comments. B2 tends to have lower consensus and fewer crossposts relative to its own community. B3 tends to have higher relative spread. A2 splits across the new groups. For instance, this post from r/memes has a score over 195,000, but its comments are below its community’s baseline.” |
| 1:26–1:42 | T2.A3 in the clip. T2.4d also supports the silhouette comparison in the live demo. | “Silhouette is 0.314 in absolute space and 0.231 in centered space. Membership depends on crossposts. Both fits use observed comments, so the labels would leak the target in comment-count estimation.” |

For a live ID lookup, open [post_clusters.csv](../data/processed/post_clusters.csv) and search for `jnwxws`. It maps from A2 to B1. Its 795 comments are below the r/memes top-list median of 904, and its 14 crossposts equal that subreddit’s median.

To rebuild the clip, install `imageio-ffmpeg==0.8.1` in the analysis environment and run `python Assignment_3/task2_clustering/src/make_demo.py` from the repository root.
