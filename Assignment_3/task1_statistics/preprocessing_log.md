# Task 1 preprocessing and input audit

- Input: Assignment_1/data/processed/reddit_top_posts_clean.csv
- SHA-256: `19f9865a3b722a888d1bcd0d1d57dc9cab11f4adb506eb162dc6c29f4a3f9a77`
- Shape: 49,266 posts × 24 source columns across 50 subreddits.
- Post key: 49,266 unique ids, 0 duplicates. Ids are loaded as strings and exported as supplied.
- Blank or missing fields: 0 across the source schema. Malformed required fields stop the run.
- Post types: image, link, text, video.
- Creation dates: 2011-09-27 04:17:32+00:00 through 2024-09-11 07:13:13+00:00 (0 invalid dates).
- Net score range: 1,115 to 438,828. Comment count range: 0 to 73,733.
- Raw comments include all 49,266 posts and retain 8 zero counts.
- Comments per 1,000 net-score units = `1000 * num_comments / score` for positive score. 49,266 rates defined. 0 rows have undefined rates and stay in the raw-count analysis and post export.
- A1 cpi agrees with its clipped-denominator formula for 49,266/49,266 rows. On positive-score rows, the A3 rate is 1,000 times the unscaled A1 formula.
- A1 merged the 50 source files, parsed two date formats, dropped uninformative or sparse fields, and retained its extreme observations. A3 preserves all accepted input rows and does no imputation or winsorisation. [A1 report](../../Assignment_1/report/report.md) · [A1 preparation code](../../Assignment_1/src/02_prepare.py) · [A1 log](../../Assignment_1/data/processed/preprocessing_log.md)
- Runtime: Python 3.13.7, NumPy 2.3.5, pandas 3.0.1, Matplotlib 3.10.8.
- Primary overlap cutoff: at least 20 usable posts per type in a subreddit, separately by outcome. Bootstrap: 4,000 draws, seed 73203.
