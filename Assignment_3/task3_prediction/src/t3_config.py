"""Central configuration for A3 Task 3 (supervised comment-count estimation).

Every parameter that spans more than one script lives here so that the split,
the models, the figures and the report cannot drift apart.

Scope statement (repeated in the report): the target is log1p(num_comments) for
posts that are ALREADY in the all-time-top corpus of 50 large subreddits. This
is retrospective estimation inside a selected corpus, not forecasting and not a
model of how ordinary Reddit posts gain comments.
"""
from pathlib import Path

# ------------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
TASK = HERE.parent                                   # Assignment_3/task3_prediction
A3 = TASK.parent                                     # Assignment_3
ROOT = A3.parent                                     # repo root (A1, A2, A3)
CANONICAL_INPUT = ROOT / "Assignment_1" / "data" / "processed" / "reddit_top_posts_clean.csv"

OUT = TASK / "outputs"
TABLES = OUT / "tables"
PREDS = OUT / "predictions"
MODELS = OUT / "models"
LOGS = TASK / "logs"
CANDIDATES = TASK / "candidates"                     # every candidate view (incl. omitted)
IMAGES = TASK / "images"                             # selected report figures only

SPLIT_MANIFEST = OUT / "split_manifest.csv"
FROZEN_SPEC = MODELS / "frozen_spec.json"

# ------------------------------------------------------------------ split
SEED = 732                                           # course code; fixed once, never tuned
N_FOLDS = 20                                         # 20 grouped folds -> 5% granularity
TRAIN_FOLDS = range(0, 14)                           # 70 %
VAL_FOLDS = range(14, 17)                            # 15 %
TEST_FOLDS = range(17, 20)                           # 15 %

# --------------------------------------------------------------- variables
TARGET_RAW = "num_comments"
TARGET = "y_log"                                     # log1p(num_comments)

# Primary predictor set: post characteristics known when the post was made.
CAT_FEATURES = ["subreddit", "post_type"]
BIN_FEATURES = ["is_question", "is_nsfw"]
NUM_FEATURES = ["title_len", "year_frac", "month_sin", "month_cos",
                "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
PRIMARY_FEATURES = CAT_FEATURES + BIN_FEATURES + NUM_FEATURES

# Never used as predictors (documented in the preprocessing log).
EXCLUDED = {
    "num_comments": "target itself",
    "cpi": "target-derived (num_comments / score)",
    "score": "co-determined engagement outcome (net score); excluded from primary set",
    "upvote_ratio": "co-determined engagement outcome; excluded from primary set",
    "num_crossposts": "post-hoc engagement outcome; excluded from primary set",
    "subscribers": "Sept-2024 snapshot, constant within subreddit (redundant with subreddit, not historical)",
    "id / permalink / url / title text": "identifiers or free text (title text not modelled; only length and '?' flag)",
    "domain / domain_class": "near-deterministic given post_type; kept out to respect the agreed predictor list",
    "era": "redundant with continuous year_frac",
}

# ----------------------------------------------------------------- models
RIDGE_ALPHAS = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000]
HGB_GRID = [  # small, deliberate grid tuned by 5-fold grouped CV on the training split
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": msl}
    for lr in (0.05, 0.1) for leaves in (15, 31, 63) for msl in (20, 80)
]
HGB_MAX_ITER = 600                                   # early stopping on an inner train slice

N_BOOT = 2000                                        # bootstrap resamples for metric CIs

# ---------------------------------------------------------------- colours
# Okabe-Ito colour-blind-safe palette, identical to A1 (validated: all checks pass).
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "verm": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "grey": "#7F7F7F", "black": "#222222"}
PT_COLORS = {"image": OI["blue"], "link": OI["orange"],
             "text": OI["green"], "video": OI["verm"]}
MODEL_COLORS = {"Global median": "#B0B0B0", "Subreddit median": OI["grey"],
                "Ridge": OI["blue"], "HGB": OI["verm"],
                "Ridge v2": OI["green"]}
# Display names: iteration-1 Ridge is called "Ridge v1" in every figure and table.
MODEL_LABEL = {"Ridge": "Ridge v1"}
SPLIT_COLORS = {"train": OI["blue"], "val": OI["orange"], "test": OI["green"]}
# Every main-report figure is drawn at this width (inches) so text prints near its
# nominal size; at a 6.5-inch text width the scale is about 0.87.
FIG_W = 7.5
INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
