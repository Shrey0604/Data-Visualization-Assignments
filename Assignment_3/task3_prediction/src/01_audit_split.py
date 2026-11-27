"""Step 1 - input audit, repeated-content audit and the frozen data split.

Outputs
  outputs/split_manifest.csv               id -> fold -> split (+ content group)
  outputs/tables/input_audit.csv           schema / missingness / ranges of used columns
  outputs/tables/repeated_content.csv      every multi-post content group and its split
  outputs/tables/split_balance_subreddit.csv
  outputs/tables/split_balance_summary.csv
  logs/preprocessing_log.md                documented decisions + counts
  candidates/T3_V01, T3_V02                exploration / split-validity views

Split design: StratifiedGroupKFold(20 folds, shuffled, seed 732) with
  groups = repeated-content groups (shared title or shared external URL),
  strata = subreddit.
Folds 0-13 -> train (70 %), 14-16 -> validation (15 %), 17-19 -> test (15 %).
The test split is written here and not opened again until 05_final_test.py.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

import t3_config as C
import t3_lib as L


def assign_split(fold):
    if fold in C.TRAIN_FOLDS:
        return "train"
    if fold in C.VAL_FOLDS:
        return "val"
    return "test"


def main():
    L.style()
    for d in (C.TABLES, C.LOGS, C.CANDIDATES, C.IMAGES):
        d.mkdir(parents=True, exist_ok=True)

    df = L.load_corpus()
    n = len(df)
    n_a1_cols = len(pd.read_csv(C.CANONICAL_INPUT, nrows=1).columns)

    # ---------------------------------------------------------- input audit
    used = ["id", "subreddit", "post_type", "title", "title_len", "is_question",
            "is_nsfw", "created_dt", "year", "month", "hour_utc", "num_comments"]
    audit = pd.DataFrame({
        "column": used,
        "dtype": [str(df[c].dtype) for c in used],
        "n_missing": [int(df[c].isna().sum()) for c in used],
        "n_unique": [int(df[c].nunique()) for c in used],
        "min": [str(df[c].min()) if c not in ("title", "id") else "" for c in used],
        "max": [str(df[c].max()) if c not in ("title", "id") else "" for c in used],
    })
    audit.to_csv(C.TABLES / "input_audit.csv", index=False)
    assert df["id"].is_unique, "post id is not unique - join key broken"

    # ---------------------------------------------- repeated-content audit
    df["content_group"] = L.content_groups(df)

    # -------------------------------------------------------------- split
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True,
                                random_state=C.SEED)
    df["fold"] = -1
    for f, (_, idx) in enumerate(sgkf.split(df, df["subreddit"],
                                            groups=df["content_group"])):
        df.loc[df.index[idx], "fold"] = f
    assert (df["fold"] >= 0).all()
    df["split"] = df["fold"].map(assign_split)

    # leakage check: no content group in more than one split
    span = df.groupby("content_group")["split"].nunique()
    assert span.max() == 1, "a repeated-content group straddles splits"

    gsize = df.groupby("content_group")["id"].transform("size")
    multi = df[gsize > 1]

    man = df[["id", "subreddit", "post_type", "year", "content_group", "fold",
              "split"]]
    man.to_csv(C.SPLIT_MANIFEST, index=False)

    rep = (multi.groupby("content_group")
                .agg(n_posts=("id", "size"),
                     n_subreddits=("subreddit", "nunique"),
                     subreddits=("subreddit", lambda s: ";".join(sorted(set(s)))),
                     example_title=("title", "first"),
                     split=("split", "first"))
                .sort_values("n_posts", ascending=False))
    rep.to_csv(C.TABLES / "repeated_content.csv")

    # ------------------------------------------------------- balance tables
    bal = (df.pivot_table(index="subreddit", columns="split", values="id",
                          aggfunc="size", fill_value=0)
             [["train", "val", "test"]])
    bal["n"] = bal.sum(axis=1)
    for s in ("train", "val", "test"):
        bal[f"share_{s}"] = bal[s] / bal["n"]
    bal.to_csv(C.TABLES / "split_balance_subreddit.csv")

    summ = (df.groupby("split")
              .agg(n=("id", "size"),
                   subreddits=("subreddit", "nunique"),
                   y_mean=(C.TARGET, "mean"), y_sd=(C.TARGET, "std"),
                   comments_median=("num_comments", "median"),
                   share_text=("post_type", lambda s: (s == "text").mean()),
                   share_image=("post_type", lambda s: (s == "image").mean()),
                   share_link=("post_type", lambda s: (s == "link").mean()),
                   share_video=("post_type", lambda s: (s == "video").mean()),
                   year_median=("year", "median"))
              .reindex(["train", "val", "test"]))
    summ["share_of_corpus"] = summ["n"] / n
    summ.to_csv(C.TABLES / "split_balance_summary.csv")

    # ------------------------------------------------------------- figures
    # V01 - why the target is log1p(num_comments)  (all rows; no model fitted)
    fig, axes = plt.subplots(1, 2, figsize=(C.FIG_W, 3.2), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    ax.hist(df["num_comments"], bins=120, color=C.OI["grey"])
    ax.set_title("Raw comment counts")
    ax.set_xlabel("num_comments")
    ax.set_ylabel("posts")
    sk_raw = df["num_comments"].skew()
    L.note(ax, f"skewness = {sk_raw:.1f}\nmax = {df['num_comments'].max():,}",
           loc=(0.55, 0.95))
    ax = axes[1]
    ax.hist(df[C.TARGET], bins=80, color=C.OI["blue"])
    ax.set_title("Target: log1p(num_comments)")
    ax.set_xlabel("log1p(num_comments)")
    sk_log = df[C.TARGET].skew()
    L.note(ax, f"skewness = {sk_log:.2f}\nmedian = {df[C.TARGET].median():.2f}\n"
               f"(≈ {df['num_comments'].median():,.0f} comments)".replace("-", "−"),
           loc=(0.02, 0.95))
    fig.suptitle("T3-V01  Target choice: the log transform turns a heavy-tailed count\n"
                 "into a near-symmetric target", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=1.08)
    L.save(fig, "T3_V01_target_distribution", appendix=True)

    # V02 - split validity: per-subreddit shares + target distribution per split
    fig = plt.figure(figsize=(C.FIG_W, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], hspace=0.42, wspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    order = bal.sort_values("share_test").index
    ypos = np.arange(len(order))
    for s, mk in (("train", "o"), ("val", "s"), ("test", "D")):
        ax.scatter(bal.loc[order, f"share_{s}"], ypos, s=14, marker=mk,
                   color=C.SPLIT_COLORS[s], label=s, zorder=3)
    for s, target in (("train", .70), ("val", .15), ("test", .15)):
        ax.axvline(target, color=C.SPLIT_COLORS[s], lw=0.8, ls="--", alpha=.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order, fontsize=6.8)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of the subreddit's posts in each split\n(dashed = 70% / 15% target)")
    ax.set_title("(a) Every subreddit is in every split")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.5), ncol=1, handletextpad=0.2,
              frameon=True, facecolor="white", edgecolor="none")
    ax.set_xlim(0, 0.85)
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, df[C.TARGET].max(), 60)
    for s in ("train", "val", "test"):
        v = df.loc[df["split"] == s, C.TARGET]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6,
                color=C.SPLIT_COLORS[s], label=f"{s} (n = {len(v):,})")
    ax.set_xlabel("log1p(num_comments)")
    ax.set_ylabel("density")
    ax.set_title("(b) The target distribution\nmatches across splits")
    ax.legend(loc="upper left", fontsize=7)
    ax = fig.add_subplot(gs[1, 1])
    pt = (df.groupby("split")["post_type"].value_counts(normalize=True).unstack()
          .reindex(index=["train", "val", "test"]))
    left = np.zeros(len(pt))
    for t in pt.columns:
        ax.barh(pt.index, pt[t], left=left, color=C.PT_COLORS.get(t, C.OI["grey"]),
                label=t, height=0.6)
        for i, (l_, w_) in enumerate(zip(left, pt[t])):
            if w_ > 0.08:
                ax.text(l_ + w_ / 2, i, f"{w_:.0%}", ha="center", va="center",
                        fontsize=7, color="white")
        left += pt[t].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_xlabel("share of posts")
    ax.set_title("(c) Content-type mix\nmatches across splits")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=7,
              handlelength=1, columnspacing=0.8)
    fig.suptitle("T3-V02  Split audit: grouped (repeated content) and stratified "
                 "(subreddit) 70/15/15 split", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=0.95)
    L.save(fig, "T3_V02_split_audit", appendix=True)

    # ----------------------------------------------------------------- log
    n_multi_groups = rep.shape[0]
    cross_sub = int((rep["n_subreddits"] > 1).sum())
    lines = [
        "# Task 3 preprocessing log (auto-generated by src/01_audit_split.py)",
        "",
        "## Input",
        f"- Canonical input: `Assignment_1/data/processed/reddit_top_posts_clean.csv`"
        f" - **{n:,} rows x {n_a1_cols} A1 columns** read unchanged (A1 file not modified).",
        f"- Post `id` unique: **{df['id'].is_unique}** (join key preserved in every output table).",
        f"- Missing values in modelled columns: **{int(audit['n_missing'].sum())}**.",
        f"- Posts with 0 comments: {int((df['num_comments'] == 0).sum())} "
        f"(log1p keeps them finite; no rows dropped).",
        "",
        "## Target",
        f"- `y_log = log1p(num_comments)`; raw skewness {sk_raw:.1f} -> {sk_log:.2f} after transform.",
        "- Interpretation: retrospective estimation of discussion volume for posts already in the "
        "all-time-top corpus; not forecasting, not generalisable to ordinary posts.",
        "",
        "## Row-wise derived features (no fitting; identical for every split)",
        "- `year_frac` = year + day-of-year fraction (captures both platform growth and accumulation time).",
        "- `month`, `hour_utc`, `weekday` (UTC) encoded as sin/cos pairs so that cyclic neighbours stay close.",
        "- `is_question`, `is_nsfw` cast to 0/1; `title_len` (characters) unchanged from A1.",
        "",
        "## Excluded variables",
    ] + [f"- `{k}` - {v}" for k, v in C.EXCLUDED.items()] + [
        "",
        "## Repeated-content audit",
        f"- Content groups = connected components over (lower-cased, whitespace-normalised title) "
        f"and (external URL, self-posts excluded).",
        f"- **{len(multi):,} posts** fall into **{n_multi_groups} multi-post groups** "
        f"({cross_sub} groups span more than one subreddit; largest group = "
        f"{int(rep['n_posts'].max())} posts: '{rep['example_title'].iloc[0]}').",
        "- Each group is assigned to a single split, so no title/link appears in both "
        "training and evaluation data (asserted in code).",
        "",
        "## Split",
        f"- StratifiedGroupKFold(n_splits={C.N_FOLDS}, shuffle=True, random_state={C.SEED}); "
        "strata = subreddit, groups = content group.",
        "- Folds 0-13 = train, 14-16 = validation, 17-19 = test.",
    ]
    for s, r in summ.iterrows():
        lines.append(f"- **{s}**: {int(r['n']):,} posts ({r['share_of_corpus']:.1%}), "
                     f"{int(r['subreddits'])} subreddits, mean y_log {r['y_mean']:.3f} "
                     f"(sd {r['y_sd']:.3f}), median comments {r['comments_median']:,.0f}, "
                     f"text/image/link/video = {r['share_text']:.1%}/{r['share_image']:.1%}/"
                     f"{r['share_link']:.1%}/{r['share_video']:.1%}")
    lines += [
        f"- Per-subreddit test share ranges {bal['share_test'].min():.1%}-"
        f"{bal['share_test'].max():.1%} (min test posts per subreddit: {int(bal['test'].min())}).",
        "",
        "## Population the evaluation represents",
        "- Held-out posts drawn from the **same 50 subreddits and the same 2011-2024 window** "
        "as training. The test score therefore measures *interpolation within this corpus*: "
        "how well post characteristics recover the comment volume of an unseen top post from a "
        "known community. It says nothing about new communities, future posts, or posts that "
        "never reached the all-time top list.",
        "",
        "## Test-set discipline",
        "- The test split is written once here. Steps 02-04 load only train/validation rows; "
        "step 05 evaluates the frozen specification on test exactly once.",
    ]
    (C.LOGS / "preprocessing_log.md").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")
    print(summ.round(3).to_string())
    print(f"\nmulti-post groups: {n_multi_groups}, posts in them: {len(multi)}")
    print(f"test share per subreddit: {bal['share_test'].min():.3f}-{bal['share_test'].max():.3f}")


if __name__ == "__main__":
    main()
