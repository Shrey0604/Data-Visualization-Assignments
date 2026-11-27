"""Correctness checks for Task 3 (run after run_all.py):
    python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import t3_config as C  # noqa: E402
import t3_lib as L  # noqa: E402
import t3_models as M  # noqa: E402


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = L.load_with_split()

    def test_every_post_assigned_once(self):
        man = pd.read_csv(C.SPLIT_MANIFEST, dtype={"id": str})
        self.assertEqual(len(man), 49266)
        self.assertTrue(man["id"].is_unique)
        self.assertEqual(set(man["split"]), {"train", "val", "test"})

    def test_repeated_content_never_straddles_splits(self):
        self.assertEqual(self.df.groupby("content_group")["split"].nunique().max(), 1)

    def test_shared_titles_and_urls_grouped(self):
        t = self.df["title"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        self.assertEqual(self.df.groupby(t)["split"].nunique().max(), 1)
        ext = self.df[~self.df["domain"].str.startswith("self.")]
        self.assertEqual(ext.groupby("url")["split"].nunique().max(), 1)

    def test_all_subreddits_in_every_split(self):
        self.assertTrue((self.df.groupby("split")["subreddit"].nunique() == 50).all())


class TestLeakage(unittest.TestCase):
    def test_no_target_or_engagement_predictors(self):
        banned = {"num_comments", "cpi", "y_log", "score", "upvote_ratio",
                  "num_crossposts", "subscribers"}
        spec = json.loads(C.FROZEN_SPEC.read_text(encoding="utf-8"))
        self.assertFalse(banned & set(spec["features"]))
        self.assertFalse(banned & set(C.PRIMARY_FEATURES))

    def test_pipeline_learns_only_from_fit_data(self):
        """Scaler / one-hot vocabulary must come from the rows passed to fit."""
        df = L.load_with_split()
        tr = df[df["split"] == "train"].head(3000)
        pipe = M.ridge_pipeline({**M.SPEC_V1, "sub_x_type": True, "year_spline": True}, 1.0)
        pipe.fit(tr[C.PRIMARY_FEATURES], tr[C.TARGET])
        scaler = pipe.named_steps["pre"].named_transformers_["num"]
        np.testing.assert_allclose(scaler.mean_[0], tr["title_len"].mean())

    def test_unseen_interaction_cell_does_not_crash(self):
        df = L.load_with_split()
        tr = df[df["split"] == "train"]
        tr = tr[~((tr["subreddit"] == "anime") & (tr["post_type"] == "text"))]
        pipe = M.ridge_pipeline({**M.SPEC_V1, "sub_x_type": True}, 1.0)
        pipe.fit(tr[C.PRIMARY_FEATURES], tr[C.TARGET])
        x = df[(df["subreddit"] == "anime") & (df["post_type"] == "text")].head(5)
        self.assertEqual(len(pipe.predict(x[C.PRIMARY_FEATURES])), len(x))


class TestOutputs(unittest.TestCase):
    def test_test_predictions_cover_test_split_only(self):
        p = pd.read_csv(C.PREDS / "test_predictions.csv", dtype={"id": str})
        man = pd.read_csv(C.SPLIT_MANIFEST, dtype={"id": str})
        self.assertEqual(set(p["id"]), set(man.loc[man["split"] == "test", "id"]))

    def test_metrics_consistent_with_predictions(self):
        p = pd.read_csv(C.PREDS / "test_predictions.csv")
        m = pd.read_csv(C.TABLES / "test_metrics.csv").set_index("model")
        for k in ("Ridge", "Ridge v2", "HGB"):
            rmse = np.sqrt(np.mean((p[k] - p[C.TARGET]) ** 2))
            self.assertAlmostEqual(rmse, m.loc[k, "RMSE_log"], places=9)

    def test_report_figures_exist(self):
        for f in ("Fig_T3_0_workflow", "Fig_T3_1_iteration1", "Fig_T3_2_diagnostics",
                  "Fig_T3_3_community", "Fig_T3_4_iteration2", "Fig_T3_5_test"):
            self.assertTrue((C.IMAGES / f"{f}.png").exists(), f)


if __name__ == "__main__":
    unittest.main()
