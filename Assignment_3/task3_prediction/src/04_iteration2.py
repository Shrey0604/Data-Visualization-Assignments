"""Step 4 - second iteration: evidence-driven feature transformation.

Feedback (from Fig_T3_2 / Fig_T3_3, development data only):
  E1  Ridge residuals form a U over creation year (+0.21 in 2014-15, -0.09 in 2020,
      +0.17 in 2022) while HGB's are flat         -> year spline
  E2  small hump over title length (-0.08 .. +0.03) -> log-title spline
  E3  9/86 subreddit x type cells |mean| >= 0.2 for Ridge, 0/86 for HGB
                                                   -> subreddit x post_type cells
  E4  question effect differs by community (askscience non-question, books question)
                                                   -> subreddit x question cells
  E5  42/203 subreddit x era cells |mean| >= 0.2   -> per-subreddit year slopes
  E6  residual vs observed decile is the SAME for Ridge and HGB
                                                   -> not a feature problem; no transformation

Pre-declared acceptance rule (written before running): blocks are added
cumulatively in the order E1..E5; a block is KEPT only if it lowers the 5-fold
grouped-CV RMSE on the training split by >= 0.001. The validation split then
confirms (paired bootstrap) but is not used to pick blocks. Test is untouched.

HGB is carried forward unchanged: its residual diagnostics show none of E1-E5,
so there is no evidence-motivated transformation to apply to it.

Outputs
  outputs/tables/iter2_ablation.csv
  outputs/predictions/iter2_val_predictions.csv, iter2_train_oof.csv
  outputs/tables/iter2_val_metrics.csv, iter2_cell_diagnostics.csv,
  outputs/tables/iter2_effects_year.csv, iter2_effects_title.csv
  outputs/models/frozen_spec.json   <- the ONLY input to 05_final_test.py
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

import t3_config as C
import t3_lib as L
import t3_models as M

FEATS = C.PRIMARY_FEATURES
ACCEPT_DELTA = 0.001
STEPS = [("+ year spline", "year_spline", "E1"),
         ("+ title spline", "title_spline", "E2"),
         ("+ subreddit × type", "sub_x_type", "E3"),
         ("+ subreddit × question", "sub_x_question", "E4"),
         ("+ subreddit × year slope", "sub_x_year", "E5")]


def tune_ridge(spec, X, y, g, cv):
    best = None
    for a in C.RIDGE_ALPHAS:
        p = cross_val_predict(M.ridge_pipeline(spec, a), X, y, groups=g, cv=cv, n_jobs=-1)
        r = float(np.sqrt(np.mean((p - y) ** 2)))
        if best is None or r < best[1]:
            best = (a, r, p)
    return best


def main():
    t0 = time.time()
    df = L.load_with_split()
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    Xtr, ytr, gtr = tr[FEATS], tr[C.TARGET].to_numpy(), tr["content_group"].to_numpy()
    Xva, yva = va[FEATS], va[C.TARGET].to_numpy()
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    p1 = pd.read_json(C.MODELS / "iter1_params.json", typ="series")

    # ------------------------------------------------ cumulative ablation
    spec = dict(M.SPEC_V1)
    a, cv_rmse, _ = tune_ridge(spec, Xtr, ytr, gtr, cv)
    m = M.ridge_pipeline(spec, a).fit(Xtr, ytr)
    rows = [{"step": "Ridge v1", "evidence": "-", "alpha": a, "cv_rmse": cv_rmse,
             "val_rmse": L.log_metrics(yva, m.predict(Xva))["RMSE_log"],
             "kept": True, "n_features": len(m.named_steps["pre"].get_feature_names_out())}]
    val_preds = {"Ridge v1": m.predict(Xva)}
    current_cv = cv_rmse
    for label, key, ev in STEPS:
        trial = {**spec, key: True}
        a, r, _ = tune_ridge(trial, Xtr, ytr, gtr, cv)
        mm = M.ridge_pipeline(trial, a).fit(Xtr, ytr)
        pv = mm.predict(Xva)
        keep = (current_cv - r) >= ACCEPT_DELTA
        rows.append({"step": label, "evidence": ev, "alpha": a, "cv_rmse": r,
                     "val_rmse": L.log_metrics(yva, pv)["RMSE_log"], "kept": keep,
                     "n_features": len(mm.named_steps["pre"].get_feature_names_out())})
        val_preds[label] = pv
        if keep:
            spec, current_cv = trial, r
    abl = pd.DataFrame(rows)
    abl["cv_delta_vs_prev_kept"] = abl["cv_rmse"].diff()
    ci = L.bootstrap_ci(yva, val_preds, ref="Ridge v1")
    abl = abl.merge(ci.rename(columns={"model": "step"}), on="step")
    abl.to_csv(C.TABLES / "iter2_ablation.csv", index=False)

    # ------------------------------------------------ final iteration-2 ridge
    spec["name"] = "v2"
    a2, cv2, oof_v2 = tune_ridge(spec, Xtr, ytr, gtr, cv)
    ridge_v2 = M.ridge_pipeline(spec, a2).fit(Xtr, ytr)

    oof = pd.read_csv(C.PREDS / "iter1_train_oof.csv")
    assert (oof["id"].astype(str).values == tr["id"].astype(str).values).all()
    oof["Ridge v2"] = oof_v2
    oof.to_csv(C.PREDS / "iter2_train_oof.csv", index=False)

    val = pd.read_csv(C.PREDS / "iter1_val_predictions.csv")
    assert (val["id"].astype(str).values == va["id"].astype(str).values).all()
    val["Ridge v2"] = ridge_v2.predict(Xva)
    val.to_csv(C.PREDS / "iter2_val_predictions.csv", index=False)
    names = ["Global median", "Subreddit median", "Ridge", "HGB", "Ridge v2"]
    met = pd.DataFrame([{"model": k, **L.all_metrics(yva, val[k])} for k in names])
    met = met.merge(L.bootstrap_ci(yva, {k: val[k] for k in names}, ref="Ridge"), on="model")
    met.to_csv(C.TABLES / "iter2_val_metrics.csv", index=False)

    # ------------------------------------- before/after cell diagnostics
    oof["era"] = pd.cut(oof["year"], [2010, 2016, 2018, 2020, 2021, 2024])
    cell_rows = []
    for model in ("Ridge", "Ridge v2", "HGB"):
        res = oof[C.TARGET] - oof[model]
        for by, lab in (("post_type", "subreddit × type"), ("era", "subreddit × era"),
                        ("is_question", "subreddit × question")):
            g = res.groupby([oof["subreddit"], oof[by]], observed=True).agg(["mean", "size"])
            g = g[g["size"] >= 30]
            cell_rows.append({"model": model, "cells": lab, "n_cells": len(g),
                              "n_abs_ge_0.2": int((g["mean"].abs() >= 0.2).sum()),
                              "mean_abs_cell_resid": float(g["mean"].abs().mean())})
        yr = res.groupby(oof["year"]).mean().loc[2014:2024]
        cell_rows.append({"model": model, "cells": "year (2014-24)", "n_cells": len(yr),
                          "n_abs_ge_0.2": int((yr.abs() >= 0.2).sum()),
                          "mean_abs_cell_resid": float(yr.abs().mean())})
    cells = pd.DataFrame(cell_rows)
    cells.to_csv(C.TABLES / "iter2_cell_diagnostics.csv", index=False)

    # ---------------------------------------------- learned effects (PD on val)
    def pd_curve(model, X, col, grid, subset=None):
        Xs = X if subset is None else X[subset]
        out = []
        for v in grid:
            Xg = Xs.copy()
            Xg[col] = v
            out.append(float(np.mean(model.predict(Xg))))
        out = np.array(out)
        return out - out.mean()

    hgb = M.hgb_pipeline(dict(p1["hgb_params"])).fit(Xtr, ytr)
    ridge_v1 = M.ridge_pipeline(M.SPEC_V1, float(p1["ridge_alpha"])).fit(Xtr, ytr)
    ygrid = np.round(np.arange(2014.5, 2024.6, 0.5), 2)
    eff_y = {"year_frac": ygrid}
    for lab, mod in (("Ridge", ridge_v1), ("Ridge v2", ridge_v2), ("HGB", hgb)):
        eff_y[f"{lab} | all"] = pd_curve(mod, Xva, "year_frac", ygrid)
    for sub in ("Art", "NoStupidQuestions", "personalfinance"):
        mask = (Xva["subreddit"] == sub).to_numpy()
        for lab, mod in (("Ridge v2", ridge_v2), ("HGB", hgb)):
            eff_y[f"{lab} | {sub}"] = pd_curve(mod, Xva, "year_frac", ygrid, mask)
    pd.DataFrame(eff_y).to_csv(C.TABLES / "iter2_effects_year.csv", index=False)

    tgrid = np.unique(np.quantile(tr["title_len"], np.linspace(0.02, 0.98, 25)).round())
    eff_t = {"title_len": tgrid}
    for lab, mod in (("Ridge", ridge_v1), ("Ridge v2", ridge_v2), ("HGB", hgb)):
        eff_t[lab] = pd_curve(mod, Xva, "title_len", tgrid)
    pd.DataFrame(eff_t).to_csv(C.TABLES / "iter2_effects_title.csv", index=False)

    # -------------------------------------------------------------- freeze
    L.write_json({
        "frozen_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rule": "Specifications frozen from development data only; test split never loaded before this file was written.",
        "ridge_v1": {"spec": M.SPEC_V1, "alpha": float(p1["ridge_alpha"])},
        "ridge_v2": {"spec": spec, "alpha": a2, "cv_rmse": cv2},
        "hgb": {"params": dict(p1["hgb_params"])},
        "features": FEATS,
        "acceptance_rule": f"keep block if grouped-CV RMSE improves by >= {ACCEPT_DELTA}",
        "val_metrics": met.set_index("model")[["RMSE_log", "R2_log", "MAE_count"]].round(4).to_dict("index"),
    }, C.FROZEN_SPEC)

    pd.set_option("display.width", 220)
    print(abl[["step", "alpha", "cv_rmse", "cv_delta_vs_prev_kept", "val_rmse", "kept",
               "n_features", "dRMSE_vs_Ridge v1", "dRMSE_vs_Ridge v1_lo",
               "dRMSE_vs_Ridge v1_hi"]].round(4).to_string(index=False))
    print("final spec:", spec, "alpha", a2)
    print(met[["model", "RMSE_log", "RMSE_log_lo", "RMSE_log_hi", "R2_log", "MAE_count",
               "MedAE_count", "dRMSE_vs_Ridge", "dRMSE_vs_Ridge_lo", "dRMSE_vs_Ridge_hi"]]
          .round(4).to_string(index=False))
    print(cells.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
