"""Step 2 - first iteration of the modelling loop (train + validation only).

Hyper-parameters are tuned with 5-fold GroupKFold *inside the training split*
(groups = repeated-content groups), so the validation split is kept clean for
the visual diagnostics that drive the feedback decision.

Outputs
  outputs/tables/iter1_tuning_ridge.csv, iter1_tuning_hgb.csv
  outputs/tables/iter1_val_metrics.csv          (log + count metrics, bootstrap CIs)
  outputs/predictions/iter1_val_predictions.csv (id, y, one column per model)
  outputs/predictions/iter1_train_oof.csv       (grouped out-of-fold, for cell-level diagnostics)
  outputs/tables/iter1_ridge_coefficients.csv
  outputs/tables/iter1_permutation_importance.csv
  outputs/models/iter1_params.json
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, cross_val_predict

import t3_config as C
import t3_lib as L
import t3_models as M

FEATS = C.PRIMARY_FEATURES


def grouped_cv_rmse(pipe, X, y, groups, cv):
    pred = cross_val_predict(pipe, X, y, groups=groups, cv=cv, n_jobs=-1)
    return float(np.sqrt(np.mean((pred - y) ** 2))), pred


def main():
    t0 = time.time()
    df = L.load_with_split()
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    Xtr, ytr, gtr = tr[FEATS], tr[C.TARGET].to_numpy(), tr["content_group"].to_numpy()
    Xva, yva = va[FEATS], va[C.TARGET].to_numpy()
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)

    # ------------------------------------------------------- ridge tuning
    rows = []
    for a in C.RIDGE_ALPHAS:
        rmse, _ = grouped_cv_rmse(M.ridge_pipeline(M.SPEC_V1, a), Xtr, ytr, gtr, cv)
        rows.append({"alpha": a, "cv_rmse_log": rmse})
    tune_r = pd.DataFrame(rows)
    tune_r.to_csv(C.TABLES / "iter1_tuning_ridge.csv", index=False)
    best_alpha = float(tune_r.loc[tune_r["cv_rmse_log"].idxmin(), "alpha"])

    # --------------------------------------------------------- HGB tuning
    rows = []
    for p in C.HGB_GRID:
        rmse, _ = grouped_cv_rmse(M.hgb_pipeline(p), Xtr, ytr, gtr, cv)
        rows.append({**p, "cv_rmse_log": rmse})
    tune_h = pd.DataFrame(rows).sort_values("cv_rmse_log")
    tune_h.to_csv(C.TABLES / "iter1_tuning_hgb.csv", index=False)
    best_hgb = {k: (int(v) if k != "learning_rate" else float(v))
                for k, v in tune_h.iloc[0][["learning_rate", "max_leaf_nodes",
                                            "min_samples_leaf"]].items()}

    models = {
        "Global median": M.GlobalMedian(),
        "Subreddit median": M.SubredditMedian(),
        "Ridge": M.ridge_pipeline(M.SPEC_V1, best_alpha),
        "HGB": M.hgb_pipeline(best_hgb),
    }

    # ------------------------------------ grouped OOF predictions on train
    oof = tr[["id", "subreddit", "post_type", "year", "title_len",
              "is_question", "is_nsfw", C.TARGET]].copy()
    for name in ("Subreddit median", "Ridge", "HGB"):
        oof[name] = cross_val_predict(clone(models[name]), Xtr, ytr, groups=gtr,
                                      cv=cv, n_jobs=-1)
    oof.to_csv(C.PREDS / "iter1_train_oof.csv", index=False)

    # -------------------------------------------- fit on train, score val
    val = va[["id", "subreddit", "post_type", "year", "title_len",
              "is_question", "is_nsfw", C.TARGET]].copy()
    for name, m in models.items():
        m.fit(Xtr, ytr)
        val[name] = m.predict(Xva)
    val.to_csv(C.PREDS / "iter1_val_predictions.csv", index=False)

    met = pd.DataFrame([{"model": k, **L.all_metrics(yva, val[k])} for k in models])
    ci = L.bootstrap_ci(yva, {k: val[k] for k in models}, ref="Ridge")
    met = met.merge(ci, on="model")
    met.to_csv(C.TABLES / "iter1_val_metrics.csv", index=False)

    # ----------------------------------------------- interpretation tables
    ridge = models["Ridge"]
    names = ridge.named_steps["pre"].get_feature_names_out()
    coef = pd.DataFrame({"feature": names, "coef": ridge.named_steps["model"].coef_})
    coef.to_csv(C.TABLES / "iter1_ridge_coefficients.csv", index=False)

    imp_rows = []
    for name in ("Ridge", "HGB"):
        r = permutation_importance(models[name], Xva, yva, n_repeats=10,
                                   random_state=C.SEED, n_jobs=-1,
                                   scoring="neg_root_mean_squared_error")
        for f, m_, s_ in zip(FEATS, r.importances_mean, r.importances_std):
            imp_rows.append({"model": name, "feature": f,
                             "rmse_increase": m_, "sd": s_})
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(C.TABLES / "iter1_permutation_importance.csv", index=False)

    L.write_json({"ridge_alpha": best_alpha, "hgb_params": best_hgb,
                  "hgb_n_iter": int(models["HGB"].named_steps["model"].n_iter_),
                  "features": FEATS, "cv": "GroupKFold(5, shuffle, seed) on train"},
                 C.MODELS / "iter1_params.json")

    pd.set_option("display.width", 200)
    print(tune_r.to_string(index=False))
    print(tune_h.head(5).to_string(index=False))
    print(met[["model", "RMSE_log", "RMSE_log_lo", "RMSE_log_hi", "MAE_log", "R2_log",
               "MAE_count", "MedAE_count", "MdAPE_pct"]].round(4).to_string(index=False))
    print(imp.pivot(index="feature", columns="model", values="rmse_increase").round(4))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
