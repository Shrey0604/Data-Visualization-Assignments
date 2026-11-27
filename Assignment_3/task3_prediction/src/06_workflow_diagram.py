"""Step 6 - Task 3 visual analytics workflow (Keim et al. diamond, unrolled).

Fig_T3_0_workflow.png  (drawn at the printed width C.FIG_W; coordinates in inches)
  (a) the diamond (Data, Visualization, Model, Knowledge) with the feedback edge,
      next to a short reading key
  (b) the same workflow unrolled into iteration 1 and iteration 2, every node
      naming the concrete figure (and, in grey, the script) that implements it,
      and the transformation edge labelled "Feedback loop" as required by the A3 brief.
Numbers in node text are read from the saved metric tables, not typed in.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import t3_config as C
import t3_lib as L

KIND = {"data": ("#e8f1f8", C.OI["blue"]), "vis": ("#fdf1e0", C.OI["orange"]),
        "model": ("#e5f4ee", C.OI["green"]), "know": ("#f6e9f1", C.OI["purple"]),
        "test": ("#eeeeee", C.OI["black"])}
FB = C.OI["verm"]
W, H = 7.5, 7.75                       # figure size in inches = data units


def node(ax, x, y, w, h, kind, title, body="", script="", round_=0.08):
    fc, ec = KIND[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={round_}",
                                fc=fc, ec=ec, lw=1.5))
    if not body:
        ax.text(x, y, title, ha="center", va="center", fontsize=8.6, fontweight="bold",
                color=C.INK)
        return
    ax.text(x, y + h / 2 - 0.08, title, ha="center", va="top", fontsize=8.2,
            fontweight="bold", color=C.INK)
    ax.text(x, y + h / 2 - 0.30, body, ha="center", va="top", fontsize=7.2,
            color=C.INK, linespacing=1.28)
    if script:
        ax.text(x, y - h / 2 + 0.07, script, ha="center", va="bottom", fontsize=6.4,
                color=C.MUTED, family="DejaVu Sans Mono")


def arrow(ax, p, q, color=C.INK, lw=1.3, ms=11, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1))


def edge_label(ax, x, y, text, color=C.INK, **kw):
    kw.setdefault("fontsize", 7.2)
    ax.text(x, y, text, ha="center", va="center", color=color,
            bbox=dict(fc="white", ec="none", pad=1.2), **kw)


def diamond(ax):
    """(a) Keim et al. diamond; top band of the figure (y from 4.55 to 7.75)."""
    ax.text(0.05, 7.68, "(a) Keim et al. visual analytics diamond, instantiated for Task 3",
            fontsize=9.5, fontweight="bold", va="top", color=C.INK)
    pos = {"Data": (0.75, 5.95), "Visualization": (2.15, 6.95), "Models": (2.15, 4.95),
           "Knowledge": (3.55, 5.95)}
    kinds = {"Data": "data", "Visualization": "vis", "Models": "model", "Knowledge": "know"}
    nw, nh = 1.15, 0.40
    for k, (x, y) in pos.items():
        node(ax, x, y, nw, nh, kinds[k], k, round_=0.12)
    (dx, dy), (vx, vy), (mx, my), (kx, ky) = (pos[k] for k in pos)
    arrow(ax, (dx + 0.25, dy + nh / 2), (vx - nw / 2, vy - 0.05))
    arrow(ax, (vx + nw / 2, vy - 0.05), (kx - 0.25, ky + nh / 2))
    arrow(ax, (dx + 0.25, dy - nh / 2), (mx - nw / 2, my + 0.05))
    arrow(ax, (mx + nw / 2, my + 0.05), (kx - 0.25, ky - nh / 2))
    arrow(ax, (mx, my + nh / 2), (vx, vy - nh / 2), color=C.MUTED)
    edge_label(ax, 1.17, 6.62, "mapping")
    edge_label(ax, 3.17, 6.62, "perception")
    edge_label(ax, 1.17, 5.30, "transform /\nfit")
    edge_label(ax, 3.15, 5.30, "inference")
    edge_label(ax, 2.15, 5.95, "visualise the\nmodel (residuals)", color=C.MUTED)
    # feedback edge routed below the Models node: Knowledge -> down -> left -> up -> Data
    yb = 4.52
    ax.plot([kx, kx, dx], [ky - nh / 2, yb, yb], color=FB, lw=2.2, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((dx, yb), (dx, dy - nh / 2), arrowstyle="-|>",
                                 mutation_scale=13, lw=2.2, color=FB, shrinkA=0, shrinkB=1))
    edge_label(ax, 2.15, yb, "Feedback loop", color=FB, fontweight="bold", fontsize=8.6)


def key(ax):
    """Reading key to the right of the diamond."""
    x0, y0 = 4.45, 7.2
    ax.text(x0, y0, "How to read (b)", fontsize=8.6, fontweight="bold", va="top", color=C.INK)
    items = [("data", "Data: rows and features"), ("vis", "Visualization: figures"),
             ("model", "Models: fitting and validation"), ("know", "Knowledge: inferences"),
             ("test", "Frozen test: evaluated once")]
    for i, (k, txt) in enumerate(items):
        y = y0 - 0.38 - i * 0.27
        fc, ec = KIND[k]
        ax.add_patch(FancyBboxPatch((x0, y - 0.08), 0.26, 0.16,
                                    boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fc, ec=ec, lw=1.3))
        ax.text(x0 + 0.38, y, txt, fontsize=7.4, va="center", color=C.INK)
    y = y0 - 0.38 - 5 * 0.27 - 0.05
    ax.plot([x0, x0 + 0.26], [y, y], color=FB, lw=2.2)
    ax.text(x0 + 0.38, y, "Feedback loop: inferences from\nresiduals transform the features",
            fontsize=7.4, va="center", color=FB, linespacing=1.25)
    ax.text(x0, y - 0.38, "Each iteration passes through each\nmodule once (no self-loops). "
            "Grey text\nnames the script for each step.",
            fontsize=7.2, va="top", color=C.MUTED, linespacing=1.3)


def unrolled(ax, v, t):
    """(b) unrolled workflow; bottom band of the figure (y from 0 to 4.2)."""
    ax.text(0.05, 4.18, "(b) The same workflow unrolled: iteration 1 → feedback loop → iteration 2",
            fontsize=9.5, fontweight="bold", va="top", color=C.INK)
    bw, bh = 1.33, 1.42
    xs = [0.72 + i * 1.515 for i in range(5)]
    y1, y2 = 2.95, 0.74

    ax.text(0.05, y1 + bh / 2 + 0.2, "Iteration 1", fontsize=8.4, fontweight="bold",
            color=C.INK, va="center")
    ax.text(0.05, y2 + bh / 2 + 0.2, "Iteration 2", fontsize=8.4, fontweight="bold",
            color=C.INK, va="center")

    gap = (v["Ridge"] - v["Ridge v2"]) / (v["Ridge"] - v["HGB"])
    row1 = [
        ("data", "Data", "A1 clean CSV,\n49,266 posts\ny = log1p(comments)\ngrouped 70/15/15\nsplit", "01_audit_split"),
        ("vis", "Visualization", "target shape (V01)\nsplit audit (V02)\ntrain-only EDA\n(V03)", "01_audit_split, 03"),
        ("model", "Models (ML)", "median baselines\nRidge v1 (additive)\nHGB (non-linear)\ngrouped 5-fold CV", "02_iteration1"),
        ("vis", "Visualization", f"obs vs est (Fig 1)\nval RMSE: Ridge v1\n{v['Ridge']:.3f}, HGB {v['HGB']:.3f}\nresiduals (Fig 2, 3)", "03_iteration1_figures"),
        ("know", "Knowledge", "E1 year U-shape\nE2 title hump\nE3 sub × type\nE4 sub × question\nE5 sub × era drift\nE6 shrink (no fix)", ""),
    ]
    row2 = [
        ("data", "Data (transformed)", "year spline\nlog-title spline\nsub × type cells\nsub × question cells\nper-sub year slope", "04_iteration2"),
        ("model", "Model", "Ridge v2: keep a\nblock only if CV\nRMSE drops ≥ 0.001\nHGB unchanged", "04_iteration2"),
        ("vis", "Visualization", f"ablation, before/\nafter, learned\neffects (Fig 4)\nval RMSE {v['Ridge v2']:.3f}\n{gap:.0%} of gap closed", "04b_iteration2_figures"),
        ("know", "Knowledge", "community × time\nstructure is real;\nextremes stay\nshrunk (E6)", ""),
        ("test", "Frozen test", f"once, n = 7,389\nRMSE (log):\nRidge v1 {t['Ridge']:.3f}\nRidge v2 {t['Ridge v2']:.3f}\nHGB {t['HGB']:.3f}", "05_final_test"),
    ]
    for y, row in ((y1, row1), (y2, row2)):
        for x, (kind, title, body, script) in zip(xs, row):
            node(ax, x, y, bw, bh, kind, title, body, script)
        for i in range(4):
            arrow(ax, (xs[i] + bw / 2, y), (xs[i + 1] - bw / 2, y))

    # the labelled feedback edge: Knowledge (iter 1) -> down -> left -> Data (iter 2)
    yf = (y1 - bh / 2 + y2 + bh / 2) / 2 + 0.02
    xs_end = xs[0] + 0.3
    ax.plot([xs[4], xs[4], xs_end], [y1 - bh / 2, yf, yf], color=FB, lw=2.4,
            solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((xs_end, yf), (xs_end, y2 + bh / 2), arrowstyle="-|>",
                                 mutation_scale=14, lw=2.4, color=FB, shrinkA=0, shrinkB=1))
    ax.text(3.45, yf + 0.005, "Feedback loop", ha="center", va="center", fontsize=9.2,
            fontweight="bold", color=FB,
            bbox=dict(fc="white", ec=FB, lw=1.2, boxstyle="round,pad=0.3"))
    ax.text(3.45, yf - 0.215, "inferences E1–E5 from residuals → transform the feature "
            "representation", ha="center", va="center", fontsize=7.2, color=FB,
            bbox=dict(fc="white", ec="none", pad=0.5))


def main():
    L.style()
    v = pd.read_csv(C.TABLES / "iter2_val_metrics.csv").set_index("model")["RMSE_log"]
    t = pd.read_csv(C.TABLES / "test_metrics.csv").set_index("model")["RMSE_log"]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    diamond(ax)
    key(ax)
    ax.plot([0.05, W - 0.05], [4.33, 4.33], color=C.GRID, lw=1)
    unrolled(ax, v, t)
    L.save(fig, "Fig_T3_0_workflow", selected=True)
    print("workflow diagram written")


if __name__ == "__main__":
    main()
