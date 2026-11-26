"""Render an unrolled workflow from an evidence-backed JSON record per task."""

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TASK = Path(__file__).resolve().parents[1]
FIELDS = ["task", "prepare", "analysis_1", "visual_1", "evidence",
          "transform", "analysis_2", "visual_2", "finding"]
BOXES = [
    ("prepare", "Prepare data", .025, .50, "initial"),
    ("analysis_1", "Analyze", .15, .77, "initial"),
    ("visual_1", "Visualize", .15, .23, "initial"),
    ("evidence", "Observed issue", .275, .50, "initial"),
    ("transform", "Transform", .45, .50, "revised"),
    ("analysis_2", "Analyze", .575, .77, "revised"),
    ("visual_2", "Visualize", .575, .23, "revised"),
    ("finding", "Reassess", .70, .50, "revised"),
]
WIDTH, HEIGHT = .108, .39
INK = "#1b2a38"


def load_records(files):
    records = []
    for file in files:
        record = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"{file} must contain one task record as a JSON object.")
        for field in FIELDS:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{file} requires a verified entry for {field}.")
            if field != "task" and len(fill(value, 23).splitlines()) > 6:
                raise ValueError(f"{file}: shorten {field} to fit the diagram.")
        records.append(record)
    if len({r["task"] for r in records}) != len(records):
        raise ValueError("Each workflow lane must have a distinct task name.")
    return records


def render(records, output):
    fig, axs = plt.subplots(len(records), 1, figsize=(17.6, 1.15 + 3.9 * len(records)),
                             squeeze=False, layout="constrained")
    fig.suptitle("Reddit all-time top posts · visual analytics workflow", x=.02, ha="left",
                 fontsize=18, weight="bold", color=INK)
    for ax, record in zip(axs[:, 0], records):
        ax.set(xlim=(0, .833), ylim=(0, 1.28))
        ax.set_axis_off()
        ax.text(.025, 1.22, record["task"], fontsize=13, color=INK, weight="bold")
        ax.text(.025, 1.10, "ITERATION 1", fontsize=9, color="#275668", weight="bold")
        ax.text(.45, 1.10, "ITERATION 2", fontsize=9, color="#884721", weight="bold")
        positions = {key: (x, y) for key, _, x, y, _ in BOXES}
        links = [
            ("prepare", "analysis_1"), ("prepare", "visual_1"),
            ("analysis_1", "evidence"), ("visual_1", "evidence"),
            ("evidence", "transform"),
            ("transform", "analysis_2"), ("transform", "visual_2"),
            ("analysis_2", "finding"), ("visual_2", "finding"),
        ]
        for start, end in links:
            x1, y1 = positions[start]
            x2, y2 = positions[end]
            feedback = start == "evidence"
            color = "#9c421c" if feedback else "#587080"
            ax.add_patch(FancyArrowPatch((x1 + WIDTH, y1), (x2, y2), arrowstyle="-|>",
                                         mutation_scale=13, color=color, linewidth=1.9 if feedback else 1.1))
            if feedback:
                ax.text((x1 + WIDTH + x2) / 2, y1 + .055, "Feedback loop", ha="center",
                        va="bottom", color=color, fontsize=9, weight="bold")
        for phase in (1, 2):
            x, upper = positions[f"analysis_{phase}"]
            _, lower = positions[f"visual_{phase}"]
            ax.add_patch(FancyArrowPatch((x + WIDTH / 2, upper - HEIGHT / 2),
                                         (x + WIDTH / 2, lower + HEIGHT / 2),
                                         arrowstyle="-|>", mutation_scale=13,
                                         color="#587080", linewidth=1.1))
        for key, title, x, y, phase in BOXES:
            bg, edge = ("#eaf3f6", "#6c97a5") if phase == "initial" else ("#fcf0e6", "#b9835f")
            ax.add_patch(FancyBboxPatch((x, y - HEIGHT / 2), WIDTH, HEIGHT,
                                        boxstyle="round,pad=0.002", fc=bg, ec=edge, lw=1.1))
            ax.text(x + .006, y + .145, title, fontsize=10, weight="bold", color=INK, va="top")
            ax.text(x + .006, y + .08, fill(record[key], 23), fontsize=8.6,
                    linespacing=1.13, va="top", color=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*", type=Path, help="One JSON file per verified task.")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.combined and (len(args.records) != 3 or not args.output):
        parser.error("--combined requires three verified task records and an explicit --output.")
    records = load_records(args.records or [TASK / "workflow/workflow_task2.json"])
    render(records, args.output or TASK.parent / "images/task2/task2_workflow.png")
