"""Draws the evaluation data produced by model/ml/evaluation.py.

Each function returns a matplotlib Figure. A PyQt6 page can show it with
FigureCanvasQTAgg(figure), and a script can save it with figure.savefig().
No business logic here: everything shown is computed in the Model.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure


def roc_pr_figure(rocs, prs) -> Figure:
    """ROC and precision-recall curves for several models side by side."""
    fig = Figure(figsize=(10, 4))
    ax_roc, ax_pr = fig.subplots(1, 2)
    for r in rocs:
        ax_roc.plot(r.fpr, r.tpr, label=f"{r.model_name} (AUC {r.auc:.2f})")
    for p in prs:
        ax_pr.plot(p.recall, p.precision, label=f"{p.model_name} (AUC {p.auc:.2f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    if prs:
        ax_pr.axhline(prs[0].baseline, color="k", ls="--", lw=0.8)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def calibration_figure(calibrations) -> Figure:
    fig = Figure(figsize=(5, 4))
    ax = fig.add_subplot()
    for c in calibrations:
        ax.plot(c.mean_predicted, c.observed_rate, marker="o", label=c.model_name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfectly calibrated")
    ax.set(xlabel="Predicted success probability", ylabel="Observed success rate",
           title="Calibration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def learning_curve_figure(data) -> Figure:
    fig = Figure(figsize=(5, 4))
    ax = fig.add_subplot()
    for mean, std, label in ((data.train_mean, data.train_std, "train"),
                             (data.val_mean, data.val_std, "cross-validation")):
        ax.plot(data.train_sizes, mean, marker="o", label=label)
        ax.fill_between(data.train_sizes, mean - std, mean + std, alpha=0.2)
    ax.set(xlabel="Training samples", ylabel="Accuracy",
           title=f"Learning curve: {data.model_name}")
    ax.legend()
    fig.tight_layout()
    return fig


def grasp_configuration_figure(data, arrow_length: float = 0.04) -> Figure:
    """3-D plot of hand positions around the object with an arrow for each
    approach direction, green for successful grasps and red for failures
    (like Figure 1 of the coursework brief)."""
    fig = Figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    for label, colour, name in ((1, "tab:green", "success"), (0, "tab:red", "failure")):
        rows = data.success == label
        if not rows.any():
            continue
        p, d = data.positions[rows], data.directions[rows]
        ax.quiver(p[:, 0], p[:, 1], p[:, 2], d[:, 0], d[:, 1], d[:, 2],
                  length=arrow_length, color=colour, linewidth=0.8,
                  label=f"{name} ({int(rows.sum())})")
    ax.scatter([0], [0], [0], color="tab:blue", s=60, marker="s", label="object centre")
    span = np.abs(data.positions).max() if len(data.positions) else 0.1
    ax.set(xlim=(-span, span), ylim=(-span, span), zlim=(-span, span),
           xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax.set_box_aspect((1, 1, 1))
    ax.set_title(f"{data.title}\narrows: approach direction ({data.direction_source})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def confusion_figure(data) -> Figure:
    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot()
    ax.imshow(data.matrix, cmap="Blues")
    ticks = range(len(data.labels))
    ax.set_xticks(ticks, data.labels)
    ax.set_yticks(ticks, data.labels)
    high = data.matrix.max() / 2
    for i in ticks:
        for j in ticks:
            value = data.matrix[i, j]
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > high else "black")
    ax.set(xlabel="Predicted", ylabel="True", title=f"Confusion matrix: {data.model_name}")
    fig.tight_layout()
    return fig
