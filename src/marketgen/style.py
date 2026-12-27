"""Publication plots for one-step tests and free-running trade / BBO rollouts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatter, MaxNLocator, ScalarFormatter

NAVY = "#18375E"
TEAL = "#008478"
SLATE = "#526683"
GRID = "#DBE3ED"
PALETTE = ["#973858", "#C96122", "#4677B4", "#008478"]
NUMBER_FONT = "STIXGeneral"
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", NUMBER_FONT],
    "mathtext.fontset": "stix",
    "axes.formatter.use_mathtext": True,
    "font.size": 11,
    "axes.labelsize": 11.5,
    "text.color": NAVY,
    "axes.labelcolor": SLATE,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.85,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
}


def percent_tick(value, position):
    """Format fractional ticks in the same math face as logarithmic axes."""
    return rf"${100 * value:g}\%$"


def _save(fig, out, stem):
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        # Matplotlib renders automatic tick numbers with the surrounding text face
        # even in math mode. Leave categorical ticks and units in the prose face.
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if isinstance(axis.get_major_formatter(), (ScalarFormatter, LogFormatter)):
                    for text in [*axis.get_majorticklabels(), axis.get_offset_text()]:
                        text.set_fontfamily(NUMBER_FONT)
        fig.savefig(directory / f"{stem}.png", dpi=190, bbox_inches="tight", pad_inches=0.16)
    finally:
        plt.close(fig)


def _legend(fig, labels, colors):
    handles = [Line2D([], [], color=color, linewidth=3.5) for color in colors]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, len(labels)),
        bbox_to_anchor=(0.5, 0.008),
        handlelength=1.5,
    )


def _colors(names):
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


@plt.rc_context(STYLE)
def plot_evaluation(out, tv, disc):
    """Compare marginal total variation distances and held-out discrimination.

    Map model names to {field: TV} in tv and to fit_discriminator output in
    disc. A missing TV is shown as a gap. Model order follows the input dict.
    """
    models = list(dict.fromkeys([*tv, *disc]))
    fields = list(dict.fromkeys(key for result in tv.values() for key in result))
    if not fields:
        raise ValueError("One-step plots require at least one TV metric")
    colors = _colors(models)
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, max(5.6, 1.8 + 0.48 * len(fields))),
        gridspec_kw={"width_ratios": [1.27, 1]},
    )
    positions = np.arange(len(fields))
    slot = 0.78 / len(tv)
    for i, (model, values) in enumerate(tv.items()):
        bars = np.asarray([values.get(label) for label in fields], dtype=float)
        y = positions + (i - (len(tv) - 1) * 0.5) * slot
        left.barh(y, bars, height=slot * 0.89, color=colors[model])
        missing = np.flatnonzero(~np.isfinite(bars))
        for j in missing:
            left.text(0, y[j], "  n/a", color=colors[model], va="center", fontsize=7.5)
    left.set_yticks(positions, [str(x).replace("_", " ").replace("%", r"$\%$") for x in fields])
    left.set_ylim(len(fields) - 0.5, -0.5)
    left.set_xlim(left=0, right=min(1.0, max(0.05, left.get_xlim()[1])))
    left.xaxis.set_major_locator(MaxNLocator(6))
    left.grid(axis="x")
    left.set_xlabel("Total variation distance")
    right.plot([0, 1], [0, 1], color="#92A5B8", linestyle=(0, (3, 3)), lw=1.2)
    for model, result in disc.items():
        if result and result.get("auc") is not None:
            right.plot(result["fpr"], result["tpr"], color=colors[model], lw=2)
    right.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
    right.set_aspect("equal", adjustable="box")
    right.grid(alpha=0.68)
    labels = []
    for model in models:
        auc = (disc.get(model) or {}).get("auc")
        value = "n/a" if auc is None else f"${auc:.3f}$"
        labels.append(f"{model}    AUC {value}")
    _legend(fig, labels, colors.values())
    fig.tight_layout(rect=(0, 0.08 + 0.045 * ((len(labels) - 1) // 4), 1, 0.995), w_pad=3)
    _save(fig, out, "one_step")
