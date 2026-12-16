"""Headless report figures for the paired H4 estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


FEATURES = {
    "token_length": "Длина с EOS, токенов",
    "mean_branching": "Среднее ветвление в каталоге",
    "mean_unseen_branching": "Среднее число ветвей вне train",
}
MODES = {
    "free": ("Свободная генерация", "#1167ab", "o"),
    "constrained": ("С ограничением каталогом", "#c04b17", "s"),
}
INK = "#162e44"
MUTED = "#496277"


def _number(value, pos=None):
    return f"{value:.4g}".replace(".", ",").replace("-", "−")


def _panel(ax, data, ranges):
    x = np.arange(len(ranges))
    for offset, (mode, (_, color, marker)) in zip((-.11, .11), MODES.items()):
        rows = data[data["mode"] == mode].set_index("group").reindex(ranges.index)
        values, low, high = rows[["delta", "low", "high"]].to_numpy(dtype=float).T
        valid = np.isfinite(values)
        ci = valid & np.isfinite(low) & np.isfinite(high)
        # A percentile interval need not enclose the point estimate.
        ax.vlines(x[ci] + offset, low[ci], high[ci], color=color, linewidth=1.6)
        for end in (low, high):
            ax.scatter(x[ci] + offset, end[ci], color=color, marker="_", s=48)
        ax.scatter(x[valid] + offset, values[valid], color=color, marker=marker, s=42, zorder=3)
    if data["delta"].isna().all():
        ax.text(.5, .68, "Нет парных оценок", transform=ax.transAxes, ha="center", color=MUTED)

    labels = [_number(a) if a == b else f"{_number(a)}–{_number(b)}" for a, b in ranges.to_numpy()]
    crowded = len(labels) * max(map(len, labels), default=0) > 40
    ax.set_xticks(x, labels, rotation=45 if crowded else 0)
    ax.set_xlim(-.52, len(x) - .48)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(_number))
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5eb", linewidth=.8)
    ax.axhline(0, color="#778d9e", linewidth=1, zorder=1)
    ax.margins(y=.13)


def save_plots(groups: pd.DataFrame, output_dir: Path, k: int):
    """Write a PNG for preview and a vector PDF for the report."""
    specs = [
        ("quality", "Качество рекомендаций", {"ndcg": "NDCG", "hr": "HR"}),
        ("popularity", "Популярность рекомендаций", {"arp": "ARP", "arp_valid": "ARP_valid"}),
    ]
    for filename, title, labels in specs:
        metrics = {f"{key}@{k}": f"Δ {label}@{k}" for key, label in labels.items()}
        frame = groups[groups["metric"].isin(metrics) & groups["feature"].isin(FEATURES)]
        if frame["delta"].isna().all():
            continue
        fig = Figure(figsize=(13.5, 7.4), facecolor="white")
        axes = fig.subplots(2, 3, sharex="col", sharey="row")
        fig.subplots_adjust(left=.09, right=.985, top=.77, bottom=.14, wspace=.1, hspace=.18)
        fig.text(.028, .91, title, color=INK, fontsize=21, weight="bold")
        fig.text(.03, .86, "CFlower − Flower   ·   95%-е доверительные интервалы по пользователям",
                 color=MUTED, fontsize=12)
        handles = [Line2D([], [], marker=marker, color=color, label=label, linestyle="none", markersize=8)
                   for label, color, marker in MODES.values()]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .97), frameon=False,
                   labelcolor=INK, handletextpad=.35, fontsize=11)
        for col, (feature, name) in enumerate(FEATURES.items()):
            subset = frame[frame["feature"] == feature]
            ranges = subset.groupby("group")[["minimum", "maximum"]].first()
            axes[0, col].set_title(name, color=INK, fontsize=12, weight="bold", pad=12)
            for row, (metric, label) in enumerate(metrics.items()):
                ax = axes[row, col]
                _panel(ax, subset[subset["metric"] == metric], ranges)
                if col == 0:
                    ax.set_ylabel(label, color=INK, fontsize=12, weight="bold", labelpad=10)
        for row, metric in enumerate(metrics):
            estimates = frame.loc[frame["metric"] == metric, ["delta", "low", "high"]]
            if not estimates.fillna(0).to_numpy().any():
                axes[row, 0].set_ylim(-1, 1)
                axes[row, 0].set_yticks([0])
        with rc_context({"pdf.fonttype": 42}):
            for ext in ("png", "pdf"):
                fig.savefig(output_dir / f"{filename}.{ext}", dpi=170, bbox_inches="tight", pad_inches=.18)
