"""Retrieval performance, selection stability, and risk calibration."""

from collections import Counter
import json

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from rakgr.analysis import paper_tables as tables
from common import (BLUE, DATASETS, GRAY, INK, LIGHT_BLUE, ORANGE, PALE_BLUE,
                    TEAL, WIDTH, bar_style, frame, interval, numbers, panel_heading, plt,
                    quantitative_axis, signed, text_box)

METRICS = {"aes": ("AES", BLUE, "o"), "ecc": ("ECC", ORANGE, "s")}


def metric_legend():
    return [Line2D([], [], color=color, marker=marker, label=label, markersize=4)
            for label, color, marker in METRICS.values()]


def retrieval_grid(root):
    fig = plt.figure(num="fig03_retrieval_and_grid", figsize=(WIDTH, 3.55))
    fig.subplots_adjust(left=0.113, right=0.975, bottom=0.181, top=0.83, wspace=0.55)
    grid = fig.add_gridspec(1, 2, width_ratios=(0.95, 1.98))
    forest = fig.add_subplot(grid[0])
    panel_heading(forest, "a", "Test-set gain", x=-0.22, y=1.23)
    frame(forest, metric_legend(), x=-0.19, y=1.105, ncol=2)
    heat = grid[1].subgridspec(2, 2, wspace=0.18, hspace=0.58)
    cmap = LinearSegmentedColormap.from_list("gain", ["#CF7449", "#F4F6F7", "#4486B5"])
    norm = TwoSlopeNorm(vmin=-4.2, vcenter=0, vmax=4.2)
    weight_labels = [f"{float(weight):g}" for weight in tables.WEIGHTS]
    for dataset_index, (dataset, dataset_name) in enumerate(DATASETS.items()):
        source = tables.Source(root, dataset)
        forest.axhspan(dataset_index - 0.33, dataset_index + 0.33,
                      color="#F4F7FA", zorder=0)
        for metric_index, (metric, (label, color, marker)) in enumerate(METRICS.items()):
            bounds = numbers(tables.interval_values(source.intervals["rakgr"], metric))
            y = dataset_index + (-0.15, 0.15)[metric_index]
            interval(forest, y, bounds, color, marker)
            text_box(forest, bounds[2] + 0.11, y, signed(bounds[0]), ha="left",
                     fontsize=7.2, color=color)
            ax = fig.add_subplot(heat[dataset_index, metric_index])
            if dataset_index == metric_index == 0:
                panel_heading(ax, "b", "Validation grid", x=-0.28, y=1.53)
            baseline = tables.validation_values(source, metric)["base"]
            values = tables.validation_grid(source, metric)
            gains = np.array([[100 * (values[(span, weight)] - baseline)
                               for weight in tables.WEIGHTS] for span in tables.RANGES])
            im = ax.imshow(gains, cmap=cmap, norm=norm, aspect="auto")
            for (i, j), value in np.ndenumerate(gains):
                text_box(ax, j, i, signed(value, 1), fontsize=6.45, color=INK)
            config = source.selection["rakgr"]
            span = "全部" if config["anchors"] is None else str(config["anchors"])
            selected_row = tables.RANGES.index(span)
            selected_col = tables.WEIGHTS.index(str(config["lam"]))
            ax.add_patch(Rectangle((selected_col - 0.475, selected_row - 0.475), 0.95, 0.95,
                                   fill=False, edgecolor=INK, linewidth=1.25, zorder=5))
            ax.set_title(f"{dataset_name} · {label}", fontsize=7.8, color=INK, pad=4)
            ax.set_xticks(range(len(weight_labels)), weight_labels)
            ax.set_yticks(range(3), ("100", "300", "All") if metric_index == 0 else [""] * 3)
            ax.tick_params(length=0, pad=2.5, labelsize=6.6)
            ax.spines[["bottom", "left"]].set_visible(False)
    forest.set(yticks=(0, 1), yticklabels=tuple(DATASETS.values()), xlim=(-1.05, 5.15),
               ylim=(1.48, -0.48), xticks=(-1, 0, 1, 2, 3, 4, 5),
               xlabel="Change (percentage points)")
    forest.tick_params(axis="y", length=0)
    quantitative_axis(forest, zero=True)
    fig.text(0.739, 0.105, r"Reranking weight $\lambda$", ha="center", fontsize=7.3, color=INK)
    fig.text(0.469, 0.519, "Predecessor range", ha="center", va="center",
             rotation=90, fontsize=7.3, color=INK)
    colorbar_axis = fig.add_axes([0.623, 0.051, 0.225, 0.019])
    colorbar = fig.colorbar(im, cax=colorbar_axis, orientation="horizontal", ticks=(-4, 0, 4))
    colorbar.ax.tick_params(labelsize=6.5, pad=1)
    colorbar.outline.set_linewidth(0.45)
    text_box(colorbar_axis, 1.11, 0.48, "Change (pp)", ha="left",
             transform=colorbar_axis.transAxes, fontsize=6.7, color=INK)
    return fig


FORM_LABELS = {
    "C": "Bidirectional",
    "F": "Bidirectional + sibling",
    "G": "Risk-weighted mixture",
    "P": "Bidirectional + packaging",
    "Q": "Risk-weighted mixture + packaging",
}


def selection_latency(root):
    fig = plt.figure(num="fig04_selection_and_latency", figsize=(WIDTH, 4.35))
    fig.subplots_adjust(left=0.24, right=0.955, bottom=0.12, top=0.82)
    grid = fig.add_gridspec(1, 2, width_ratios=(0.88, 1.13), wspace=0.75)
    stable_ax, timing_ax = [fig.add_subplot(cell) for cell in grid]
    panel_heading(stable_ax, "a", "Validation resampling", x=-0.99, y=1.23)
    panel_heading(timing_ax, "b", "Retrieval latency", x=-0.42, y=1.23)
    frame(stable_ax, [Patch(label="With partner score", **bar_style(BLUE, "")),
                      Patch(label="Without partner score", **bar_style("#B7C4CE", "/"))],
          x=-0.97, y=1.12, ncol=2)
    frame(timing_ax, [Patch(label="Mean", **bar_style(TEAL, "")),
                      Patch(label="95th percentile", **bar_style(ORANGE, "/"))],
          x=-0.42, y=1.12, ncol=2)
    for i, (dataset, title) in enumerate(DATASETS.items()):
        phase = root / "results" / "phase3"
        rows = tables.read_csv(phase / "diagnostics" / dataset / "selection_stability.csv")
        counts = Counter()
        for row in rows:
            counts[row["形式"].split()[0], row["支持度"]] += int(row["选中次数"])
        total = sum(counts.values())
        group_start = i * 6.1
        text_box(stable_ax, -0.98, group_start - 0.88, title, ha="left",
                 transform=stable_ax.get_yaxis_transform(), fontweight="bold", color=INK)
        for j, (form, label) in enumerate(FORM_LABELS.items()):
            y = group_start + j
            with_score = 100 * counts[form, "乘伙伴得分"] / total
            without = 100 * counts[form, "不乘伙伴得分"] / total
            stable_ax.barh(y, with_score, height=0.56, zorder=2, **bar_style(BLUE))
            stable_ax.barh(y, without, left=with_score, height=0.56, zorder=2, **bar_style("#B7C4CE", "/"))
            text_box(stable_ax, -0.07, y, label, ha="right",
                     transform=stable_ax.get_yaxis_transform(), fontsize=6.7, color=INK)
            text_box(stable_ax, with_score + without + 1.5, y, f"{with_score + without:g}",
                     ha="left", fontsize=6.7, color=INK)
        selected, capped = tables.read_timing(phase / dataset / "test" / "timing_summary.csv")
        # Show end-to-end measurements for every reranked configuration.
        trials = [("SubgraphRAG", selected, "基础")]
        if dataset == "webqsp":
            trials.extend([("RA-KGR · top 100", capped, "合计"), ("RA-KGR · all", selected, "合计")])
        else:
            trials.append(("RA-KGR · top 100", selected, "合计"))
        y_start = (0.1, 4)[i]
        text_box(timing_ax, -0.42, y_start - 0.93, title, ha="left",
                 transform=timing_ax.get_yaxis_transform(), fontweight="bold", color=INK)
        bar_start = 10
        for j, (name, row, prefix) in enumerate(trials):
            y = y_start + j
            text_box(timing_ax, -0.035, y, name, ha="right",
                     transform=timing_ax.get_yaxis_transform(), fontsize=7.1, color=INK)
            for offset, field, color in ((-0.15, "均值", TEAL), (0.15, "95分位", ORANGE)):
                ms = float(row[prefix + field])
                timing_ax.barh(y + offset, ms - bar_start, left=bar_start, height=0.24,
                               zorder=2, **bar_style(color, "/" if offset > 0 else ""))
                label = f"{ms:.1f}" if ms < 1000 else f"{ms:,.0f}"
                text_box(timing_ax, ms * 1.11, y + offset, label, ha="left",
                         fontsize=6.65, color=INK)
    stable_ax.set(xlim=(0, 67), ylim=(10.7, -1.34), yticks=[],
                  xticks=(0, 20, 40, 60), xlabel="Selections (%)")
    timing_ax.set(xscale="log", xlim=(10, 29000), ylim=(6.05, -1.43), yticks=[],
                  xlabel="End-to-end latency (ms, log scale)")
    timing_ax.set_xticks((10, 100, 1000, 10000), ("10", "100", "1,000", "10,000"))
    timing_ax.minorticks_off()
    for ax in (stable_ax, timing_ax):
        quantitative_axis(ax)
        ax.spines["left"].set_visible(False)
    return fig


STRATA_LABELS = {
    "一跳": "1 hop", "两跳": "2 hops", "三跳及以上": "≥3 hops",
    "一个主题实体": "1 topic entity", "两个及以上主题实体": "≥2 topic entities",
}


def strata_calibration(root):
    fig = plt.figure(num="fig05_strata_and_calibration", figsize=(WIDTH, 4.44))
    fig.subplots_adjust(left=0.173, right=0.975, bottom=0.108, top=0.82)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.3, 1), wspace=0.32)
    forest = fig.add_subplot(grid[0])
    calibration = grid[1].subgridspec(2, 1, hspace=0.40)
    panel_heading(forest, "a", "Retrieval gain by question type", x=-0.385, y=1.23)
    frame(forest, metric_legend(), x=-0.37, y=1.12, ncol=2)
    y = 0
    for i, (dataset, title) in enumerate(DATASETS.items()):
        folder = root / "results" / "phase3" / dataset / "test"
        rows = tables.read_csv(folder / "strata.csv")
        text_box(forest, -0.385, y, title, ha="left", color=INK, fontweight="bold",
                 transform=forest.get_yaxis_transform())
        y += 0.83
        for row in rows:
            name = STRATA_LABELS[row["层"]]
            if row["层"] == "两跳":
                forest.axhspan(y - 0.38, y + 0.38, color=PALE_BLUE, zorder=0)
            text_box(forest, -0.38, y, f"{name} ({int(row['题数']):,})",
                     transform=forest.get_yaxis_transform(), ha="left", fontsize=7.1, color=INK)
            for j, (metric, (label, color, marker)) in enumerate(METRICS.items()):
                stem = "答案证据齐备" if metric == "aes" else "证据链完整"
                bounds = numbers(row[stem + key] for key in ("的差", "区间下限", "区间上限"))
                interval(forest, y + (-0.15, 0.15)[j], bounds, color, marker)
            y += 0.89
        y += 0.41
        ax = fig.add_subplot(calibration[i])
        if i == 0:
            panel_heading(ax, "b", "Calibration by risk quintile", x=-0.10, y=1.53)
            frame(ax, [Patch(label="Predicted", **bar_style(LIGHT_BLUE, "")),
                       Patch(label="Observed", **bar_style(TEAL, "/"))], x=-0.07, y=1.275, ncol=2)
        summary = json.loads((folder / "gate_quality_summary.json").read_text(encoding="utf-8"))
        bins = summary["校准"]
        x = np.arange(len(bins))
        for offset, key, color in ((-0.18, "链长风险", LIGHT_BLUE), (0.18, "两跳及以上占比", TEAL)):
            ax.bar(x + offset, [b[key] for b in bins], width=0.33, zorder=2, **bar_style(color, "/" if offset > 0 else ""))
        text_box(ax, 0.01, 1.015, f"{title}   AUC {summary['auc']:.3f}", ha="left",
                 va="bottom", transform=ax.transAxes, fontsize=7.65, color=INK, fontweight="bold")
        ax.set(ylim=(0, 1.05), yticks=(0, 0.5, 1))
        ax.set_xticks(x, range(1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i == 1:
            ax.set_xlabel("Risk quintile (low to high)")
        quantitative_axis(ax, horizontal=False)
    forest.set(xlim=(-20, 12), ylim=(y - 0.81, -0.47), yticks=[],
               xticks=(-20, -10, 0, 10), xlabel="Change (percentage points)")
    forest.spines["left"].set_visible(False)
    quantitative_axis(forest, zero=True)
    return fig
