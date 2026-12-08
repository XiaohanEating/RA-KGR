"""Fixed-reader changes and same-candidate comparison with QAS-Retriever."""

from matplotlib.patches import Patch

from rakgr.analysis import paper_tables as tables
from common import (BLUE, DATASETS, GRAY, INK, ORANGE, PALE_BLUE, TEAL,
                    WIDTH, bar_style, frame, numbers, panel_heading, plt, quantitative_axis,
                    signed, text_box)

QA = (("命中率", "Hit rate", TEAL), ("F1", "Macro-F1", BLUE))


def qa_bars(ax, y, row):
    for offset, (key, name, color) in zip((-0.17, 0.17), QA):
        value, low, high = numbers(row[key + suffix]
                                   for suffix in ("差", "区间下限", "区间上限"))
        ax.barh(y + offset, value, height=0.30, zorder=2, **bar_style(color, "/" if key == "F1" else ""))
        ax.errorbar(value, y + offset, xerr=[[value - low], [high - value]],
                    color=INK, lw=0.7, capsize=1.5, zorder=3)


def qas_scores(root, dataset):
    rows = tables.read_csv(root / "results" / "baseline" / f"compare_{dataset}.csv")
    comparison = {(row["指标"], row["方法甲"], row["方法乙"]): row
                  for row in rows if int(row["K"]) == 100}
    for metric, title in ((tables.LONG["aes"], "AES"), (tables.LONG["ecc"], "ECC"),
                          (tables.LONG["tri"], "Triple recall"), (tables.LONG["ans"], "Answer recall")):
        ours = comparison[metric, "base", "rakgr"]
        qas = comparison[metric, "base", "qas"]
        direct = comparison[metric, "rakgr", "qas"]
        yield title, numbers((ours["甲"], qas["乙"], ours["乙"])), -100 * float(direct["差"])


def downstream_comparison(root):
    fig = plt.figure(num="fig06_qa_and_retriever_comparison", figsize=(WIDTH, 5.05))
    fig.subplots_adjust(left=0.181, right=0.98, bottom=0.105, top=0.835)
    outer = fig.add_gridspec(1, 2, width_ratios=(1.24, 1), wspace=0.45)
    left = outer[0].subgridspec(2, 1, height_ratios=(2.15, 1), hspace=0.53)
    alignment, reference = [fig.add_subplot(cell) for cell in left]
    comparison = outer[1].subgridspec(2, 1, hspace=0.41)
    panel_heading(alignment, "a", "Answer quality with a fixed reader", x=-0.45, y=1.315)
    frame(alignment, [Patch(label=name, **bar_style(color, "/" if key == "F1" else "")) for key, name, color in QA],
          x=-0.43, y=1.17, ncol=2)
    reason = root / "results" / "phase4" / "reason"
    evidence = (("救回", "Restored"), ("保持齐备", "Sufficient in both"),
                ("破坏", "Lost sufficiency"))
    for i, (dataset, title) in enumerate(DATASETS.items()):
        aligned = {row["证据变化"]: row for row in tables.read_csv(reason / f"qa_{dataset}_alignment.csv")}
        y_start = i * 4.05
        text_box(alignment, -0.43, y_start - 0.84, title, ha="left",
                 transform=alignment.get_yaxis_transform(), fontweight="bold", color=INK)
        for j, (key, name) in enumerate(evidence):
            row = aligned[f"答案证据：{key}"]
            y = y_start + j
            text_box(alignment, -0.43, y, f"{name} ({int(row['题数']):,})", ha="left",
                     transform=alignment.get_yaxis_transform(), fontsize=6.95, color=INK)
            qa_bars(alignment, y, row)
        ax = fig.add_subplot(comparison[i])
        colors = (GRAY, ORANGE, BLUE)
        if i == 0:
            panel_heading(ax, "b", "Same-candidate retrieval", x=-0.22, y=1.43)
            frame(ax, [Patch(label=method, **bar_style(color, h)) for h, color, method in
                       zip(("", "/", "xx"), colors, ("SubgraphRAG", "QAS-Retriever", "RA-KGR"))],
                  x=-0.23, y=1.24, ncol=3, fontsize=6.7)
        text_box(ax, 0, 1.006, title, ha="left", va="bottom", transform=ax.transAxes,
                 fontsize=7.8, fontweight="bold", color=INK)
        ax.axhspan(-0.50, 0.52, color=PALE_BLUE, zorder=0)
        for y, (name, values, gap) in enumerate(qas_scores(root, dataset)):
            text_box(ax, -0.025, y, name, ha="right", transform=ax.get_yaxis_transform(),
                     fontsize=7.1, color=INK)
            for offset, value, color, h in zip((-0.28, 0, 0.28), values, colors, ("", "/", "xx")):
                ax.barh(y + offset, value, height=0.245, zorder=2, **bar_style(color, h))
                text_box(ax, value + 1.16, y + offset, f"{value:.1f}", ha="left",
                         fontsize=6.5, color=INK)
            if name == "AES":
                text_box(ax, 1, 1.006, f"AES {signed(gap)} pp vs QAS", ha="right", va="bottom",
                         transform=ax.transAxes, fontsize=6.7, fontweight="bold", color=BLUE)
        ax.set(xlim=(0, 108), ylim=(3.57, -0.59), yticks=[], xticks=(0, 25, 50, 75, 100))
        if i == 1:
            ax.set_xlabel("Retrieval score (%)")
        quantitative_axis(ax)
        ax.spines["left"].set_visible(False)

    rows = {row["变化方向"]: row for row in tables.read_csv(reason / "qa_cwq_breadth.csv")
            if row["变化特征"] == "关键三元组"}
    text_box(reference, -0.43, 1.19, "CWQ · Reference triples with sufficient evidence in both",
             ha="left", va="top", transform=reference.transAxes, fontsize=7.1,
             fontweight="bold", color=INK)
    for y, (key, label) in enumerate((("更少", "Fewer"), ("不变", "Unchanged"), ("更多", "More"))):
        row = rows[key]
        text_box(reference, -0.43, y, f"{label} ({int(row['题数']):,})", ha="left",
                 transform=reference.get_yaxis_transform(), fontsize=7.1, color=INK)
        qa_bars(reference, y, row)
    alignment.set(xlim=(-88, 30), xticks=(-80, -60, -40, -20, 0, 20), ylim=(6.58, -1.28), yticks=[])
    reference.set(xlim=(-17, 11), xticks=(-15, -10, -5, 0, 5, 10), ylim=(2.54, -0.55), yticks=[],
                  xlabel="Change (percentage points)")
    for ax in (alignment, reference):
        quantitative_axis(ax, zero=True)
        ax.spines["left"].set_visible(False)
    return fig
