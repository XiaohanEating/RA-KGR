"""Build the four manuscript data figures from the project root."""

from pathlib import Path
import sys
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parents[1])]

from style import FigureStyle, apply_publication_style
from common import plt
from retrieval import retrieval_grid, selection_latency, strata_calibration
from answers import downstream_comparison


def main():
    font = "Times New Roman"
    font_manager.findfont(font, fallback_to_default=False)
    apply_publication_style(FigureStyle(font_size=8, axes_linewidth=0.6))
    plt.rcParams.update({
        "font.family": font,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "legend.fontsize": 7.4,
        "mathtext.default": "regular",
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold",
        "mathtext.bfit": f"{font}:bold:italic",
        "mathtext.fallback": None,
    })
    output = ROOT / "paper" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for draw in (retrieval_grid, selection_latency, strata_calibration, downstream_comparison):
        fig = draw(ROOT)
        name = fig.get_label()
        fig.savefig(output / f"{name}.pdf", facecolor="white")
        fig.savefig(output / f"{name}.png", dpi=600, facecolor="white")
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
