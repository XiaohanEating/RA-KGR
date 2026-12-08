"""RA-KGR 论文图的统一风格。

配色、字体与版式沿用 figures4papers 的约定（见 ../scientific-figure-making/references/api.md）：
主方法用深蓝，改进用绿色，对照用红色，背景与参考线用灰色；去掉上、右边框。
另按项目约定，图例与图中文字都放在带透明度的白底框上，防止被图形遮盖。
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    'blue_main': '#0F4D92',
    'blue_secondary': '#3775BA',
    'green_1': '#DDF3DE', 'green_2': '#AADCA9', 'green_3': '#8BCF8B',
    'red_1': '#F6CFCB', 'red_2': '#E9A6A1', 'red_strong': '#B64342',
    'neutral': '#CFCECE', 'neutral_dark': '#767676', 'highlight': '#FFD700',
    'teal': '#42949E', 'violet': '#9A4D8E',
}
# 论文里固定不变的角色配色：基础检索器灰，RA-KGR 蓝，训练无关的对照红，查表对照玫红
ROLE = {'base': PALETTE['neutral_dark'], 'ours': PALETTE['blue_main'],
        'ablation': PALETTE['blue_secondary'], 'control': PALETTE['red_strong'],
        'table': PALETTE['violet']}
WHITE_BOX = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='none', alpha=0.8)
HERE = Path(__file__).resolve().parent
FIGURES = HERE / 'figures'


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.0
    font_family: tuple = ('Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif')


def apply_publication_style(style=None):
    style = style or FigureStyle()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': list(style.font_family),
        'font.size': style.font_size, 'axes.linewidth': style.axes_linewidth,
        'axes.spines.right': False, 'axes.spines.top': False,
        'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })


def create_subplots(nrows=1, ncols=1, figsize=None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, np.atleast_1d(axes).ravel()


def legend_box(ax, **kwargs):
    """图例放在带透明度的白底框上。"""
    kwargs.setdefault('frameon', True)
    kwargs.setdefault('facecolor', 'white')
    kwargs.setdefault('framealpha', 0.8)
    kwargs.setdefault('edgecolor', 'none')
    return ax.legend(**kwargs)


def text_box(ax, x, y, text, **kwargs):
    """图中文字放在带透明度的白底框上。"""
    kwargs.setdefault('ha', 'center')
    kwargs.setdefault('va', 'center')
    return ax.text(x, y, text, bbox=dict(WHITE_BOX), **kwargs)


def unicode_minus(text):
    """把数字前面的半角负号换成正规的减号。"""
    return text.replace('-', '\u2212')


def finalize_figure(fig, name, formats=('png', 'pdf'), dpi=300, pad=1.5):
    """存到本项目的 figures/ 目录，返回写出的路径。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    written = []
    for suffix in formats:
        path = FIGURES / f'{name}.{suffix}'
        fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.08)
        written.append(path)
    plt.close(fig)
    return written
