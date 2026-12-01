"""Shared style of the paper's figures: sizes, colours, error-bar series, saving, compact layout."""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, 'out')

COLUMN_WIDTH_IN = 3.337
TEXT_WIDTH_IN = 7.006
FIG_WIDTH_2COL = 36
FIG_WIDTH_1COL = FIG_WIDTH_2COL * COLUMN_WIDTH_IN / TEXT_WIDTH_IN

TIME_LABEL = 'Time (s)'
C_ORI = '#8a8a8a'
C_POS = '#1a6faf'
C_NEG = '#cb3b2f'
PASTEL_ALPHA = 0.55

DATASET_ORDER = ['compas', 'twins', 'adult', 'stackoverflow', 'acs']
DISPLAY_NAME = {
    'compas': 'COMPAS', 'twins': 'Twins', 'adult': 'Adult', 'stackoverflow': 'Stack Overflow',
    'acs': 'ACS', 'german_credit': 'German Credit',
}
DATASET_STYLE = {
    'compas':        {'color': '#cb3b2f', 'marker': 's'},
    'twins':         {'color': '#c98a2c', 'marker': 'D'},
    'adult':         {'color': '#1a6faf', 'marker': 'o'},
    'stackoverflow': {'color': '#6b5b95', 'marker': 'v'},
    'acs':           {'color': '#3a9ea5', 'marker': 'P'},
    'german_credit': {'color': '#4a9c6d', 'marker': '^'},
}


def results_path(experiment, name):
    """Path of a result table: results/<experiment>/<name>."""
    return os.path.join(REPO_ROOT, 'results', experiment, name)


def out_path(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def pastel(hex_color, alpha=PASTEL_ALPHA):
    """Solid colour equal to hex_color drawn at `alpha` over white."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = lambda c: round(c * alpha + 255 * (1 - alpha))
    return f'#{mix(r):02x}{mix(g):02x}{mix(b):02x}'


def k_formatter(x, pos):
    """Tick label in thousands: 100000 -> '100K'."""
    if x == 0:
        return '0'
    return f'{x/1000:.0f}K'


def apply_style(font=44, ticks=38, legend=36):
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({
        'font.size': font, 'axes.labelsize': font, 'axes.titlesize': font,
        'xtick.labelsize': ticks, 'ytick.labelsize': ticks,
        'legend.fontsize': legend,
    })


def errorbar(ax, x, mean, std=None, *, ds=None, color=None, marker=None, label=None, **kw):
    """One mean +- std series in the pastel palette; `ds` picks the dataset's colour and marker."""
    style = DATASET_STYLE.get(ds, {})
    ax.errorbar(
        x, mean, yerr=std,
        color=pastel(color or style.get('color')),
        marker=marker or style.get('marker'),
        label=label,
        linewidth=3, markersize=14, markeredgecolor='white', markeredgewidth=0.8,
        capsize=4, elinewidth=1.5, capthick=1.5, **kw,
    )
    ax.grid(alpha=0.3)


def fig_legend(fig, handles, labels, ncol=2, handlelength=2.2):
    fig.legend(handles, labels, loc='outside upper center', ncol=ncol,
               frameon=False, columnspacing=1.0, handletextpad=0.5,
               handlelength=handlelength)


def save(fig, path, pad_inches=0.03):
    fig.savefig(path, bbox_inches='tight', pad_inches=pad_inches)
    print(f'saved {path}')


def _panel_heights(fig):
    fig.canvas.draw()
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.has_data()]
    heights = [ax.get_position().height * fig.get_figheight() for ax in axes]
    rows = len({round(ax.get_position().y0, 3) for ax in axes})
    return sum(heights) / len(heights), rows


def compact(fig, drop_xlabels=(), shrink=0.89):
    """Compact layout of the body figures: drop the listed x-axis labels and shorten every data panel
    to `shrink` of its height by reducing the canvas height (fonts and width stay)."""
    tight = fig.get_layout_engine() is None

    def relayout():
        if tight:
            fig.tight_layout()

    h0, rows = _panel_heights(fig)
    for ax in fig.axes:
        if ax.get_xlabel().strip() in drop_xlabels:
            ax.set_xlabel('')
    relayout()
    for _ in range(6):
        h, _rows = _panel_heights(fig)
        delta = (h - shrink * h0) * rows
        if abs(delta) < 0.005:
            break
        fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() - delta)
        relayout()
    fig.canvas.draw()
