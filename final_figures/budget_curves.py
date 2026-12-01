"""Final ATE vs insertion budget for three selection strategies on the two candidate pools (mean +- std over 100 pools):
Figure 5 (Adult, ACS) and the appendix row of the five datasets. Table: RQ4_baselines/budget_curves.csv.

    python final_figures/budget_curves.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

import style

TABLE = style.results_path('RQ4_baselines', 'budget_curves.csv')
SERIES = {  # (method, pool): colour, marker, legend label
    ('curate', 'ate_guided'): ('#1a6faf', 'o', 'CURATE'),
    ('curate', 'vanilla'): ('#7fb3e0', 'o', 'CURATE Vanilla'),
    ('one_shot', 'ate_guided'): ('#8c5a2b', 's', '1-shot CURATE'),
    ('one_shot', 'vanilla'): ('#d3a86c', 's', '1-shot Vanilla'),
    ('random', 'ate_guided'): ('#7d3c98', '^', 'Random CURATE'),
    ('random', 'vanilla'): ('#c49bd9', '^', 'Random Vanilla'),
}
BUDGET_LABEL = 'Budget (%)'
BODY_LINE = dict(markersize=11, linewidth=3, markeredgewidth=0.8, capsize=4, elinewidth=1.5, capthick=1.5)
ROW_LINE = dict(markersize=9, linewidth=2.5, markeredgewidth=0.6, capsize=3, elinewidth=1.2, capthick=1.2)


def load_curves():
    """{dataset: {(method, pool): mean and std of the final ATE per budget step}}."""
    df = pd.read_csv(TABLE)
    curves = {}
    for (ds, method, pool), d in df.groupby(['dataset', 'method', 'pool'], sort=False):
        curves.setdefault(ds, {})[method, pool] = (
            d.groupby('budget_pct')['ate_after'].agg(mean='mean', std='std').reset_index())
    return curves


def draw_panel(ax, curves, title, title_pad=8, line=ROW_LINE, layered=True):
    """One dataset, six series; `layered` stacks them in legend order with CURATE on top."""
    max_abs = 0.0
    for rank, (key, (color, marker, _)) in enumerate(SERIES.items()):
        df = curves[key]
        order = {'zorder': len(SERIES) - rank} if layered else {}
        ax.errorbar(df['budget_pct'], df['mean'], yerr=df['std'], color=color, marker=marker,
                    markeredgecolor='white', **order, **line)
        max_abs = max(max_abs, df['mean'].abs().max())
    ax.axhline(0, color='#8a8a8a', linewidth=1.75, linestyle=':', zorder=0)
    ax.set_title(title, pad=title_pad)
    ax.set_xlabel(BUDGET_LABEL, labelpad=2)
    ax.grid(alpha=0.3)
    if max_abs >= 1000:
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))


def legend_entries():
    handles = [Line2D([0], [0], color=color, marker=marker, markersize=11, linewidth=3, markeredgecolor='white',
                      markeredgewidth=0.8) for color, marker, _ in SERIES.values()]
    return handles, [label for _, _, label in SERIES.values()]


def figure_body(curves):
    style.apply_style(36, 30, 27)
    fig, axes = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 0.32), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.0)
    for ax, ds in zip(axes, ['adult', 'acs']):
        draw_panel(ax, curves[ds], style.DISPLAY_NAME[ds], title_pad=6, line=BODY_LINE, layered=False)
    axes[0].set_ylabel('ATE', labelpad=2)
    fig.legend(*legend_entries(), loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
               columnspacing=1.2, handletextpad=0.5, handlelength=1.8, labelspacing=0.25, borderaxespad=0, borderpad=0)
    style.compact(fig, drop_xlabels=(BUDGET_LABEL,))
    style.save(fig, style.out_path('budget_curves.pdf'), pad_inches=0.06)
    plt.close(fig)


def figure_all_datasets(curves):
    style.apply_style(36, 30, 34)
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL / 5.4),
                             layout='constrained')
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.015)
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_panel(ax, curves[ds], style.DISPLAY_NAME[ds])
    axes[0].set_ylabel('ATE', labelpad=2)
    fig.legend(*legend_entries(), loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=False,
               columnspacing=1.2, handletextpad=0.5, handlelength=1.8, borderaxespad=0, borderpad=0)
    style.save(fig, style.out_path('budget_curves_all_datasets.pdf'), pad_inches=0.06)
    plt.close(fig)


def main():
    curves = load_curves()
    figure_body(curves)
    figure_all_datasets(curves)


if __name__ == '__main__':
    main()
