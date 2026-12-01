"""Appendix figure: selection time (top) and |ATE change| (bottom) vs insertion budget for granularity values 5 to 160,
mean +- std over the candidate pools (100 per dataset, 5 on ACS). Table: RQ4_change_granularity/granularity_curves.csv.

    python final_figures/granularity.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import style

TABLE = style.results_path('RQ4_change_granularity', 'granularity_curves.csv')
TAUS = [5, 10, 20, 40, 80, 160]
SERIES_STYLE = {
    5: dict(color='#86b6ef', marker='o', markersize=8),
    10: dict(color='#6da7ec', marker='s', markersize=8),
    20: dict(color='#3987e5', marker='^', markersize=9),
    40: dict(color='#2a78d6', marker='D', markersize=9),
    80: dict(color='#1c5cab', marker='v', markersize=10),
    160: dict(color='#184f95', marker='P', markersize=11),
}


def load_curves():
    """{dataset: {granularity: mean and std of time and |ATE change| per budget step}}."""
    df = pd.read_csv(TABLE)
    curves = {}
    for (ds, g), d in df.groupby(['dataset', 'granularity'], sort=False):
        curves.setdefault(ds, {})[g] = d.groupby('budget_pct').agg(
            time_mean=('selection_time_s', 'mean'), time_std=('selection_time_s', 'std'),
            change_mean=('abs_ate_change', 'mean'), change_std=('abs_ate_change', 'std')).reset_index()
    return curves


def draw_panel(ax, curves, measure, ylabel, title):
    """One dataset: mean +- std of `measure` ('time' or 'change') per budget, one series per granularity."""
    for g in TAUS:
        df = curves[g]
        ax.errorbar(df['budget_pct'], df[f'{measure}_mean'], yerr=df[f'{measure}_std'], linewidth=2.5,
                    markeredgecolor='white', markeredgewidth=0.5, capsize=2.5, elinewidth=1.0, capthick=1.0,
                    **SERIES_STYLE[g])
    ax.set_title(title, pad=6)
    ax.set_xlabel('Budget (%)')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    means = pd.concat([curves[g][f'{measure}_mean'] for g in TAUS])
    if means.max() - means.min() > 5000:
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))


def figure_granularity(curves):
    style.apply_style(36, 30, 34)
    fig, axes = plt.subplots(2, len(style.DATASET_ORDER), squeeze=False,
                             figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL / 4.2), layout='constrained')
    for j, ds in enumerate(style.DATASET_ORDER):
        draw_panel(axes[0, j], curves[ds], 'time', style.TIME_LABEL if j == 0 else '', style.DISPLAY_NAME[ds])
        draw_panel(axes[1, j], curves[ds], 'change', '|ATE change|' if j == 0 else '', '')
        axes[0, j].set_xlabel('')
        axes[0, j].tick_params(labelbottom=False)
    fig.get_layout_engine().set(h_pad=0.05, w_pad=0.05, hspace=0.02, wspace=0.03)
    fig.align_ylabels(axes[:, 0])
    handles = [Line2D([0], [0], color=s['color'], marker=s['marker'], markersize=s['markersize'], linewidth=2.5,
                      markeredgecolor='white', markeredgewidth=0.5) for s in SERIES_STYLE.values()]
    fig.legend(handles, [f'granularity = {g}' for g in TAUS], loc='lower center', bbox_to_anchor=(0.5, 1.035), ncol=6,
               frameon=False, columnspacing=1.0, handletextpad=0.5, handlelength=1.5, borderaxespad=0, borderpad=0)
    style.save(fig, style.out_path('granularity.pdf'), pad_inches=0.03)
    plt.close(fig)


def main():
    figure_granularity(load_curves())


if __name__ == '__main__':
    main()
