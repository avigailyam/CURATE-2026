"""Greedy-only vs clustering-only selection: Figure 6 (Adult, ACS) and the appendix rows (inserted tuples and
selection time vs pool size and vs granularity), from results/RQ4_greedy_vs_clustering/.

    python final_figures/greedy_vs_clustering.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

import style

PROCEDURES = {'greedy': ('Greedy only', '#8c5a2b', 's'), 'clustering': ('Clustering only', '#7d3c98', '^')}
BODY_DATASETS = ['adult', 'acs']


def load_runs(name):
    return pd.read_csv(style.results_path('RQ4_greedy_vs_clustering', name), float_precision='round_trip')


def pool_ticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels([r'$|\mathcal{D}|$' if t == 1 else rf'${t}|\mathcal{{D}}|$' for t in ticks])


def draw_series(ax, runs, x, measure, offsets, markersize):
    """Mean +- std over the runs of each procedure; the x offsets keep the two lines apart."""
    for off, (proc, (label, color, marker)) in zip(offsets, PROCEDURES.items()):
        g = runs[runs.procedure == proc].groupby(x)[measure].agg(['mean', 'std']).reset_index()
        ax.errorbar(g[x] + off, g['mean'], yerr=g['std'], color=style.pastel(color), marker=marker, label=label,
                    linewidth=3, markersize=markersize, markeredgecolor='white', markeredgewidth=0.8,
                    capsize=4, elinewidth=1.5, capthick=1.5)
    ax.grid(alpha=0.3)


def draw_pool_size(ax, runs, dataset, measure):
    """One appendix panel: `measure` (n_inserted or selection_time_s) vs the pool size."""
    d = runs[runs.dataset == dataset]
    draw_series(ax, d, 'pool_size_factor', measure, (-0.06, 0.06), 12)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if d[measure].max() >= 5000:
        ax.yaxis.set_major_locator(MultipleLocator(1000))
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    pool_ticks(ax, [1, 5, 10])
    ax.set_xlabel('Pool size')


def draw_granularity(ax, runs, dataset, measure, log=False):
    """One appendix panel: `measure` (n_inserted or selection_time_s) vs the granularity."""
    d = runs[runs.dataset == dataset]
    draw_series(ax, d, 'granularity', measure, (-3, -1), 12)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=8)
    if log:
        ax.set_yscale('log')
    elif d[measure].max() - d[measure].min() >= 2000:
        ax.yaxis.set_major_locator(MultipleLocator(1000))
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:,.0f}'))
    ax.set_xticks([1, 100, 200])
    ax.set_xlabel('Granularity')


def legend(fig, markersize, **kw):
    handles = [Line2D([0], [0], color=style.pastel(c), marker=m, markersize=markersize, linewidth=3,
                      markeredgecolor='white', markeredgewidth=0.8) for _, c, m in PROCEDURES.values()]
    fig.legend(handles, [label for label, _, _ in PROCEDURES.values()], loc='lower center',
               bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, columnspacing=1.0, handletextpad=0.5, **kw)


def figure_body(runs):
    style.apply_style(36, 30, 34)
    fig, axes = plt.subplots(2, 2, sharex='col', figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 0.47),
                             layout='constrained')
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.0, hspace=0.0)
    for j, ds in enumerate(BODY_DATASETS):
        d = runs[runs.dataset == ds]
        for i, measure in enumerate(['selection_time_s', 'n_inserted']):
            ax = axes[i, j]
            draw_series(ax, d, 'pool_size_factor', measure, (-0.06, 0.06), 11)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
            if measure == 'n_inserted' and d[measure].max() >= 5000:
                ax.yaxis.set_major_locator(MultipleLocator(1000))
                ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
        axes[0, j].set_title(style.DISPLAY_NAME[ds], pad=6)
        pool_ticks(axes[1, j], [1, 4, 7, 10])
        axes[1, j].set_xlabel('Pool size', labelpad=2)
    axes[0, 0].set_ylabel(style.TIME_LABEL, labelpad=2)
    axes[1, 0].set_ylabel('#Tuples', labelpad=2)
    fig.align_ylabels(axes[:, 0])
    legend(fig, 11, borderaxespad=0, borderpad=0)
    style.compact(fig, drop_xlabels=('Pool size',))
    style.save(fig, style.out_path('greedy_vs_clustering.pdf'), pad_inches=0.06)
    plt.close(fig)


def figure_row(draw, runs, measure, ylabel, name, **kw):
    style.apply_style(36, 36, 36)
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL / 5.4),
                             layout='constrained')
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.015)
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw(ax, runs, ds, measure, **kw)
    axes[0].set_ylabel(ylabel)
    legend(fig, 12)
    style.save(fig, style.out_path(name))
    plt.close(fig)


def main():
    pool = load_runs('pool_size_runs.csv')
    gran = load_runs('granularity_runs.csv')
    figure_body(pool)
    figure_row(draw_pool_size, pool, 'n_inserted', '#Inserted tuples', 'greedy_vs_clustering_pool_size_inserted.pdf')
    figure_row(draw_pool_size, pool, 'selection_time_s', style.TIME_LABEL, 'greedy_vs_clustering_pool_size_time.pdf')
    figure_row(draw_granularity, gran, 'n_inserted', '#Inserted tuples',
               'greedy_vs_clustering_granularity_inserted.pdf')
    figure_row(draw_granularity, gran, 'selection_time_s', style.TIME_LABEL,
               'greedy_vs_clustering_granularity_time.pdf', log=True)


if __name__ == '__main__':
    main()
