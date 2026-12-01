"""Candidate pool size: Figure 7 (time of each stage, Adult and ACS) and the appendix rows (inserted tuples and
stage times vs pool size), from results/RQ4_pool_target_tolerance/pool_size_runs.csv.

    python final_figures/pool_size.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

import style

STAGES = [('Sampling', 'sampling_time_s', '#3a9ea5'), ('Selection', 'selection_time_s', '#c98a2c'),
          ('Feasibility check', 'feasibility_time_s', '#6b5b95')]
LINE_COLOR = style.pastel('#4a9c6d')
BODY_DATASETS = ['adult', 'acs']
BODY_HEIGHT = 6.221823437053953   # canvas height (in) before the compact step
BODY_LEGEND_Y = 1 + 0.02 * (style.FIG_WIDTH_1COL * 0.47) / BODY_HEIGHT   # gap as at 1.02 on a 0.47-ratio canvas


def load_runs():
    return pd.read_csv(style.results_path('RQ4_pool_target_tolerance', 'pool_size_runs.csv'),
                       float_precision='round_trip')


def per_pool_size(runs, dataset):
    """Per pool size: mean and std of the inserted tuples, mean time of each stage."""
    d = runs[runs.dataset == dataset]
    return d.groupby('pool_size_factor').agg(
        n=('n_inserted', 'mean'), n_std=('n_inserted', 'std'),
        **{col: (col, 'mean') for _, col, _ in STAGES}).reset_index()


def pool_ticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels([r'$|\mathcal{D}|$' if t == 1 else rf'${t}|\mathcal{{D}}|$' for t in ticks])


def draw_inserted(ax, g):
    ax.errorbar(g['pool_size_factor'], g['n'], yerr=g['n_std'], color=LINE_COLOR, marker='o', linewidth=3,
                markersize=12, markeredgecolor='white', markeredgewidth=0.8, capsize=4, elinewidth=1.5, capthick=1.5)
    ax.grid(alpha=0.3)


def draw_time(ax, g):
    """Stacked bars: mean time of sampling, selection and the feasibility check."""
    bottom = g['pool_size_factor'] * 0.0
    for label, col, color in STAGES:
        ax.bar(g['pool_size_factor'], g[col], bottom=bottom, color=color, alpha=style.PASTEL_ALPHA, width=0.72,
               label=label, edgecolor='white', linewidth=0.8)
        bottom = bottom + g[col]
    ax.grid(axis='y', alpha=0.3)


def draw_panel(ax, runs, dataset, kind):
    """One appendix panel: kind 'inserted' or 'time' vs the pool size."""
    g = per_pool_size(runs, dataset)
    if kind == 'inserted':
        draw_inserted(ax, g)
    else:
        draw_time(ax, g)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if kind == 'inserted' and g['n'].max() >= 5000:
        ax.yaxis.set_major_locator(MultipleLocator(1000))
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    pool_ticks(ax, [1, 5, 10])
    ax.set_xlabel('Pool size')


def figure_body(runs):
    style.apply_style(36, 30, 34)
    fig, axes = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_1COL, BODY_HEIGHT), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.0, hspace=0.0)
    for ax, ds in zip(axes, BODY_DATASETS):
        draw_time(ax, per_pool_size(runs, ds))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.set_title(style.DISPLAY_NAME[ds], pad=6)
        pool_ticks(ax, [1, 4, 7, 10])
        ax.set_xlabel('Pool size', labelpad=2)
    axes[0].set_ylabel(style.TIME_LABEL, labelpad=2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, BODY_LEGEND_Y), ncol=3, frameon=False,
               columnspacing=1.0, handletextpad=0.5, borderaxespad=0, borderpad=0)
    style.compact(fig, drop_xlabels=('Pool size',))
    style.save(fig, style.out_path('pool_size.pdf'), pad_inches=0.06)
    plt.close(fig)


def figure_row(runs, kind, name):
    style.apply_style(36, 36, 36)
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL / 5.4),
                             layout='constrained')
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.015)
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_panel(ax, runs, ds, kind)
    axes[0].set_ylabel('#Inserted tuples' if kind == 'inserted' else style.TIME_LABEL)
    if kind == 'time':
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False,
                   columnspacing=1.0, handletextpad=0.5)
    style.save(fig, style.out_path(name))
    plt.close(fig)


def main():
    runs = load_runs()
    figure_body(runs)
    figure_row(runs, 'inserted', 'pool_size_inserted.pdf')
    figure_row(runs, 'time', 'pool_size_time.pdf')


if __name__ == '__main__':
    main()
