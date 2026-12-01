"""Feasibility-tolerance sweep: total protocol time and inserted tuples per tolerance delta (log scales), hollow
where the feasibility check rejected every run. Reads tolerance_runs.csv.

    python final_figures/feasibility_tolerance.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

EXPERIMENT = 'RQ4_pool_target_tolerance'
LEGEND_ORDER = ['compas', 'stackoverflow', 'twins', 'acs', 'adult']   # four legend columns, filled top-down


def load_runs():
    return pd.read_csv(style.results_path(EXPERIMENT, 'tolerance_runs.csv'), float_precision='round_trip')


def points(runs, dataset, column):
    """Per delta: mean, std and whether no run was accepted; tuples of accepted attempts and of all rejected ones."""
    pts = []
    for delta, g in runs[runs.dataset == dataset].groupby('delta'):
        if column == 'total_time_s':
            v = g.groupby('run')[column].first().tolist()
        else:
            last = g.attempt == g.groupby('run').attempt.transform('max')
            v = g.loc[(g.status == 'rejected') | last, column].tolist()
        pts.append((delta, np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0, not (g.status == 'accepted').any()))
    return pts


def draw_tolerance(ax, runs, dataset, column):
    """One dataset's series: line through the means, error bars, hollow markers where no run was accepted."""
    color, marker = style.pastel(style.DATASET_STYLE[dataset]['color']), style.DATASET_STYLE[dataset]['marker']
    xs, ys, es, failed = zip(*points(runs, dataset, column))
    ax.plot(xs, ys, color=color, lw=3, zorder=2)
    for hollow in (False, True):
        sel = [i for i, fl in enumerate(failed) if fl == hollow]
        if not sel:
            continue
        ax.errorbar([xs[i] for i in sel], [ys[i] for i in sel], yerr=[es[i] for i in sel], ls='none', color=color,
                    marker=marker, markersize=11, markerfacecolor='white' if hollow else color,
                    markeredgecolor=color if hollow else 'white', markeredgewidth=2.0 if hollow else 0.8, capsize=4,
                    elinewidth=1.5, zorder=3)


def draw_panel(ax, runs, column, datasets=LEGEND_ORDER):
    for ds in datasets:
        draw_tolerance(ax, runs, ds, column)
    ax.set_xticks([0.05, 0.1, 0.15, 0.2])
    ax.grid(alpha=0.3)
    ax.set_yscale('log')


def figure_tolerance():
    runs = load_runs()
    style.apply_style(36, 30, 36)
    fig, axes = plt.subplots(2, 1, figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 1.1), layout='constrained')
    draw_panel(axes[0], runs, 'total_time_s')
    axes[0].set_ylabel('Total time (s)')
    draw_panel(axes[1], runs, 'n_inserted')
    axes[1].set_xlabel('Feasibility tolerance $\\delta$')
    axes[1].set_ylabel('# inserted tuples')
    handles = [Line2D([], [], color=style.pastel(style.DATASET_STYLE[ds]['color']),
                      marker=style.DATASET_STYLE[ds]['marker'], markersize=11, linewidth=3, markeredgecolor='white',
                      label=style.DISPLAY_NAME[ds]) for ds in LEGEND_ORDER]
    handles.append(Line2D([], [], color='#888888', marker='o', markersize=11, lw=0, markerfacecolor='white',
                          markeredgecolor='#888888', markeredgewidth=2.0, label='Feas failed'))
    fig.legend(handles=handles, loc='outside upper center', ncol=4, frameon=False, columnspacing=1.0,
               handletextpad=0.5, handlelength=1.5)
    fig.get_layout_engine().set(h_pad=0.3, hspace=0.05)
    style.save(fig, style.out_path('feasibility_tolerance.pdf'), pad_inches=0.1)
    plt.close(fig)


def main():
    figure_tolerance()


if __name__ == '__main__':
    main()
