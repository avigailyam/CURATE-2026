"""Feasibility distance (and inserted tuples as % of |D|) per target shift in both directions, over all attempts of
the full protocol: body panel with the default targets of Table 1, appendix pair. Reads target_attempts.csv.

    python final_figures/feasibility_vs_target.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

EXPERIMENT = 'RQ4_pool_target_tolerance'
DELTA = 0.15
DATASET_SIZE = {'compas': 6_210, 'twins': 23_968, 'adult': 32_561, 'stackoverflow': 38_090, 'acs': 1_188_308,
                'german_credit': 1_000}
DEFAULT_TARGET = {  # Table 1: initial ATE, default target, outcome range
    'compas': (0.033, 0.0, 1.0), 'twins': (-0.016, 0.0, 1.0), 'adult': (0.314, 0.0, 1.0),
    'stackoverflow': (13237, 0, 2_000_000), 'acs': (8774, 0, 660_000), 'german_credit': (0.13, 0.0, 1.0)}
LEGEND_ORDER = ['compas', 'stackoverflow', 'twins', 'acs', 'adult']   # three legend columns, filled top-down
GREY, MARK_GREY = '#999999', '#777777'


def load_attempts():
    return pd.read_csv(style.results_path(EXPERIMENT, 'target_attempts.csv'), float_precision='round_trip')


def series(attempts, dataset, column):
    """x = signed target shift (% of the outcome range); mean and std over all attempts; anchored at (0, 0)."""
    d = attempts[attempts.dataset == dataset]
    pts = [(0.0, 0.0, 0.0)]
    for direction, sign in (('down', -1), ('up', 1)):
        for i, g in d[d.direction == direction].groupby('target_index'):
            v = g[column].tolist()
            if column == 'n_inserted':
                v = [n / DATASET_SIZE[dataset] * 100 for n in v]
            pts.append((sign * 5 * (i + 1), np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
    pts.sort()
    return map(np.array, zip(*pts))


def outcomes(attempts, dataset):
    """Signed step -> 'rejected', 'short' (target not reached) or 'ok', by the majority of the runs."""
    res = {}
    d = attempts[attempts.dataset == dataset]
    for (direction, i), g in d.groupby(['direction', 'target_index']):
        n = g.run.nunique()
        accepted = g[g.passed]
        rejected, short = n - len(accepted), int((~accepted.target_reached).sum())
        sign = 1 if direction == 'up' else -1
        res[sign * (i + 1)] = 'rejected' if rejected >= n / 2 else 'short' if short >= n / 2 else 'ok'
    return res


def draw_shift_curve(ax, attempts, dataset):
    """Body: one dataset's feasibility distance per target shift; returns its default target's point."""
    color, marker = style.DATASET_STYLE[dataset]['color'], style.DATASET_STYLE[dataset]['marker']
    xs, ys, es = series(attempts, dataset, 'feasibility_distance')
    ax.errorbar(xs, ys, yerr=es, color=style.pastel(color), marker='none', linewidth=4.0, capsize=2, elinewidth=1.0,
                zorder=2)
    res = outcomes(attempts, dataset)
    for x, y in zip(xs, ys):
        if x == 0:
            continue
        if res.get(int(round(x / 5)), 'ok') == 'short':
            ax.plot([x], [y], linestyle='none', marker=marker, markersize=15, markerfacecolor='white',
                    markeredgecolor=style.pastel(color, 0.8), markeredgewidth=2.6, zorder=4)
        else:
            ax.plot([x], [y], linestyle='none', marker=marker, markersize=15, color=style.pastel(color),
                    markeredgecolor='white', markeredgewidth=0.6, zorder=4)
    initial, target, span = DEFAULT_TARGET[dataset]
    x0 = 100.0 * (target - initial) / span
    return x0, float(np.interp(x0, xs, ys))


def draw_series(ax, attempts, dataset, column):
    """Appendix: one dataset's mean (+- std) per signed target shift."""
    color, marker = style.DATASET_STYLE[dataset]['color'], style.DATASET_STYLE[dataset]['marker']
    xs, ys, es = series(attempts, dataset, column)
    ax.errorbar(xs, ys, yerr=es, color=style.pastel(color), marker=marker, markersize=11, linewidth=3,
                markeredgecolor='white', markeredgewidth=0.8, capsize=4, elinewidth=1.5)


def figure_body():
    attempts = load_attempts()
    style.apply_style(36, 30, 25)
    plt.rcParams['axes.labelsize'] = 34
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 0.34), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
    stars = [(ds, draw_shift_curve(ax, attempts, ds)) for ds in style.DATASET_ORDER]
    ax.axhline(DELTA, color=GREY, ls='--', lw=1.8, alpha=0.55, zorder=1)
    ax.text(0, 0.153, '$\\delta = 0.15$', color=GREY, fontsize=28, ha='center', va='bottom')
    for ds, (x0, y0) in stars:
        ax.plot([x0], [y0], linestyle='none', marker='*', markersize=42,
                markerfacecolor=style.pastel(style.DATASET_STYLE[ds]['color']), markeredgecolor='none',
                markeredgewidth=0, zorder=6)
    ax.set_xlabel('Target shift from initial ATE (% of outcome range)', labelpad=2)
    ax.set_ylabel('Feas. distance', labelpad=2)
    ax.set_xticks(range(-40, 41, 20))
    ax.set_xlim(-41.5, 41.5)
    ax.set_yticks([0, 0.1, 0.2])
    ax.grid(alpha=0.3)
    marks = [Line2D([], [], linestyle='none', marker='o', markersize=15, color=MARK_GREY, markeredgecolor='white',
                    markeredgewidth=0.6, label='Target reached'),
             Line2D([], [], linestyle='none', marker='o', markersize=15, markerfacecolor='white',
                    markeredgecolor=MARK_GREY, markeredgewidth=2.6, label='Not reached'),
             Line2D([], [], linestyle='none', marker='*', markersize=36, markerfacecolor=MARK_GREY,
                    markeredgecolor='none', markeredgewidth=0, label='Default target (Table 1)')]
    ax.set_ylim(bottom=-0.02, top=0.345)
    ax.legend(handles=marks, loc='upper left', ncol=3, frameon=False, fontsize=27, columnspacing=1.3,
              handletextpad=0.3, handlelength=1.0, borderaxespad=0.15)
    handles = [Line2D([], [], color=style.pastel(style.DATASET_STYLE[ds]['color']),
                      marker=style.DATASET_STYLE[ds]['marker'], markersize=14, linewidth=6.5, markeredgecolor='white',
                      label=style.DISPLAY_NAME[ds]) for ds in style.DATASET_ORDER]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=6, frameon=False, fontsize=28,
               columnspacing=0.9, handletextpad=0.35, handlelength=1.8, borderaxespad=0, borderpad=0)
    style.compact(fig, shrink=0.95)
    style.save(fig, style.out_path('feasibility_vs_target.pdf'), pad_inches=0.02)
    plt.close(fig)


def figure_appendix():
    attempts = load_attempts()
    style.apply_style(36, 30, 36)
    fig, axes = plt.subplots(2, 1, figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 1.1), layout='constrained')
    panels = [('n_inserted', 'Inserted tuples (% of $|\\mathcal{D}|$)'), ('feasibility_distance', 'Feas distance')]
    for ax, (column, ylabel) in zip(axes, panels):
        for ds in LEGEND_ORDER:
            draw_series(ax, attempts, ds, column)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(-40, 41, 20))
        ax.grid(alpha=0.3)
    axes[1].axhline(DELTA, color=GREY, ls='--', lw=1.8, alpha=0.55, zorder=1)
    axes[1].set_xlabel('Target distance from initial ATE (% of range)')
    axes[1].text(-42, 0.152, '$\\delta$', color=GREY, fontsize=30, va='bottom')
    handles = [Line2D([], [], color=style.pastel(style.DATASET_STYLE[ds]['color']),
                      marker=style.DATASET_STYLE[ds]['marker'], markersize=11, linewidth=3, markeredgecolor='white',
                      label=style.DISPLAY_NAME[ds]) for ds in LEGEND_ORDER]
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False, columnspacing=1.0,
               handletextpad=0.5, handlelength=1.5)
    fig.get_layout_engine().set(h_pad=0.3, hspace=0.05)
    style.save(fig, style.out_path('feasibility_vs_target_all.pdf'), pad_inches=0.1)
    plt.close(fig)


def main():
    figure_body()
    figure_appendix()


if __name__ == '__main__':
    main()
