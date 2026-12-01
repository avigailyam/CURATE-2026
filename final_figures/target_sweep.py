"""Target sweep: inserted tuples per target (body: Adult and ACS; appendix: every dataset) and the time of each
protocol stage per upward target shift (appendix). Reads target_runs.csv and target_protocol_runs.csv.

    python final_figures/target_sweep.py
"""
import statistics as st

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

import style

EXPERIMENT = 'RQ4_pool_target_tolerance'
LINE = '#cb3b2f'
FADE, RING_ALPHA = 0.30, 0.8
MARK_LABELS = ['Target reached', 'Target not reached', 'Feasibility check failed']
BODY = dict(marker='o', size=14, x_size=19, ring=3.0, linewidth=2.6, capsize=3, elinewidth=1.2)
ROW = dict(marker='^', size=12, x_size=17, ring=2.5, linewidth=3, capsize=4, elinewidth=1.5)
STAGES = [('Sampling', 'sampling_time_s', '#3a9ea5'), ('Selection', 'selection_time_s', '#c98a2c'),
          ('Feasibility check', 'feasibility_time_s', '#6b5b95')]


def load_runs():
    return pd.read_csv(style.results_path(EXPERIMENT, 'target_runs.csv'), float_precision='round_trip')


def load_protocol_runs():
    return pd.read_csv(style.results_path(EXPERIMENT, 'target_protocol_runs.csv'), float_precision='round_trip')


def sweep(runs, dataset, x, majority):
    """Per target: x, mean and std of the inserted tuples, and its mark (all runs, or at least half if majority)."""
    xs, ys, es, kinds = [], [], [], []
    for _, g in runs[runs.dataset == dataset].groupby('target_index'):
        n = g['n_inserted'].tolist()
        rejected = int((g.status == 'rejected').sum())
        short = int(((g.status == 'accepted') & ~g.target_reached).sum())
        need = len(n) / 2 if majority else len(n)
        xs.append(g[x].iloc[0])
        ys.append(st.mean(n))
        es.append(st.stdev(n))
        kinds.append('rejected' if rejected >= need else 'short' if short >= need else 'ok')
    return xs, ys, es, kinds


def _draw_sweep(ax, xs, ys, es, kinds, marker, size, x_size, ring, linewidth, capsize, elinewidth):
    col, faded = style.pastel(LINE), style.pastel(LINE, FADE)
    eb = dict(linestyle='--', linewidth=linewidth, marker='none', capsize=capsize, elinewidth=elinewidth,
              capthick=elinewidth, zorder=2)
    wall = kinds.index('rejected') if 'rejected' in kinds else None
    if wall is None:
        ax.errorbar(xs, ys, yerr=es, color=col, **eb)
    else:
        ax.errorbar(xs[:wall + 1], ys[:wall + 1], yerr=es[:wall + 1], color=col, **eb)
        ax.errorbar(xs[wall:], ys[wall:], yerr=es[wall:], color=faded, **eb)
    for x, y, kind in zip(xs, ys, kinds):
        if kind == 'rejected':
            ax.plot([x], [y], linestyle='none', marker='x', color=LINE, markersize=x_size, markeredgewidth=ring,
                    zorder=6)
        elif kind == 'short':
            ax.plot([x], [y], linestyle='none', marker=marker, markersize=size, markerfacecolor='white',
                    markeredgecolor=style.pastel(LINE, RING_ALPHA), markeredgewidth=ring, zorder=5)
        else:
            ax.plot([x], [y], linestyle='none', marker=marker, markersize=size, color=col, markeredgecolor='white',
                    markeredgewidth=0.8, zorder=5)
    ax.grid(alpha=0.3)


def _shift_axis(ax, step):
    ax.set_xticks([2 * step, 5 * step, 8 * step])
    if step >= 1000:
        ax.xaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    ax.set_xlabel('Target shift')


def legend_handles(marker, size, x_size, ring, linewidth, **_):
    col, faded = style.pastel(LINE), style.pastel(LINE, FADE)
    ln = dict(linestyle='--', linewidth=linewidth)
    return [Line2D([0], [0], color=col, marker=marker, markersize=size, markeredgecolor='white', markeredgewidth=0.8,
                   **ln),
            Line2D([0], [0], color=col, marker=marker, markersize=size, markerfacecolor='white',
                   markeredgecolor=style.pastel(LINE, RING_ALPHA), markeredgewidth=ring, **ln),
            Line2D([0], [0], color=faded, marker='x', markersize=x_size, markeredgecolor=LINE, markeredgewidth=ring,
                   **ln)]


def draw_target_panel(ax, runs, dataset):
    """Body panel: inserted tuples per target ATE."""
    xs, ys, es, kinds = sweep(runs, dataset, 'target_ate', majority=False)
    _draw_sweep(ax, xs, ys, es, kinds, **BODY)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=6)
    ax.set_xlabel('Target ATE ($v$)', labelpad=2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    if max(xs) >= 1000:
        ax.xaxis.set_major_formatter(FuncFormatter(style.k_formatter))


def draw_inserted_panel(ax, runs, dataset):
    """Appendix panel: inserted tuples per upward target shift."""
    xs, ys, es, kinds = sweep(runs, dataset, 'target_shift', majority=True)
    _draw_sweep(ax, xs, ys, es, kinds, **ROW)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=8)
    _shift_axis(ax, xs[0])
    if max(ys) >= 5000:
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))


def draw_time_panel(ax, protocol, dataset):
    """Appendix panel: mean time of each protocol stage per upward target shift, stacked."""
    up = protocol[(protocol.dataset == dataset) & (protocol.direction == 'up')]
    groups = [g for _, g in up.groupby('target_index')]
    xs = [g.target_shift.iloc[0] for g in groups]
    bottom = [0.0] * len(xs)
    for label, column, color in STAGES:
        vals = [st.mean(g[column].tolist()) for g in groups]
        ax.bar(xs, vals, bottom=bottom, color=style.pastel(color), width=0.72 * xs[0], label=label, hatch='//',
               edgecolor=color, linewidth=0.8)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ymax = max(bottom) * 1.14
    ax.set_ylim(0, ymax)
    for x, b, g in zip(xs, bottom, groups):
        if (g.status == 'rejected').all():
            ax.text(x, min(b + ymax * 0.02, ymax * 0.97), r'$\times$', ha='center', va='bottom', fontsize=26,
                    fontweight='bold', color=STAGES[2][2])
    ax.grid(axis='y', alpha=0.3)
    ax.set_title(style.DISPLAY_NAME[dataset], pad=8)
    _shift_axis(ax, xs[0])


def _row(n):
    style.apply_style(36, 36, 36)
    fig, axes = plt.subplots(1, n, figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL / 5.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.015)
    return fig, axes


def figure_body():
    runs = load_runs()
    style.apply_style(36, 30, 34)
    fig, axes = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_1COL, style.FIG_WIDTH_1COL * 0.31), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.0)
    for ax, ds in zip(axes, ['adult', 'acs']):
        draw_target_panel(ax, runs, ds)
    axes[0].set_ylabel('#Tuples', labelpad=8)
    fig.legend(legend_handles(**BODY), MARK_LABELS, loc='lower center', bbox_to_anchor=(0.5, 1.03), ncol=3,
               frameon=False, fontsize=26, columnspacing=1.2, handletextpad=0.5, handlelength=2.6, borderaxespad=0,
               borderpad=0)
    style.compact(fig, drop_xlabels=('Target ATE ($v$)',))
    style.save(fig, style.out_path('target_sweep.pdf'), pad_inches=0.06)
    plt.close(fig)


def figure_inserted_row():
    runs = load_runs()
    fig, axes = _row(len(style.DATASET_ORDER))
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_inserted_panel(ax, runs, ds)
    axes[0].set_ylabel('#Inserted tuples')
    fig.legend(legend_handles(**ROW), MARK_LABELS, loc='lower center', bbox_to_anchor=(0.5, 1.03), ncol=3,
               frameon=False, fontsize=30, columnspacing=1.2, handletextpad=0.5, handlelength=2.6, borderaxespad=0,
               borderpad=0)
    style.save(fig, style.out_path('target_sweep_inserted.pdf'))
    plt.close(fig)


def figure_time_row():
    protocol = load_protocol_runs()
    fig, axes = _row(len(style.DATASET_ORDER))
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_time_panel(ax, protocol, ds)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].set_ylabel(style.TIME_LABEL)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False,
               columnspacing=1.0, handletextpad=0.5)
    for ax in axes:
        if ax.get_ylim()[1] >= 1000:
            ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    style.save(fig, style.out_path('target_sweep_time.pdf'))
    plt.close(fig)


def main():
    figure_body()
    figure_inserted_row()
    figure_time_row()


if __name__ == '__main__':
    main()
