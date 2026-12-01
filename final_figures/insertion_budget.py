"""Figure 4: selection time and |ATE change| vs insertion budget (mean +- std, 100 pools per dataset); faded after x,
the last step before the median first failing feasibility check. Table: RQ3_insertion_budget/budget_curves.csv.

    python final_figures/insertion_budget.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

import style

TABLE = style.results_path('RQ3_insertion_budget', 'budget_curves.csv')
ROWS = (['compas', 'twins', 'adult'], ['stackoverflow', 'acs'])
LEGEND_ORDER = ['compas', 'stackoverflow', 'twins', 'acs', 'adult']  # 3 columns filled top-down
SIZE = {'compas': '6K', 'twins': '24K', 'adult': '33K', 'stackoverflow': '38K', 'acs': '1188K', 'german_credit': '1K'}
LINE = dict(markersize=11, linewidth=3, markeredgecolor='white', markeredgewidth=0.8, capsize=4, elinewidth=1.5,
            capthick=1.5)
FADE = 0.30


def load_curves():
    """Per dataset: mean and std per budget step, and the median first failing budget (None if no run fails)."""
    df = pd.read_csv(TABLE)
    curves = {}
    for ds, d in df.groupby('dataset', sort=False):
        agg = d.groupby('budget_pct').agg(
            time_mean=('selection_time_s', 'mean'), time_std=('selection_time_s', 'std'),
            change_mean=('abs_ate_change', 'mean'), change_std=('abs_ate_change', 'std')).reset_index()
        first_fail = d[d['feasibility_pass'].eq(False)].groupby('run')['budget_pct'].min()
        agg.attrs['wall'] = int(np.median(first_fail)) if len(first_fail) else None
        curves[ds] = agg
    return curves


def draw_panel(ax, curves, datasets, measure, ylabel, mark_every=2):
    """Mean +- std of `measure` ('time' or 'change') per budget for each dataset."""
    line = dict(LINE, markevery=mark_every, errorevery=mark_every)
    for ds in datasets:
        df, color, marker = curves[ds], style.DATASET_STYLE[ds]['color'], style.DATASET_STYLE[ds]['marker']
        x, m, s = df['budget_pct'], df[f'{measure}_mean'], df[f'{measure}_std']
        wall = df.attrs['wall']
        if wall is None:
            ax.errorbar(x, m, yerr=s, color=color, marker=marker, **line)
            continue
        k = int((x >= wall).idxmax())
        ax.errorbar(x.iloc[:k], m.iloc[:k], yerr=s.iloc[:k], color=color, marker=marker, **line)
        ax.errorbar(x.iloc[k - 1:], m.iloc[k - 1:], yerr=s.iloc[k - 1:], color=style.pastel(color, FADE), marker=marker,
                    **line)
        ax.plot(x.iloc[k - 1], m.iloc[k - 1], marker='x', color=color, markersize=15, markeredgewidth=3.0, zorder=5)
    ax.set_xlabel('Budget spent (%)')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if max(curves[ds][f'{measure}_mean'].max() for ds in datasets) >= 10_000:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}K' if v else '0'))


def figure_insertion_budget(curves):
    style.apply_style(36, 30, 32)
    width = style.FIG_WIDTH_1COL * 1.18
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(width, width * 0.44), layout='constrained')
    for row, datasets in zip(axes, ROWS):
        draw_panel(row[0], curves, datasets, 'time', 'Time (s)')
        draw_panel(row[1], curves, datasets, 'change', '|ATE change|')
    for ax in axes[0]:
        ax.set_xlabel('')
    for ax in axes.flat:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        ax.set_ylabel(ax.get_ylabel(), labelpad=2, fontsize=32)
    for ax in axes[1]:
        ax.set_xlabel('Budget spent (%)', labelpad=2)
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    handles = [Line2D([0], [0], color=style.DATASET_STYLE[ds]['color'], marker=style.DATASET_STYLE[ds]['marker'],
                      markersize=11, linewidth=3, markeredgecolor='white', markeredgewidth=0.8) for ds in LEGEND_ORDER]
    labels = [f'{style.DISPLAY_NAME[ds]} ({SIZE[ds]})' for ds in LEGEND_ORDER]
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.0, hspace=0.0)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.018), ncol=3, frameon=False,
               columnspacing=0.8, handletextpad=0.4, handlelength=1.4, borderaxespad=0, borderpad=0)
    style.compact(fig, drop_xlabels=('Budget spent (%)',))
    style.save(fig, style.out_path('insertion_budget.pdf'), pad_inches=0.06)
    plt.close(fig)


def main():
    figure_insertion_budget(load_curves())


if __name__ == '__main__':
    main()
