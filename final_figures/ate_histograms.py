"""Histograms of the final ATE after CURATE steers each dataset up or down (ATE-guided and vanilla pools),
with the original ATE and its CI, from results/RQ1_moving_ATE/{ate_runs,original_ate}.csv.

    python final_figures/ate_histograms.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

import style

EXPERIMENT = 'RQ1_moving_ATE'
FIG_SIZE = (30, 4.8)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 32, 27, 26, 31
SPINE_LW = 1.8
N_BINS = 40
Y_TOP = 110
RUNS_LABEL = '# Runs'
THOUSANDS = ('stackoverflow', 'acs')
# drawing order (vanilla below ATE-guided), colour, label, height of the mean-CI marker (fraction of Y_TOP)
SERIES = [
    ('vanilla', 'up', '#aed6f1', r'CURATE-Vanilla $\uparrow$', 0.93),
    ('ate_guided', 'up', style.C_POS, r'CURATE $\uparrow$', 0.85),
    ('vanilla', 'down', '#f9c2af', r'CURATE-Vanilla $\downarrow$', 0.77),
    ('ate_guided', 'down', style.C_NEG, r'CURATE $\downarrow$', 0.69),
]
LEGEND_ORDER = [r'CURATE $\uparrow$', r'CURATE-Vanilla $\uparrow$', r'CURATE $\downarrow$',
                r'CURATE-Vanilla $\downarrow$', 'Original ATE']


def load_tables():
    runs = pd.read_csv(style.results_path(EXPERIMENT, 'ate_runs.csv'), float_precision='round_trip')
    original = pd.read_csv(style.results_path(EXPERIMENT, 'original_ate.csv'), float_precision='round_trip')
    return runs, original.set_index('dataset')


def x_ticks(values, thousands):
    """Ticks at the given ATEs, rounded to 2 decimals or to thousands."""
    if thousands:
        return [round(v / 1000) * 1000 for v in values]
    return [round(v, 2) for v in values]


def draw_panel(ax, runs, original, ds, title=None, xlabel='Final ATE', rotation=25):
    """One dataset: the four histograms, their means and mean CIs, the original ATE and its CI."""
    d = runs[runs['dataset'] == ds]
    sel = {(pool, direction): d[(d['pool'] == pool) & (d['direction'] == direction)]
           for pool, direction, *_ in SERIES}
    ate = d['final_ate']
    pad = max((ate.max() - ate.min()) * 0.03, 1e-6)
    bins = np.linspace(ate.min() - pad, ate.max() + pad, N_BINS)
    for pool, direction, color, label, _ in SERIES:
        ax.hist(sel[pool, direction]['final_ate'].to_numpy(), bins=bins, color=color, alpha=style.PASTEL_ALPHA,
                edgecolor='white', label=label)

    orig_ate, orig_lo, orig_hi = (float(original.at[ds, c]) for c in ('original_ate', 'ci_low', 'ci_high'))
    ax.axvline(orig_ate, color='black', lw=2.5, label='Original ATE')
    for pool, direction, color, *_ in SERIES:
        vanilla = pool == 'vanilla'
        ax.axvline(sel[pool, direction]['final_ate'].mean(), color=color, lw=1.5 if vanilla else 2,
                   ls='--' if vanilla else '-.')
    ax.set_ylim(0, 115)

    for pool, direction, color, _, y_frac in SERIES:
        s = sel[pool, direction]
        m, lo, hi = s['final_ate'].mean(), s['ci_low'].mean(), s['ci_high'].mean()
        ax.errorbar(m, Y_TOP * y_frac, xerr=[[m - lo], [hi - m]], fmt='o', color=color, markersize=5, capsize=5,
                    capthick=1.8, elinewidth=2)
    ax.errorbar(orig_ate, Y_TOP * 0.99, xerr=[[orig_ate - orig_lo], [orig_hi - orig_ate]], fmt='o', color='black',
                markersize=7, capsize=6, capthick=2, elinewidth=2)

    ax.set_title(style.DISPLAY_NAME[ds] if title is None else title, fontsize=TITLE_SIZE, pad=4)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, labelpad=2)
    ax.tick_params(axis='x', rotation=rotation)
    means = [sel['ate_guided', 'down']['final_ate'].mean(), orig_ate, sel['ate_guided', 'up']['final_ate'].mean()]
    ax.xaxis.set_major_locator(FixedLocator(x_ticks(means, ds in THOUSANDS)))
    if ds in THOUSANDS:
        ax.xaxis.set_major_formatter(FuncFormatter(style.k_formatter))
    ax.grid(axis='y', alpha=0.3)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)


def legend_entries(ax):
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    return [by_label[label] for label in LEGEND_ORDER], LEGEND_ORDER


def figure_ate_histograms(runs, original):
    style.apply_style(font=36, ticks=TICK_SIZE, legend=LEGEND_SIZE)
    plt.rcParams.update({'axes.titlesize': TITLE_SIZE, 'axes.labelsize': LABEL_SIZE})
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=FIG_SIZE, sharey=True, layout='constrained')
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_panel(ax, runs, original, ds, xlabel='', rotation=0)
    axes[0].set_ylabel(RUNS_LABEL, fontsize=LABEL_SIZE, labelpad=1)
    style.fig_legend(fig, *legend_entries(axes[0]), ncol=5, handlelength=1.5)
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.03, wspace=0.04)
    style.save(fig, style.out_path('ate_histograms.pdf'), pad_inches=0.15)
    plt.close(fig)


def main():
    figure_ate_histograms(*load_tables())


if __name__ == '__main__':
    main()
