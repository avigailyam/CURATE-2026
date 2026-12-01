"""Appendix figure: ATE under OLS, DR and DML before (Initial) and after CURATE's insertions (Final, mean of 100 runs),
95% confidence intervals, target range. Tables: RQ4_alternative_ATE_estimators/{initial,final}_estimates.csv.

    python final_figures/alt_estimators.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

EXPERIMENT = 'RQ4_alternative_ATE_estimators'
ESTIMATORS = ['OLS', 'DR', 'DML']
C_INITIAL, C_FINAL = '#1a6faf', '#4a9c6d'
BAR_W = 0.32
ERR_KW = dict(ecolor='black', elinewidth=1.5, capsize=4, capthick=1.5)


def read_table(name):
    return pd.read_csv(style.results_path(EXPERIMENT, name), float_precision='round_trip')


def load_estimates():
    """{dataset: {'target_ate', 'epsilon', estimator: ((ate, ci_low, ci_high) initial, same averaged over runs)}}."""
    initial, final = read_table('initial_estimates.csv'), read_table('final_estimates.csv')
    data = {}
    for row in initial.itertuples(index=False):
        runs = final[(final['dataset'] == row.dataset) & (final['estimator'] == row.estimator)].sort_values('run')
        d = data.setdefault(row.dataset, {'target_ate': row.target_ate, 'epsilon': row.epsilon})
        d[row.estimator] = ((row.ate, row.ci_low, row.ci_high),
                            tuple(float(np.mean(runs[c].to_numpy())) for c in ('ate', 'ci_low', 'ci_high')))
    return data


def draw_panel(ax, d, title=None):
    """One dataset: Initial and Final bars per estimator over the target range."""
    target, eps = d['target_ate'], d['epsilon']
    ax.axhspan(target - eps, target + eps, color='#c9d6e3', alpha=0.5, zorder=0)
    ax.axhline(target - eps, color='crimson', ls='--', lw=1.5, zorder=1)
    ax.axhline(target + eps, color='crimson', ls='--', lw=1.5, zorder=1, label='Target ATE Range')
    ax.axhline(target, color='gray', ls='--', lw=1.2, zorder=1)
    x = np.arange(len(ESTIMATORS))
    for i, est in enumerate(ESTIMATORS):
        (ini, ini_lo, ini_hi), (fin, fin_lo, fin_hi) = d[est]
        ax.bar(x[i] - BAR_W / 2, ini, BAR_W, yerr=[[ini - ini_lo], [ini_hi - ini]], error_kw=ERR_KW,
               color=C_INITIAL, hatch='//', edgecolor='white', linewidth=1.2,
               label='Initial ATE' if i == 0 else None, zorder=2)
        ax.bar(x[i] + BAR_W / 2, fin, BAR_W, yerr=[[fin - fin_lo], [fin_hi - fin]], error_kw=ERR_KW,
               color=C_FINAL, hatch='\\\\', edgecolor='white', linewidth=1.2,
               label='Final ATE' if i == 0 else None, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(ESTIMATORS)
    if title is not None:
        ax.set_title(title)
    ax.grid(axis='y', alpha=0.3)


def figure_alt_estimators(data):
    style.apply_style(30, 24, 28)
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=(style.FIG_WIDTH_2COL, 6.226), layout='constrained')
    for ax, ds in zip(axes, style.DATASET_ORDER):
        draw_panel(ax, data[ds], style.DISPLAY_NAME[ds])
    axes[0].set_ylabel('ATE')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0326), ncol=3, frameon=False,
               borderaxespad=0, borderpad=0)
    style.save(fig, style.out_path('alt_estimators.pdf'), pad_inches=0.1)
    plt.close(fig)


def main():
    figure_alt_estimators(load_estimates())


if __name__ == '__main__':
    main()
