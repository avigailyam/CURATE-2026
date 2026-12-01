"""Subgroup ATE before and after CURATE equalizes it: COMPAS by race, Adult by sex.
Reads results/RQ1_CATE/cate_before.csv and cate_runs.csv.

    python final_figures/cate_subgroups.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

FIGSIZE = (14, 4.5)
FONT_SCALE = 1.1
BAR_WIDTH = 0.34
C_BEFORE, C_AFTER = 'steelblue', 'indianred'
GROUPS = {'compas': ['white', 'non_white'], 'adult': ['female', 'non_female']}
GROUP_LABEL = {'white': 'White', 'non_white': 'Non-White', 'female': 'Female', 'non_female': 'Non-Female'}
PLUS_MINUS = chr(0xB1)


def load_cate():
    read = lambda name: pd.read_csv(style.results_path('RQ1_CATE', name), float_precision='round_trip')
    return read('cate_before.csv'), read('cate_runs.csv')


def added_label(n):
    """'+mean+-std' inserted tuples of a group; one decimal when the mean rounds to 0."""
    d = 1 if round(n.mean()) == 0 else 0
    return f'+{n.mean():.{d}f}{PLUS_MINUS}{n.std():.{d}f}'


def panel_values(before, runs, dataset):
    """Per group: ATE before, mean ATE after, their CI extents (below, above) and the inserted-tuple label."""
    v = {'ate_before': [], 'err_before': [[], []], 'ate_after': [], 'err_after': [[], []], 'added': []}
    for g in GROUPS[dataset]:
        b = before[(before.dataset == dataset) & (before.group == g)].iloc[0]
        r = runs[(runs.dataset == dataset) & (runs.group == g)].sort_values('run', kind='stable')
        ate_after = np.mean(r.ate.tolist())
        v['ate_before'].append(b.ate)
        v['err_before'][0].append(b.ate - b.ci_low)
        v['err_before'][1].append(b.ci_high - b.ate)
        v['ate_after'].append(ate_after)
        v['err_after'][0].append(ate_after - np.mean(r.ci_low.tolist()))
        v['err_after'][1].append(np.mean(r.ci_high.tolist()) - ate_after)
        v['added'].append(added_label(r.n_inserted.to_numpy()))
    return v


def draw_bars(ax, v):
    x = np.arange(2)
    kw = dict(alpha=0.40, edgecolor='white', capsize=5)
    before = ax.bar(x - BAR_WIDTH / 2, v['ate_before'], BAR_WIDTH, color=C_BEFORE, label='Before',
                    yerr=v['err_before'], **kw)
    after = ax.bar(x + BAR_WIDTH / 2, v['ate_after'], BAR_WIDTH, color=C_AFTER, label='After',
                   yerr=v['err_after'], **kw)
    return before, after


def value_text(ax, bar, y, value, color):
    ax.text(bar.get_x() + bar.get_width() / 2, y, f'{value:.4f}',
            ha='center', va='bottom', fontsize=16 * FONT_SCALE, fontweight='bold', color=color)


def added_text(ax, x, y, text):
    ax.text(x, y, text, ha='center', va='bottom', fontsize=18 * FONT_SCALE,
            color='black', fontstyle='italic', fontweight='bold')


def set_groups(ax, dataset):
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS[dataset]], fontsize=24 * FONT_SCALE)


def draw_compas(ax, v):
    bars_b, bars_a = draw_bars(ax, v)
    ax.set_ylim(-0.07, 0.13)
    for i, (bar, val) in enumerate(zip(bars_b, v['ate_before'])):
        value_text(ax, bar, val + v['err_before'][1][i] + 0.002, val, C_BEFORE)
    for i, (bar, val) in enumerate(zip(bars_a, v['ate_after'])):
        value_text(ax, bar, val + v['err_after'][1][i] + 0.002, val, C_AFTER)
        added_text(ax, bar.get_x() + bar.get_width() / 2 - 0.015, 0.002, v['added'][i])
    set_groups(ax, 'compas')
    ax.set_yticks(np.arange(-0.06, 0.126, 0.035))
    ax.set_ylabel('ATE', fontsize=23 * FONT_SCALE)
    ax.tick_params(axis='y', labelsize=20 * FONT_SCALE)
    ax.set_title(style.DISPLAY_NAME['compas'], fontsize=24 * FONT_SCALE)
    ax.legend(fontsize=20, loc='lower right')
    ax.grid(axis='y', alpha=0.3)


def draw_adult(ax, v):
    bars_b, bars_a = draw_bars(ax, v)
    ymax = max(list(v['ate_before']) + [v['ate_after'][i] + v['err_after'][1][i] for i in range(2)]) * 1.38
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, 0.51, 0.1))
    for bar, val in zip(bars_b, v['ate_before']):
        value_text(ax, bar, val + 0.003 + 0.016, val, C_BEFORE)
    for i, (bar, val) in enumerate(zip(bars_a, v['ate_after'])):
        value_text(ax, bar, val + v['err_after'][1][i] + 0.003 + 0.001, val, C_AFTER)
        added_text(ax, bar.get_x() + bar.get_width() / 2, ymax * 0.325, v['added'][i])
    set_groups(ax, 'adult')
    ax.set_ylabel('ATE', fontsize=23 * FONT_SCALE)
    ax.set_title(style.DISPLAY_NAME['adult'], fontsize=24 * FONT_SCALE)
    ax.tick_params(axis='y', labelsize=20 * FONT_SCALE)
    ax.legend(fontsize=20, loc='upper right')
    ax.grid(axis='y', alpha=0.3)


def figure_cate():
    before, runs = load_cate()
    plt.rcParams.update(plt.rcParamsDefault)
    fig, (ax_c, ax_a) = plt.subplots(1, 2, figsize=FIGSIZE)
    draw_compas(ax_c, panel_values(before, runs, 'compas'))
    draw_adult(ax_a, panel_values(before, runs, 'adult'))
    fig.tight_layout()
    return fig


def main():
    style.save(figure_cate(), style.out_path('cate_subgroups.pdf'), pad_inches=0.1)


if __name__ == '__main__':
    main()
