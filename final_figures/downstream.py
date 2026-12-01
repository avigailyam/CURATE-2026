"""Downstream AUROC / RMSE on the original and the CURATE-augmented training data (both pools and directions):
two models (body) and all four (appendix), from results/RQ1_downstream/downstream_runs.csv.

    python final_figures/downstream.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

import style

EXPERIMENT = 'RQ1_downstream'
MODELS = ['AdaBoost', 'MLP', 'RandomForest', 'XGBoost']
BODY_MODELS = ['AdaBoost', 'MLP']
MODEL_LABEL = {'RandomForest': 'RF'}
METRIC_LABEL = {'roc_auc': 'AUROC', 'rmse': 'RMSE'}
# bars after Original: (pool, direction, label, colour)
CONDITIONS = [
    ('ate_guided', 'up', r'CURATE $\uparrow$', style.C_POS),
    ('vanilla', 'up', r'CURATE-Vanilla $\uparrow$', '#aed6f1'),
    ('ate_guided', 'down', r'CURATE $\downarrow$', style.C_NEG),
    ('vanilla', 'down', r'CURATE-Vanilla $\downarrow$', '#f9c2af'),
]
BAR_WIDTH = 0.17
AUROC_YLIM = (0.6, 1.0)
RMSE_PAD = 0.08
RMSE_FLOOR = {'stackoverflow': 100_000, 'acs': 40_000}
RMSE_TICK = {'stackoverflow': 100_000, 'acs': 10_000}
BODY_SIZE = (30, 5.09)
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 32, 27, 26, 31
SPINE_LW = 1.8
APPENDIX_HEIGHT = 13.12
APPENDIX_GRID = [['compas', 'twins', 'adult'], ['stackoverflow', 'acs']]


def load_stats():
    """Per dataset: its metric and, per condition, the mean and std of the metric over the runs, by model."""
    df = pd.read_csv(style.results_path(EXPERIMENT, 'downstream_runs.csv'), float_precision='round_trip')
    stats = {}
    for ds, d in df.groupby('dataset', sort=False):
        metric = 'roc_auc' if d['roc_auc'].notna().any() else 'rmse'
        groups = {'original': d[d['pool'] == 'original']}
        for pool, direction, *_ in CONDITIONS:
            groups[pool, direction] = d[(d['pool'] == pool) & (d['direction'] == direction)]
        stats[ds] = {'metric': metric}
        for key, g in groups.items():
            by_model = g.groupby('model')[metric]
            stats[ds][key] = pd.DataFrame({'mean': by_model.mean(), 'std': by_model.std()})
    return stats


def bar_series(s):
    """Original and the four conditions in bar order: (mean and std by model, label, colour)."""
    return [(s['original'], 'Original', style.C_ORI)] + [(s[p, d], label, c) for p, d, label, c in CONDITIONS]


def rmse_ylim(s, ds, models):
    """From the dataset's floor to the highest bar end (mean + std), plus RMSE_PAD of the span of all bar ends."""
    lo, hi = [], []
    for st, *_ in bar_series(s):
        st = st.reindex(models)
        lo.append((st['mean'] - st['std']).min())
        hi.append((st['mean'] + st['std']).max())
    lo, hi = min(lo), max(hi)
    return RMSE_FLOOR[ds], hi + RMSE_PAD * (hi - lo)


def draw_bars(ax, s, models):
    x = np.arange(len(models))
    offsets = (np.arange(5) - 2) * BAR_WIDTH
    for offset, (st, label, color) in zip(offsets, bar_series(s)):
        st = st.reindex(models)
        ax.bar(x + offset, st['mean'].values, BAR_WIDTH, color=color, alpha=style.PASTEL_ALPHA, edgecolor='white',
               label=label, yerr=st['std'].values, capsize=4, error_kw={'lw': 1.5, 'capthick': 1.5})
    ax.set_xticks(x)


def draw_panel(ax, s, ds, models=MODELS):
    """One dataset with all models, as in the appendix grid."""
    draw_bars(ax, s, models)
    ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in models], rotation=25, ha='right')
    ax.set_title(style.DISPLAY_NAME[ds], fontsize=36)
    ax.set_ylabel(METRIC_LABEL[s['metric']], fontsize=36)
    ax.grid(axis='y', alpha=0.3)
    if s['metric'] == 'roc_auc':
        ax.set_ylim(*AUROC_YLIM)
    else:
        ax.set_ylim(*rmse_ylim(s, ds, models))
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))


def draw_body_panel(ax, s, ds, ylabel=True, labelleft=True):
    """One dataset with the body models, as in the body row."""
    draw_bars(ax, s, BODY_MODELS)
    ax.set_xticklabels(BODY_MODELS)
    ax.set_xlim(-0.5, len(BODY_MODELS) - 0.5)
    ax.set_title(style.DISPLAY_NAME[ds], fontsize=TITLE_SIZE, pad=4)
    ax.grid(axis='y', alpha=0.3)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)
    if ylabel:
        ax.set_ylabel(METRIC_LABEL[s['metric']], fontsize=LABEL_SIZE, labelpad=1)
    if s['metric'] == 'roc_auc':
        ax.set_ylim(*AUROC_YLIM)
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        if not labelleft:
            ax.tick_params(labelleft=False)
    else:
        ax.set_ylim(*rmse_ylim(s, ds, BODY_MODELS))
        ax.yaxis.set_major_locator(MultipleLocator(RMSE_TICK[ds]))
        ax.yaxis.set_major_formatter(FuncFormatter(style.k_formatter))


def figure_body(stats):
    style.apply_style(font=36, ticks=TICK_SIZE, legend=LEGEND_SIZE)
    plt.rcParams.update({'axes.titlesize': TITLE_SIZE, 'axes.labelsize': LABEL_SIZE})
    fig, axes = plt.subplots(1, len(style.DATASET_ORDER), figsize=BODY_SIZE, layout='constrained')
    last_metric = None
    for ax, ds in zip(axes, style.DATASET_ORDER):
        metric = stats[ds]['metric']
        # one AUROC scale, labelled on the first panel; each RMSE panel keeps its own
        draw_body_panel(ax, stats[ds], ds, ylabel=metric != last_metric,
                        labelleft=metric == 'rmse' or ds == style.DATASET_ORDER[0])
        last_metric = metric
    style.fig_legend(fig, *axes[0].get_legend_handles_labels(), ncol=5, handlelength=1.5)
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.03, wspace=0.02)
    style.compact(fig)
    style.save(fig, style.out_path('downstream.pdf'), pad_inches=0.15)
    plt.close(fig)


def figure_appendix(stats):
    style.apply_style(font=36, ticks=30, legend=36)
    fig, axes = plt.subplots(2, 3, figsize=(style.FIG_WIDTH_2COL, APPENDIX_HEIGHT), layout='constrained')
    for row, names in zip(axes, APPENDIX_GRID):
        for ax, ds in zip(row, names):
            draw_panel(ax, stats[ds], ds)
    legend_cell = axes[1, 2]
    legend_cell.axis('off')
    legend_cell.legend(*axes[0, 0].get_legend_handles_labels(), loc='center', ncol=1, frameon=False,
                       handletextpad=0.5, handlelength=1.5, labelspacing=0.55, borderaxespad=0)
    fig.get_layout_engine().set(h_pad=0.2, hspace=0.0, wspace=0.03)
    fig.align_ylabels(axes[:, 0])
    style.save(fig, style.out_path('downstream_all_models.pdf'), pad_inches=0.15)
    plt.close(fig)


def main():
    stats = load_stats()
    figure_body(stats)
    figure_appendix(stats)


if __name__ == '__main__':
    main()
