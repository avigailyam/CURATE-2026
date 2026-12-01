"""Diffusion training time and epochs executed, one point per training run: vanilla TabSyn vs CURATE (up, down).
Reads results/RQ3_training_time/training_runs.csv.

    python final_figures/training_time.py
"""
import statistics as st

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

import style

CONFIGS = [('vanilla', 'Vanilla TabSyn', style.C_ORI),
           ('curate_up', 'CURATE (up)', style.C_POS),
           ('curate_down', 'CURATE (down)', style.C_NEG)]
METRICS = ['train_minutes', 'epochs']
JITTER_ORDER = ['german_credit'] + style.DATASET_ORDER


def load_training():
    return pd.read_csv(style.results_path('RQ3_training_time', 'training_runs.csv'), float_precision='round_trip')


def values(runs, dataset, config, metric):
    r = runs[(runs.dataset == dataset) & (runs.config == config)].sort_values(['latent_space', 'run'], kind='stable')
    return r[metric].tolist()


def jitter(runs, seed=0):
    """Horizontal offsets of all points, drawn from one generator: datasets by size, then metric, then configuration."""
    rng = np.random.default_rng(seed)
    offsets = {}
    for ds in JITTER_ORDER:
        for metric in METRICS:
            for config, _, _ in CONFIGS:
                n = len(values(runs, ds, config, metric))
                if n:
                    offsets[ds, metric, config] = rng.uniform(-0.2, 0.2, n)
    return offsets


def k_label(v, _pos=None):
    if abs(v) >= 1000:
        s = f'{v / 1000:.1f}'.rstrip('0').rstrip('.')
        return f'{s}k'
    return f'{v:g}'


def mean_label(mu):
    if mu >= 1000:
        return f'{mu / 1000:.1f}k'
    return f'{mu:.0f}' if mu >= 20 else f'{mu:.1f}'


def draw_panel(ax, runs, offsets, dataset, metric):
    for x, (config, _, color) in enumerate(CONFIGS):
        vals = values(runs, dataset, config, metric)
        if not vals:
            continue
        ax.scatter(x + offsets[dataset, metric, config], vals, s=260, color=style.pastel(color), zorder=3,
                   edgecolors='white', linewidths=1.2)
        mu = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0
        ax.errorbar(x, mu, yerr=sd, fmt='_', color='black', ms=46,
                    elinewidth=3, capsize=12, capthick=3, zorder=4, alpha=0.85)
        ax.annotate(mean_label(mu), (x + 0.3, mu), fontsize=24, zorder=5, ha='left', va='center', color='black',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.75))
    ax.set_xticks([])
    ax.set_xlim(-0.55, len(CONFIGS) - 0.15)
    ax.margins(y=0.04)
    ax.yaxis.set_major_formatter(FuncFormatter(k_label))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis='y', alpha=0.3)


def draw_dataset(ax_time, ax_epochs, runs, offsets, dataset):
    """One dataset's two panels: training minutes and epochs executed."""
    draw_panel(ax_time, runs, offsets, dataset, 'train_minutes')
    draw_panel(ax_epochs, runs, offsets, dataset, 'epochs')


def figure_training_time():
    runs = load_training()
    offsets = jitter(runs)
    style.apply_style(36, 28, 36)
    datasets = style.DATASET_ORDER
    fig, axes = plt.subplots(2, len(datasets), figsize=(style.FIG_WIDTH_2COL, 11.5))
    for col, ds in enumerate(datasets):
        draw_dataset(axes[0][col], axes[1][col], runs, offsets, ds)
        axes[0][col].set_title(style.DISPLAY_NAME[ds])
    axes[0][0].set_ylabel('Training time (min)')
    axes[1][0].set_ylabel('Epochs executed')
    handles = [Line2D([], [], marker='o', color=style.pastel(c), linestyle='none', markersize=22,
                      markeredgecolor='white', markeredgewidth=1.2, label=label) for _, label, c in CONFIGS]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.045),
               columnspacing=1.2, handletextpad=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.995), w_pad=0.5, h_pad=0.8)
    return fig


def main():
    style.save(figure_training_time(), style.out_path('training_time.pdf'))


if __name__ == '__main__':
    main()
