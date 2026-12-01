"""Likelihood of the inserted tuples and of the original tuples, per dataset (columns) and candidate pool (rows).
Reads results/RQ1_likelihood/likelihood_histograms.csv and likelihood_means.csv.

    python final_figures/likelihood.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

POOLS = [('ate_guided', 'CURATE'), ('vanilla', 'CURATE-Vanilla')]
SERIES = [('', style.C_ORI, 'Original'),
          ('up', style.C_POS, r'Target $+\infty$ ($\uparrow$)'),
          ('down', style.C_NEG, r'Target $-\infty$ ($\downarrow$)')]


def load_likelihood():
    read = lambda name: pd.read_csv(style.results_path('RQ1_likelihood', name),
                                    float_precision='round_trip', keep_default_na=False)
    return read('likelihood_histograms.csv'), read('likelihood_means.csv')


def histogram(hist, pool, direction):
    """Bin edges and counts of one series."""
    rows = hist[(hist.pool == pool) & (hist.direction == direction)].sort_values('bin')
    return np.append(rows.bin_low.to_numpy(), rows.bin_high.iloc[-1]), rows['count'].to_numpy()


def draw_dataset(axes_pair, hist, means, dataset):
    """One dataset on two Axes, one per pool: density histograms and dashed means of the three series."""
    hist, means = hist[hist.dataset == dataset], means[means.dataset == dataset]
    for ax, (pool, _) in zip(axes_pair, POOLS):
        mean_lines = []
        for direction, color, label in SERIES:
            p = pool if direction else 'original'
            edges, counts = histogram(hist, p, direction)
            ax.hist((edges[:-1] + edges[1:]) / 2, bins=edges, weights=counts, density=True,
                    color=color, alpha=0.45, label=label)
            mean_lines.append((means[(means.pool == p) & (means.direction == direction)].mean_likelihood.iloc[0], color))
        for x, color in mean_lines:
            ax.axvline(x, color=color, lw=2, ls='--')
        ax.grid(axis='y', alpha=0.3)
        ax.set_xlim(edges[0], edges[-1])
    top = max(ax.get_ylim()[1] for ax in axes_pair)
    for ax in axes_pair:
        ax.set_ylim(0, top)


def figure_likelihood():
    hist, means = load_likelihood()
    style.apply_style(36, 30, 36)
    datasets = style.DATASET_ORDER
    fig, axes = plt.subplots(2, len(datasets), figsize=(style.FIG_WIDTH_2COL, style.FIG_WIDTH_2COL * 0.36),
                             layout='constrained')
    for col, ds in enumerate(datasets):
        draw_dataset([axes[0, col], axes[1, col]], hist, means, ds)
        axes[0, col].set_title(style.DISPLAY_NAME[ds], fontsize=36)
        axes[1, col].set_xlabel('Tuple likelihood', fontsize=36, labelpad=2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for row, (_, name) in enumerate(POOLS):
        axes[row, 0].set_ylabel(f'{name}\nDensity', fontsize=36)
    fig.legend(handles, labels, loc='outside upper center', ncol=3, fontsize=36, frameon=False,
               columnspacing=1.0, handletextpad=0.5, handlelength=1.5)
    fig.get_layout_engine().set(h_pad=0.2, hspace=0.0, wspace=0.03)
    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[1, :])
    return fig


def main():
    style.save(figure_likelihood(), style.out_path('likelihood.pdf'), pad_inches=0.15)


if __name__ == '__main__':
    main()
