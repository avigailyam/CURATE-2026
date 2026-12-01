"""German Credit case study (appendix): its RQ1 panels, its selection panels and its budget, pool size, target and
tolerance panels, three figures drawn by the other scripts' panel functions from the German Credit rows of their tables.

    python final_figures/case_study_german_credit.py
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

import alt_estimators
import ate_histograms
import budget_curves
import downstream
import feasibility_tolerance
import feasibility_vs_target
import granularity
import greedy_vs_clustering
import insertion_budget
import likelihood
import pool_size
import style
import target_sweep
import training_time

DS = 'german_credit'
WIDTH = 30
SPINE_LW = 1.8

RQ1_HEIGHT, RQ1_LEGEND_BAND = 6.04, 1.22
RQ1_WIDTH_RATIOS = [1.28, 1.47, 1.0, 1.0, 1.05, 1.05]
RQ1_TITLE, RQ1_LABEL, RQ1_TICK, RQ1_LEGEND = 32, 27, 26, 28
MARK_SCALE, VALUE_LABEL_SIZE = 0.84, 21

PANEL_H, LEGEND_ROWS_H = 3.25, (1.42, 0.78)
LEGEND_LIFT = 0.5
SELECTION_TITLES = ['Selection strategies', 'Granularity: time', 'Granularity: ATE change', 'ATE estimators',
                    'Insertions vs. pool size', 'Time vs. pool size', 'Insertions vs. granularity',
                    'Time vs. granularity']

SWEEP_TITLE, SWEEP_LABEL, SWEEP_TICK, SWEEP_LEGEND = 30, 27, 26, 25
SWEEP_TITLES = {'a': 'Selection time (s)', 'b': '|ATE change|', 'c': '#Inserted tuples', 'd': 'Runtime (s)',
                'e': 'Total time (s)', 'f': 'Inserted (% of $|\\mathcal{D}|$)', 'g': 'Feasibility distance',
                'h': '#Inserted tuples', 'i': 'Runtime (s)', 'j': '#Inserted tuples'}
SWEEP_XLABELS = {'a': 'Budget spent (%)', 'b': 'Budget spent (%)', 'c': 'Pool size', 'd': 'Pool size',
                 'e': 'Feasibility tolerance $\\delta$', 'f': 'Target shift (% of range)',
                 'g': 'Target shift (% of range)', 'h': 'Upward target shift', 'i': 'Upward target shift',
                 'j': 'Feasibility tolerance $\\delta$'}


def set_spines(ax):
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)


def scale_marks(ax, k):
    """Points, error bars, mean marks and value labels of a training-time panel at this row's scale."""
    for coll in ax.collections:
        if hasattr(coll, 'get_segments'):
            coll.set_linewidth([lw * k for lw in coll.get_linewidth()])
        else:
            coll.set_sizes([s * k * k for s in coll.get_sizes()])
    for line in ax.lines:
        line.set_markersize(line.get_markersize() * k)
        line.set_markeredgewidth(line.get_markeredgewidth() * k)
    for text in ax.texts:
        text.set_fontsize(VALUE_LABEL_SIZE)


def group_legend(fig, axes, handles, labels, y, ncol, **kw):
    """Legend centred above adjacent panels, its bottom edge at figure height y."""
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    opts = dict(loc='lower center', bbox_to_anchor=((x0 + x1) / 2, y), ncol=ncol, fontsize=RQ1_LEGEND, frameon=False,
                columnspacing=1.0, handletextpad=0.5, handlelength=1.5, borderaxespad=0, borderpad=0, labelspacing=0.35)
    opts.update(kw)
    fig.legend(handles, labels, **opts)


def figure_rq1():
    runs, original = ate_histograms.load_tables()
    stats = downstream.load_stats()[DS]
    hist, means = likelihood.load_likelihood()
    training = training_time.load_training()
    offsets = training_time.jitter(training)

    style.apply_style(36, RQ1_TICK, RQ1_LEGEND)
    plt.rcParams.update({'axes.titlesize': RQ1_TITLE, 'axes.labelsize': RQ1_LABEL})
    fig, axes = plt.subplots(1, 6, figsize=(WIDTH, RQ1_HEIGHT), layout='constrained',
                             gridspec_kw={'width_ratios': RQ1_WIDTH_RATIOS})
    ax_hist, ax_down, ax_lik, ax_lik_vanilla, ax_time, ax_epochs = axes

    ate_histograms.draw_panel(ax_hist, runs, original, DS, title='ATE histograms')
    ax_hist.set_ylabel(ate_histograms.RUNS_LABEL, fontsize=RQ1_LABEL, labelpad=1)

    downstream.draw_panel(ax_down, stats, DS)
    ax_down.set_title('Downstream prediction', fontsize=RQ1_TITLE, pad=4)
    ax_down.set_ylabel(downstream.METRIC_LABEL['roc_auc'], fontsize=RQ1_LABEL, labelpad=1)
    ax_down.yaxis.set_major_locator(MultipleLocator(0.1))

    likelihood.draw_dataset([ax_lik, ax_lik_vanilla], hist, means, DS)
    for ax, (_, name) in zip((ax_lik, ax_lik_vanilla), likelihood.POOLS):
        ax.set_title(name, fontsize=RQ1_TITLE, pad=4)
        ax.set_xlabel('Tuple likelihood', fontsize=RQ1_LABEL, labelpad=2)
    ax_lik.set_ylabel('Density', fontsize=RQ1_LABEL, labelpad=1)
    ax_lik_vanilla.tick_params(labelleft=False)

    training_time.draw_dataset(ax_time, ax_epochs, training, offsets, DS)
    ax_time.set_title('Training time', fontsize=RQ1_TITLE, pad=4)
    ax_time.set_ylabel('Minutes', fontsize=RQ1_LABEL, labelpad=1)
    ax_epochs.set_title('Epochs executed', fontsize=RQ1_TITLE, pad=4)
    for ax in (ax_time, ax_epochs):
        scale_marks(ax, MARK_SCALE)
        ax.set_xlim(-0.55, 3.05)
    for ax in axes:
        set_spines(ax)

    # panels first, below a band kept free for the legends; then the layout is frozen and the legends placed
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - RQ1_LEGEND_BAND / RQ1_HEIGHT), h_pad=0.10, w_pad=0.03, wspace=0.03)
    fig.align_xlabels([ax_hist, ax_lik, ax_lik_vanilla])
    fig.canvas.draw()
    fig.set_layout_engine('none')
    renderer = fig.canvas.get_renderer()
    y = max(ax.title.get_window_extent(renderer).y1 for ax in axes) / fig.bbox.height + 0.02

    handles, labels = ate_histograms.legend_entries(ax_hist)
    bar_handles, bar_labels = ax_down.get_legend_handles_labels()
    order = (0, 2, 1, 3, 4)
    group_legend(fig, [ax_hist, ax_down], [handles[i] for i in order] + [bar_handles[bar_labels.index('Original')]],
                 [labels[i] for i in order] + ['Original'], y, ncol=3)
    handles, labels = ax_lik.get_legend_handles_labels()
    blank = Line2D([], [], linestyle='none')
    group_legend(fig, [ax_lik, ax_lik_vanilla], [handles[0], blank, handles[1], handles[2]],
                 [labels[0], ' ', labels[1], labels[2]], y, ncol=2)
    names = [name for _, name, _ in training_time.CONFIGS]
    dots = [Line2D([], [], marker='o', color=style.pastel(c), linestyle='none', markersize=22 * MARK_SCALE,
                   markeredgecolor='white', markeredgewidth=1.2) for _, _, c in training_time.CONFIGS]
    group_legend(fig, [ax_time, ax_epochs], [dots[0], blank, dots[1], dots[2]], [names[0], ' ', names[1], names[2]], y,
                 ncol=2, handlelength=1.0, handletextpad=0.3)
    style.save(fig, style.out_path('case_study_rq1.pdf'), pad_inches=0.15)
    plt.close(fig)


def figure_selection():
    curves = budget_curves.load_curves()[DS]
    gran_curves = granularity.load_curves()[DS]
    estimates = alt_estimators.load_estimates()[DS]
    pool_runs = greedy_vs_clustering.load_runs('pool_size_runs.csv')
    gran_runs = greedy_vs_clustering.load_runs('granularity_runs.csv')

    style.apply_style(27, 26, 26)
    plt.rcParams['axes.titlesize'] = 30
    leg1, leg2 = LEGEND_ROWS_H
    fig = plt.figure(figsize=(WIDTH, leg1 + leg2 + 2 * (PANEL_H + 1.4)), layout='constrained')
    gs = fig.add_gridspec(4, 4, height_ratios=[leg1, PANEL_H, leg2, PANEL_H])
    ax = [fig.add_subplot(gs[1, j]) for j in range(4)] + [fig.add_subplot(gs[3, j]) for j in range(4)]
    strips = {'a': fig.add_subplot(gs[0, 0]), 'bc': fig.add_subplot(gs[0, 1:3]), 'd': fig.add_subplot(gs[0, 3]),
              'row2': fig.add_subplot(gs[2, :])}
    for strip in strips.values():
        strip.axis('off')
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.03, wspace=0.02, hspace=0.0)
    lift = dict(loc='lower center', frameon=False, borderaxespad=LEGEND_LIFT, borderpad=0)

    budget_curves.draw_panel(ax[0], curves, '')
    ax[0].xaxis.set_major_locator(MultipleLocator(10))
    ax[0].set_ylabel('ATE')
    handles, labels = budget_curves.legend_entries()
    by_pool = (0, 2, 4, 1, 3, 5)
    legend = strips['a'].legend([handles[i] for i in by_pool], [labels[i] for i in by_pool], ncol=2,
                                columnspacing=0.8, handletextpad=0.4, handlelength=1.3, labelspacing=0.3, **lift)
    legend.set_in_layout(False)

    granularity.draw_panel(ax[1], gran_curves, 'time', style.TIME_LABEL, '')
    granularity.draw_panel(ax[2], gran_curves, 'change', '|ATE change|', '')
    for a in ax[1:3]:
        a.xaxis.labelpad = 2
        a.xaxis.set_major_locator(MultipleLocator(10))
    handles = [Line2D([0], [0], color=s['color'], marker=s['marker'], markersize=s['markersize'], linewidth=2.5,
                      markeredgecolor='white', markeredgewidth=0.5) for s in granularity.SERIES_STYLE.values()]
    strips['bc'].legend(handles, [f'granularity = {g}' for g in granularity.TAUS], ncol=3, columnspacing=1.0,
                        handletextpad=0.5, handlelength=1.5, labelspacing=0.3, **lift)

    alt_estimators.draw_panel(ax[3], estimates)
    ax[3].yaxis.set_major_locator(MultipleLocator(0.05))
    ax[3].set_ylabel('ATE')
    ax[3].set_xlabel('Estimator', labelpad=2)
    strips['d'].legend(*ax[3].get_legend_handles_labels(), ncol=1, labelspacing=0.3, handletextpad=0.5, **lift)

    greedy_vs_clustering.draw_pool_size(ax[4], pool_runs, DS, 'n_inserted')
    greedy_vs_clustering.draw_pool_size(ax[5], pool_runs, DS, 'selection_time_s')
    greedy_vs_clustering.draw_granularity(ax[6], gran_runs, DS, 'n_inserted')
    greedy_vs_clustering.draw_granularity(ax[7], gran_runs, DS, 'selection_time_s', log=True)
    for a, ylabel in zip(ax[4:], ['#Inserted tuples', style.TIME_LABEL] * 2):
        a.xaxis.labelpad = 2
        a.set_ylabel(ylabel)
    procedures = greedy_vs_clustering.PROCEDURES.values()
    handles = [Line2D([0], [0], color=style.pastel(c), marker=m, markersize=12, linewidth=3, markeredgecolor='white',
                      markeredgewidth=0.8) for _, c, m in procedures]
    strips['row2'].legend(handles, [label for label, _, _ in procedures], ncol=2, columnspacing=1.5,
                          handletextpad=0.5, **lift)

    for a, title in zip(ax, SELECTION_TITLES):
        a.set_title(title, fontsize=30, pad=7)
        a.yaxis.labelpad = 5
        set_spines(a)
    # constrained layout stretches the four rows over the canvas: fit the canvas height to them
    for _ in range(3):
        fig.canvas.draw()
        rows_h = sum(a.get_window_extent().height for a in (strips['a'], ax[0], strips['row2'], ax[4])) / fig.dpi
        fig.set_figheight(leg1 + leg2 + 2 * PANEL_H + fig.get_figheight() - rows_h)
    fig.canvas.draw()
    style.save(fig, style.out_path('case_study_selection.pdf'), pad_inches=0.15)
    plt.close(fig)


def figure_budget_pool_target():
    budget = insertion_budget.load_curves()
    pools = pool_size.load_runs()
    tolerance = feasibility_tolerance.load_runs()
    attempts = feasibility_vs_target.load_attempts()
    targets = target_sweep.load_runs()
    protocol = target_sweep.load_protocol_runs()

    style.apply_style(30, SWEEP_TICK, SWEEP_LEGEND)
    plt.rcParams['axes.labelsize'] = SWEEP_LABEL
    fig = plt.figure(figsize=(WIDTH, 9.9), layout='constrained')
    gs = fig.add_gridspec(4, 5, height_ratios=[0.155, 1, 0.155, 1])
    ax = {k: fig.add_subplot(gs[1 + 2 * (i // 5), i % 5]) for i, k in enumerate('abcdefghij')}

    for k, measure in (('a', 'time'), ('b', 'change')):
        insertion_budget.draw_panel(ax[k], budget, [DS], measure, '', mark_every=4)
        ax[k].yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        ax[k].set_xticks(range(0, 51, 10))

    pool_size.draw_panel(ax['c'], pools, DS, 'inserted')
    ax['c'].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    pool_size.draw_panel(ax['d'], pools, DS, 'time')

    for k, column, top in (('e', 'total_time_s', 15), ('j', 'n_inserted', 125)):
        feasibility_tolerance.draw_panel(ax[k], tolerance, column, datasets=[DS])
        ax[k].set_yscale('linear')
        ax[k].yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax[k].set_ylim(0, top)

    for k, column in (('f', 'n_inserted'), ('g', 'feasibility_distance')):
        feasibility_vs_target.draw_series(ax[k], attempts, DS, column)
        ax[k].set_xticks(range(-40, 41, 20))
        ax[k].grid(alpha=0.3)
        ax[k].yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax['g'].set_yticks([0, 0.1, 0.2])
    ax['g'].axhline(feasibility_vs_target.DELTA, color=feasibility_vs_target.GREY, ls='--', lw=1.8, alpha=0.55,
                    zorder=1)
    ax['g'].text(0, 0.153, '$\\delta = 0.15$', color=feasibility_vs_target.GREY, fontsize=SWEEP_TICK, ha='center',
                 va='bottom')

    target_sweep.draw_inserted_panel(ax['h'], targets, DS)
    target_sweep.draw_time_panel(ax['i'], protocol, DS)
    for k in 'hi':
        ax[k].yaxis.set_major_locator(MaxNLocator(nbins=4))

    for k, a in ax.items():
        a.set_title(SWEEP_TITLES[k], fontsize=SWEEP_TITLE, pad=6)
        a.set_xlabel(SWEEP_XLABELS[k], fontsize=SWEEP_LABEL, labelpad=3)
        a.tick_params(labelsize=SWEEP_TICK)
        set_spines(a)

    def strip_legend(row, cols, handles, labels, **kw):
        strip = fig.add_subplot(gs[row, cols])
        strip.axis('off')
        strip.legend(handles, labels, loc='center', frameon=False, fontsize=SWEEP_LEGEND, borderaxespad=0,
                     borderpad=0, columnspacing=1.2, handletextpad=0.5, **kw)

    color, marker = style.DATASET_STYLE[DS]['color'], style.DATASET_STYLE[DS]['marker']
    checks = [Line2D([0], [0], color=color, marker=marker, markersize=11, linewidth=3, markeredgecolor='white',
                     markeredgewidth=0.8),
              Line2D([0], [0], color=style.pastel(color, insertion_budget.FADE), marker='x', markersize=15,
                     markeredgecolor=color, markeredgewidth=3.0, linewidth=3)]
    strip_legend(0, slice(0, 2), checks, ['Feasibility check passed', 'Feasibility check failed'], ncol=2,
                 handlelength=2.2)
    strip_legend(0, slice(2, 4), *ax['d'].get_legend_handles_labels(), ncol=3)
    light = style.pastel(color)
    runs = [Line2D([], [], color=light, marker=marker, markersize=11, linewidth=3, markeredgecolor='white',
                   markeredgewidth=0.8),
            Line2D([], [], color=light, marker=marker, markersize=11, linewidth=3, markerfacecolor='white',
                   markeredgecolor=light, markeredgewidth=2.0)]
    strip_legend(0, slice(4, 5), runs, ['Accepted', 'Rejected'], ncol=2, handlelength=1.8)
    marks = target_sweep.legend_handles(**target_sweep.ROW)
    strip_legend(2, slice(2, 4), [marks[0], marks[2]], [target_sweep.MARK_LABELS[0], target_sweep.MARK_LABELS[2]],
                 ncol=2, handlelength=2.6)
    strip_legend(2, slice(4, 5), runs, ['Accepted', 'Rejected'], ncol=2, handlelength=1.8)

    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.04, wspace=0.03, hspace=0.02)
    style.save(fig, style.out_path('case_study_budget_pool_target.pdf'), pad_inches=0.15)
    plt.close(fig)


def main():
    figure_rq1()
    figure_selection()
    figure_budget_pool_target()


if __name__ == '__main__':
    main()
