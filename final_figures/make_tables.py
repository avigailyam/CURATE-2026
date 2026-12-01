"""Print the tables of the paper (numbered as in its full version) from the result tables under RESULTS.

    python final_figures/make_tables.py [--table NAME]
"""
import argparse
import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from experiments import common  # noqa: E402
from experiments.common import CASE_STUDY, DATASETS, DISPLAY_NAME  # noqa: E402

RESULTS = os.path.join(REPO_ROOT, 'results')
CONTINUOUS = {'stackoverflow', 'acs'}
POOLS = [('ate_guided', 'CURATE'), ('vanilla', 'CURATE-Vanilla')]
DIRECTIONS = ['up', 'down']
DETECTORS = [('Rand.', 'flagged_pct_random'), ('IF', 'flagged_pct_if'), ('KNN', 'flagged_pct_knn'),
             ('LOF', 'flagged_pct_lof')]
CONFIGS = ['vanilla', 'curate_up', 'curate_down']
METHODS = [('curate', 'CURATE'), ('curate_vanilla', 'CURATE-Vanilla')]
BASELINES = [('scoded', 'CURATE-SCODED'), ('subcure', 'SubCure')]
BASELINE_CELLS = ['target_reached', 'final_ate', 'ci_half_width', 'n_changes', 'time_s']


def read(folder, name, **kwargs):
    return pd.read_csv(os.path.join(RESULTS, folder, name), float_precision='round_trip', **kwargs)


def n_tuples(dataset):
    return len(pd.read_csv(common.query(dataset)['ori_path'], usecols=[0]))


def show(title, header, rows):
    rows = [[str(c) for c in row] for row in [header] + rows]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    print('\n' + title)
    for row in rows:
        print('  '.join(c.ljust(w) for c, w in zip(row, widths)).rstrip())


def pm(values, decimals=1):
    return f'{values.mean():.{decimals}f}+-{values.std():.{decimals}f}'


def datasets():
    ate = read('RQ1_moving_ATE', 'original_ate.csv').set_index('dataset')
    rows = []
    for ds in DATASETS:
        q, a = common.query(ds), ate.loc[ds]
        d = 0 if ds in CONTINUOUS else 3
        rows.append([DISPLAY_NAME[ds], n_tuples(ds), q['treatment'], q['outcome'], len(q['confounders']),
                     f'{a.original_ate:.{d}f} [{a.ci_low:.{d}f}, {a.ci_high:.{d}f}]',
                     f'{common.TARGET[ds]:g} +- {common.EPSILON[ds]:g}'])
    show('Table 1: datasets', ['Dataset', 'n', 'Treatment', 'Outcome', 'Confounders', 'ATE [95% CI]',
                               'Target ATE (+-epsilon)'], rows)


def flagged():
    """Mean percentage of inserted tuples flagged, per (dataset, pool, direction)."""
    return read('RQ1_outlier', 'outlier_runs.csv').groupby(['dataset', 'pool', 'direction']).mean(numeric_only=True)


def outliers():
    m = flagged()
    rows = [[name] + [' / '.join(f'{m.loc[(ds, "ate_guided", d), col]:.1f}' for d in DIRECTIONS) for ds in DATASETS]
            for name, col in DETECTORS[1:]]
    show('Table 2: inserted tuples flagged as outliers (%), up / down',
         ['Detector'] + [DISPLAY_NAME[ds] for ds in DATASETS], rows)


def quality_tables():
    return [read('RQ2_all_datasets', name) for name in ('curate_runs.csv', 'baselines.csv', 'm_values.csv')]


def quality_rows(ds, runs, baselines, m_values, ci_decimals=3):
    """Rows of one dataset: CURATE and CURATE-Vanilla (means over their runs), the baselines and the M-value."""
    n = n_tuples(ds)
    d, cd = (0, 0) if ds in CONTINUOUS else (3, ci_decimals)
    runs, baselines = runs[runs.dataset == ds], baselines[baselines.dataset == ds].set_index('method')

    def row(name, reached, ate, half, changes, time):
        return [name, 'yes' if reached else 'no', f'{ate:.{d}f} +- {half:.{cd}f}',
                f'{changes:+.0f} ({100 * abs(changes) / n:.1f}%)', f'{time:.1f}']

    rows = []
    for method, name in METHODS:
        r = runs[runs.method == method]
        reached = ((r.final_ate - common.TARGET[ds]).abs() <= common.EPSILON[ds]).all()
        rows.append(row(name, reached, r.final_ate.mean(), (r.ci_high.mean() - r.ci_low.mean()) / 2,
                        r.n_inserted.mean(), r.selection_time_s.mean()))
    scoded, subcure = (row(name, *baselines.loc[method, BASELINE_CELLS]) for method, name in BASELINES)
    m_value = [[f'{dict(METHODS)[m.method]}-M-value', '', f'M-value = {m.m_value:.2f}', 'N/A', 'N/A']
               for m in m_values[m_values.dataset == ds].itertuples()]
    return rows + [scoded] + m_value + [subcure]


QUALITY_HEADER = ['Method', 'Target reached', 'Final ATE', '#Changes', 'Time (s)']


def quality():
    tables = quality_tables()
    rows = [[DISPLAY_NAME[ds]] + row for ds in DATASETS for row in quality_rows(ds, *tables)]
    show('Table 3: ATE steering effectiveness', ['Dataset'] + QUALITY_HEADER, rows)


def training_time():
    t = read('RQ3_training_time', 'training_runs.csv')
    rows, slowdown = [], []
    for ds in DATASETS:
        d = t[t.dataset == ds]
        vanilla, curate = d[d.config == 'vanilla'], d[d.config != 'vanilla']
        rows.append([DISPLAY_NAME[ds]] + [f'{pm(c.train_minutes)} / {pm(c.epochs, 0)}' for c in (vanilla, curate)])
        minutes = lambda runs: runs.groupby('latent_space').train_minutes.mean()
        slowdown.append(f'{DISPLAY_NAME[ds]} x{(minutes(curate) / minutes(vanilla)).mean():.2f}')
    show('Table 4: training time (min / #epochs)', ['Dataset', 'Vanilla TabSyn', 'CURATE'], rows)
    print('Slowdown (mean over the latent spaces): ' + ', '.join(slowdown))


def runtime_breakdown():
    stages = read('RQ3_runtime_breakdown', 'stage_times.csv')
    checks = read('RQ3_runtime_breakdown', 'feasibility_runs.csv')
    training = read('RQ3_training_time', 'training_runs.csv')
    rows = []
    for ds in DATASETS:
        stage = lambda name: stages[(stages.dataset == ds) & (stages.stage == name)].time_s
        check = checks[checks.dataset == ds]
        diffusion = training[(training.dataset == ds) & (training.config != 'vanilla')].train_minutes
        rows.append([DISPLAY_NAME[ds], pm(stage('vae') / 60), pm(stage('q_d'), 2), pm(diffusion), pm(stage('sampling')),
                     pm(check.time_s), 'n/a' if check.feasibility_pass.all() else 'needed'])
    show('Table 5: runtime breakdown of CURATE (mean+-std)',
         ['Dataset', 'VAE (min)', 'q_D (sec)', 'Diffusion (min)', 'Sampling (sec)', 'Feas. (sec)', 'Resamp.'], rows)


def likelihood_cells(table, column, ds, decimals):
    """Original, then (pool, direction) in the order CURATE up, down, CURATE-Vanilla up, down."""
    t = table[table.dataset == ds].set_index('pool')
    cells = [f'{t.loc["original", column]:.{decimals}f}']
    for pool, _ in POOLS:
        by_direction = t.loc[pool].set_index('direction')[column]
        cells += [f'{by_direction[d]:.{decimals}f}' for d in DIRECTIONS]
    return cells


def likelihood():
    means, above = read('RQ1_likelihood', 'likelihood_means.csv'), read('RQ1_likelihood', 'likelihood_above_p5.csv')
    header = ['Dataset', 'Original'] + [f'{name} {d}' for _, name in POOLS for d in DIRECTIONS]
    show('Table 6: likelihood of the inserted tuples, mean score', header,
         [[DISPLAY_NAME[ds]] + likelihood_cells(means, 'mean_likelihood', ds, 3) for ds in DATASETS])
    show('Table 6: tuples above the 5th percentile of the original scores (%)', header,
         [[DISPLAY_NAME[ds]] + likelihood_cells(above, 'pct_above_p5', ds, 1) for ds in DATASETS])


def outliers_all():
    m = flagged()
    header = ['Dataset'] + [f'{name} {d}' for d in DIRECTIONS for name, _ in DETECTORS]
    for pool, pool_name in POOLS:
        rows = [[DISPLAY_NAME[ds]] + [f'{m.loc[(ds, pool, d), col]:.1f}' for d in DIRECTIONS for _, col in DETECTORS]
                for ds in DATASETS]
        show(f'Table 7: inserted tuples flagged as outliers (%), {pool_name}', header, rows)


def subpopulations():
    t = read('RQ1_CATE', 'subpopulations.csv', dtype=str)
    for number, ds in ((8, 'compas'), (9, 'adult')):
        rows = [[r.subpopulation, f'{r.share_before_pct}% -> {r.share_after_pct}%', f'{r.share_of_inserted_pct}%']
                for r in t[t.dataset == ds].itertuples()]
        show(f'Table {number}: top-5 influential subpopulations, {DISPLAY_NAME[ds]}',
             ['Subpopulation', 'Representation', '% of inserted tuples'], rows)


def latent_space_rows(t, ds):
    rows = []
    d = t[t.dataset == ds]
    for k in sorted(d.latent_space.unique()):
        minutes = {c: d[(d.latent_space == k) & (d.config == c)].train_minutes for c in CONFIGS}
        rows.append([k + 1] + [pm(minutes[c]) for c in CONFIGS]
                    + [f'x{minutes[c].mean() / minutes["vanilla"].mean():.2f}' for c in CONFIGS[1:]])
    return rows


LATENT_SPACE_HEADER = ['VAE', 'Vanilla', 'Up', 'Down', 'x up', 'x down']


def training_time_per_latent_space():
    t = read('RQ3_training_time', 'training_runs.csv')
    rows = [[DISPLAY_NAME[ds]] + row for ds in DATASETS for row in latent_space_rows(t, ds)]
    show('Table 10: training time per latent space (min) and slowdown of CURATE', ['Dataset'] + LATENT_SPACE_HEADER,
         rows)


def optimal_solution():
    t = read('RQ2_optimal_solution', 'optimal_runs.csv')
    rows = []
    for (ds, size), g in t.groupby(['dataset', 'instance_size'], sort=False):
        g = g.sort_values('run')
        rows.append([DISPLAY_NAME[ds], size, f'{g.initial_ate.iloc[0]:.3f} -> {g.target_ate.iloc[0]:.3f}']
                    + [f'{c} / {o}' for c, o in zip(g.curate_size, g.optimal_size)])
    show('Table 11: CURATE / optimal insertion-set size, per pool draw',
         ['Dataset', 'n', 'ATE change'] + [f'Pool {i}' for i in range(1, 6)], rows)
    excess = t.curate_size / t.optimal_size - 1
    print(f'Largest excess over the optimum: {100 * excess.max():.0f}%, mean: {100 * excess.mean():.1f}%')


def case_study():
    ds = CASE_STUDY
    show(f'Table 12 (a): ATE steering effectiveness, {DISPLAY_NAME[ds]}', QUALITY_HEADER,
         quality_rows(ds, *quality_tables(), ci_decimals=2))
    m = flagged()
    rows = [[f'{name} (%)'] + [f'{m.loc[(ds, pool, d), col]:.1f}' for pool, _ in POOLS for d in DIRECTIONS]
            for name, col in DETECTORS]
    means, above = read('RQ1_likelihood', 'likelihood_means.csv'), read('RQ1_likelihood', 'likelihood_above_p5.csv')
    original, *inserted = likelihood_cells(means, 'mean_likelihood', ds, 3)
    rows.append(['Likelihood (mean)'] + inserted)
    rows.append(['Above 5th pct. (%)'] + likelihood_cells(above, 'pct_above_p5', ds, 1)[1:])
    show(f'Table 12 (b): inserted tuples flagged as outliers and their likelihood (original mean score {original})',
         [''] + [f'{name} {d}' for _, name in POOLS for d in DIRECTIONS], rows)
    show('Table 12 (c): training time per latent space (min)', LATENT_SPACE_HEADER,
         latent_space_rows(read('RQ3_training_time', 'training_runs.csv'), ds))


TABLES = {
    'datasets': datasets, 'outliers': outliers, 'quality': quality, 'training_time': training_time,
    'runtime_breakdown': runtime_breakdown, 'likelihood': likelihood, 'outliers_all': outliers_all,
    'subpopulations': subpopulations, 'training_time_per_latent_space': training_time_per_latent_space,
    'optimal_solution': optimal_solution, 'case_study': case_study,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', choices=sorted(TABLES))
    args = parser.parse_args()
    for name in ([args.table] if args.table else TABLES):
        TABLES[name]()


if __name__ == '__main__':
    main()
