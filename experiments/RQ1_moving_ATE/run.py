"""Sensitivity analysis (Figure 1): the ATE, with its 95% confidence interval, after inserting a budget of
tuples toward an unreachable target, up or down. The inserted tuples of every run are saved too.

    python experiments/RQ1_moving_ATE/run.py --dataset compas --direction up
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig  # noqa: E402
from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')


def pool_files(args, trained_target):
    if args.pool:
        return args.pool
    return [os.path.join(args.pool_dir, os.path.basename(common.pool_path(args.dataset, i, trained_target)))
            for i in range(args.first_run, args.first_run + args.runs)]


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def ols_ci(df, q, alpha=0.05):
    """OLS estimate of the ATE of a dataset and its (1 - alpha) confidence interval."""
    X, T, Y = common.encode(df, q)
    design = np.column_stack([np.ones(len(T)), T, X])
    y = Y.to_numpy(float)
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    dof = len(y) - rank
    residual = y - design @ beta
    se = math.sqrt(residual @ residual / dof * np.linalg.pinv(design.T @ design)[1, 1])
    half = t_dist.ppf(1 - alpha / 2, dof) * se
    return float(beta[1]), float(beta[1] - half), float(beta[1] + half)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--direction', required=True, choices=['up', 'down'])
    p.add_argument('--vanilla', action='store_true', help='candidate pools of vanilla TabSyn')
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=100, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--trained_target', type=float,
                   help='target of the model behind the ATE-guided pools (default: the default target of the '
                        'dataset; use --trained_target=inf or --trained_target=-inf for the model of one '
                        'steering direction)')
    p.add_argument('--budget', type=float, default=0.05, help='insertions as a share of the dataset')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    trained_target = common.TARGET[args.dataset] if args.trained_target is None else args.trained_target
    pools = pool_files(args, None if args.vanilla else trained_target)
    pool_kind = 'vanilla' if args.vanilla else 'ate_guided'
    target = math.inf if args.direction == 'up' else -math.inf
    q = common.query(args.dataset)
    os.makedirs(os.path.join(args.out, 'inserted'), exist_ok=True)

    original = os.path.join(args.out, 'original_ate.csv')
    if not (os.path.exists(original) and args.dataset in set(pd.read_csv(original)['dataset'])):
        append(original, ['dataset', 'original_ate', 'ci_low', 'ci_high'],
               [[args.dataset, *ols_ci(pd.read_csv(q['ori_path']), q)]])

    table = os.path.join(args.out, 'ate_runs.csv')
    for run, pool in enumerate(pools, args.first_run):
        result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=target, max_change_pct=args.budget)).run()
        _, ci_low, ci_high = ols_ci(result.dataset_after, q)
        inserted = result.changed_records[pd.read_csv(pool, nrows=0).columns]
        inserted.to_csv(os.path.join(args.out, 'inserted',
                                     f'{args.dataset}_{pool_kind}_{args.direction}_run_{run:03d}.csv'), index=False)
        append(table, ['dataset', 'pool', 'direction', 'run', 'final_ate', 'ci_low', 'ci_high'],
               [[args.dataset, pool_kind, args.direction, run, result.final_ate, ci_low, ci_high]])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
