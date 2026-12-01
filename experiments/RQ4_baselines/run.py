"""Candidate pools and selection strategies (Figures 5 and 13): the ATE after the first b% insertions toward
an unreachable target, for CURATE, a one-shot influence ranking and random selection.

    python experiments/RQ4_baselines/run.py --dataset compas --method curate
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig, LinearATEModel  # noqa: E402
from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
COLUMNS = ['dataset', 'method', 'pool', 'direction', 'run', 'budget_pct', 'ate_after']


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


def curate(q, pool, sign, budget):
    """CURATE; returns the original ATE, the ATE after each insertion and the number of data rows."""
    result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=sign * math.inf, max_change_pct=budget)).run()
    n_data = len(result.dataset_after) - result.n_selected
    return result.original_ate, list(result.changed_records['ate_after']), n_data


def single_ranking(q, pool, sign, budget, seed=None):
    """As curate(), inserting in one order set at the start: by influence, or shuffled when seed is given."""
    X, T, Y = common.encode(pd.read_csv(q['ori_path']), q)
    candidates = pd.read_csv(pool).replace(' ?', np.nan).dropna()
    model = LinearATEModel(X, T, Y, *common.encode(candidates, q, reference_columns=list(X.columns)))
    original = model.ate
    index = np.arange(len(candidates), dtype=np.intp)
    if seed is None:
        order = index[np.argsort(-(model.influence_vec(index, 'add') * sign))]
    else:
        order = np.random.RandomState(seed).permutation(len(candidates))
    cap = max(1, int(len(X) * budget))
    return original, [model.apply([int(i)], 'add') for i in order[:cap]], len(X)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--method', required=True, choices=['curate', 'one_shot', 'random'])
    p.add_argument('--direction', default='up', choices=['up', 'down'])
    p.add_argument('--vanilla', action='store_true', help='candidate pools of vanilla TabSyn')
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=100, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--trained_target', type=float,
                   help='target of the model behind the ATE-guided pools (default: the default target of the '
                        'dataset; use --trained_target=inf or --trained_target=-inf for the model of one '
                        'steering direction)')
    p.add_argument('--budget', type=float, default=0.20, help='insertions as a share of the dataset')
    p.add_argument('--seed', type=int, default=42, help='seed of the random selection')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    trained_target = common.TARGET[args.dataset] if args.trained_target is None else args.trained_target
    pools = pool_files(args, None if args.vanilla else trained_target)
    pool_kind = 'vanilla' if args.vanilla else 'ate_guided'
    sign = 1 if args.direction == 'up' else -1
    q = common.query(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    table = os.path.join(args.out, 'budget_curves.csv')

    for run, pool in enumerate(pools, args.first_run):
        if args.method == 'curate':
            original, ate_after, n_data = curate(q, pool, sign, args.budget)
        else:
            seed = args.seed if args.method == 'random' else None
            original, ate_after, n_data = single_ranking(q, pool, sign, args.budget, seed)
        rows = []
        for pct in range(1, round(args.budget * 100) + 1):
            n = min(int(round(pct / 100 * n_data)), len(ate_after))
            rows.append([args.dataset, args.method, pool_kind, args.direction, run, pct,
                         ate_after[n - 1] if n > 0 else original])
        append(table, COLUMNS, rows)
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
