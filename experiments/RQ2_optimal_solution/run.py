"""Comparison with the optimal solution (Table 11): on a random subset of a dataset and pools of as many
candidates, the size of CURATE's insertion set and the smallest one, found by exhaustive search.

    python experiments/RQ2_optimal_solution/run.py --dataset compas --size 150 --max_size 4
"""
import argparse
import csv
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from numba import njit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig  # noqa: E402
from experiments import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, 'runs')
COLUMNS = ['dataset', 'instance_size', 'run', 'initial_ate', 'target_ate', 'curate_size', 'optimal_size']
RIDGE = 1e-8
SHIFT = {'adult': -0.1}
SEEDS = {('compas', 100): (1, [0, 5, 2, 6, 4]), ('compas', 200): (2, [0, 1, 2, 3, 4]),
         ('compas', 250): (4, [0, 1, 2, 3, 4])}


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


@njit
def closest_subset(Ainv0, b0, X, Y, k, target):
    """The k rows of X whose insertion brings the treatment coefficient closest to target (depth-first search)."""
    m, d = X.shape
    Ainv = np.empty((k + 1, d, d))
    b = np.empty((k + 1, d))
    Ainv[0] = Ainv0
    b[0] = b0
    cur = np.empty(k, np.int64)
    w = np.empty(d)
    best = 1.0e300
    best_rows = np.full(k, -1, np.int64)

    t = 0
    cur[0] = -1
    while t >= 0:
        nxt = cur[t] + 1
        if nxt > m - (k - t):
            t -= 1
            continue
        cur[t] = nxt
        for i in range(d):
            s = 0.0
            for j in range(d):
                s += Ainv[t, i, j] * X[nxt, j]
            w[i] = s
        den = 1.0
        for i in range(d):
            den += X[nxt, i] * w[i]
        for i in range(d):
            wi = w[i] / den
            for j in range(d):
                Ainv[t + 1, i, j] = Ainv[t, i, j] - wi * w[j]
        for i in range(d):
            b[t + 1, i] = b[t, i] + Y[nxt] * X[nxt, i]
        if t == k - 1:
            ate = 0.0
            for j in range(d):
                ate += Ainv[t + 1, 1, j] * b[t + 1, j]
            dist = ate - target
            if dist < 0.0:
                dist = -dist
            if dist < best:
                best = dist
                for i in range(k):
                    best_rows[i] = cur[i]
        else:
            t += 1
            cur[t] = cur[t - 1]
    return best_rows


def smallest_subset(base, pool, q, target, epsilon, sizes):
    """Smallest k in sizes for which some k tuples of the pool bring the ATE within epsilon of target."""
    X, T, Y = common.encode(pd.concat([base, pool], ignore_index=True), q)
    D, Y = np.column_stack([np.ones(len(T)), T.values.astype(float), X.values]), Y.values.astype(float)
    Db, Yb, Dp, Yp = D[:len(base)], Y[:len(base)], np.ascontiguousarray(D[len(base):]), Y[len(base):]
    A0, b0 = Db.T @ Db, Db.T @ Yb
    Ainv0 = np.linalg.inv(A0 + RIDGE * np.eye(len(A0)))
    for k in sizes:
        A, b = A0.copy(), b0.copy()
        for i in closest_subset(Ainv0, b0, Dp, Yp, k, target):
            A += np.outer(Dp[i], Dp[i])
            b += Yp[i] * Dp[i]
        if abs(float((np.linalg.pinv(A) @ b)[1]) - target) <= epsilon:
            return k
    return None


def draw(df, q, size, seed, path):
    """Write a uniform random subset of the rows that are complete in the query columns; return it as read back."""
    columns = q['confounders'] + [q['treatment'], q['outcome']]
    df = df[df[columns].replace(' ?', np.nan).notna().all(axis=1)]
    df.iloc[np.random.default_rng(seed).choice(len(df), size=size, replace=False)].to_csv(path, index=False)
    return pd.read_csv(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--pool', help='candidate-pool CSV the pools are drawn from (default: pools/<dataset>.csv)')
    p.add_argument('--size', type=int, default=100, help='tuples in the instance and in each of its pools')
    p.add_argument('--shift', type=float, help='target ATE minus the ATE of the instance')
    p.add_argument('--epsilon', type=float, default=0.01)
    p.add_argument('--instance_seed', type=int)
    p.add_argument('--pool_seeds', type=int, nargs='+', help='one pool (run) per seed')
    p.add_argument('--max_size', type=int,
                   help="largest set size the exhaustive search tries (default: all sizes below CURATE's)")
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    instance_seed, pool_seeds = SEEDS.get((args.dataset, args.size), (0, [0, 1, 2, 3, 4]))
    instance_seed = instance_seed if args.instance_seed is None else args.instance_seed
    pool_seeds = args.pool_seeds or pool_seeds
    shift = SHIFT.get(args.dataset, 0.1) if args.shift is None else args.shift
    q = common.query(args.dataset)
    data = pd.read_csv(q['ori_path'])
    candidates = pd.read_csv(args.pool or os.path.join(HERE, 'pools', f'{args.dataset}.csv'))
    os.makedirs(args.out, exist_ok=True)
    table = os.path.join(args.out, 'optimal_runs.csv')
    with tempfile.TemporaryDirectory() as tmp:
        base_path, pool_path = os.path.join(tmp, 'instance.csv'), os.path.join(tmp, 'pool.csv')
        base = draw(data, q, args.size, instance_seed, base_path)
        initial = round(common.ate_ci(base, q)[0], 6)
        target = round(initial + shift, 6)
        for run, seed in enumerate(pool_seeds):
            pool = draw(candidates, q, args.size, seed, pool_path)
            result = CURATE(CURATEConfig(**dict(q, ori_path=base_path), syn_path=pool_path, target_ate=target,
                                         epsilon=args.epsilon)).run()
            curate_size = result.n_selected if abs(result.final_ate - target) <= args.epsilon else None
            bound = args.size if curate_size is None else curate_size - 1
            limit = bound if args.max_size is None else min(bound, args.max_size)
            optimal = smallest_subset(base, pool, q, target, args.epsilon, range(1, limit + 1))
            if optimal is None and curate_size is not None and limit == bound:
                optimal = curate_size
            append(table, COLUMNS, [[args.dataset, args.size, run, initial, target,
                                     '' if curate_size is None else curate_size,
                                     '' if optimal is None else optimal]])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
