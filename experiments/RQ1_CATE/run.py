"""Subgroup ATE consistency (Figure 3): CURATE inserts tuples until two subgroups have the same ATE. Records
the ATE of each subgroup before and after, with its 95% confidence interval, and the tuples inserted.

    python experiments/RQ1_CATE/run.py --dataset compas
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig  # noqa: E402
from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def split(df, subgroups):
    """The rows of df in each of the two subgroups, by subgroup name."""
    mapping = subgroups['condition_mapping']
    group = df[subgroups['condition_col']].astype(str).str.strip().map(
        lambda v: mapping.get(v, mapping.get('else', 0)))
    return {name: df[group == g] for g, name in enumerate(subgroups['groups'])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(common.SUBGROUP_QUERY))
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=100, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--epsilon', type=float, default=0.0005)
    p.add_argument('--budget', type=float, default=0.20, help='insertions as a share of the dataset')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    pools = args.pool or [
        os.path.join(args.pool_dir, os.path.basename(common.cate_pool_path(args.dataset, i)))
        for i in range(args.first_run, args.first_run + args.runs)]
    subgroups = common.SUBGROUP_QUERY[args.dataset]
    q = common.query(args.dataset)
    q.update({k: subgroups[k] for k in ('confounders', 'categorical_cols') if k in subgroups})
    os.makedirs(args.out, exist_ok=True)
    data = pd.read_csv(q['ori_path'])
    if subgroups.get('complete_rows'):
        data = data.replace(' ?', np.nan).dropna()
        q['ori_path'] = os.path.join(args.out, f'{args.dataset}_complete_rows.csv')
        data.to_csv(q['ori_path'], index=False)

    before = os.path.join(args.out, 'cate_before.csv')
    if not (os.path.exists(before) and args.dataset in set(pd.read_csv(before)['dataset'])):
        append(before, ['dataset', 'group', 'ate', 'ci_low', 'ci_high'],
               [[args.dataset, name, *common.ate_ci(part, q)] for name, part in split(data, subgroups).items()])

    table = os.path.join(args.out, 'cate_runs.csv')
    for run, pool in enumerate(pools, args.first_run):
        result = CURATE(CURATEConfig(
            **q, syn_path=pool, cate=True, condition_col=subgroups['condition_col'],
            condition_mapping=subgroups['condition_mapping'], epsilon=args.epsilon,
            max_change_pct=args.budget)).run()
        inserted = split(result.changed_records, subgroups)
        append(table, ['dataset', 'run', 'group', 'ate', 'ci_low', 'ci_high', 'n_inserted'],
               [[args.dataset, run, name, *common.ate_ci(part, q), len(inserted[name])]
                for name, part in split(result.dataset_after, subgroups).items()])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
