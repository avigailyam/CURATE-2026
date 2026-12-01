"""Steering quality (Table 3): tuples CURATE inserts to bring the ATE into the target range, the final ATE
with its 95% confidence interval and the selection time, on ATE-guided or vanilla candidate pools.

    python experiments/RQ2_all_datasets/run.py --dataset compas
"""
import argparse
import csv
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig  # noqa: E402
from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
COLUMNS = ['dataset', 'method', 'run', 'n_inserted', 'final_ate', 'ci_low', 'ci_high', 'selection_time_s']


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--method', default='curate', choices=['curate', 'curate_vanilla'])
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=100, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--trained_target', type=float, help='target of the model behind the ATE-guided pools')
    p.add_argument('--target', type=float)
    p.add_argument('--epsilon', type=float)
    p.add_argument('--budget', type=float, help='insertions as a share of the dataset')
    p.add_argument('--save_augmented', action='store_true', help='also save the augmented dataset of every run')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    target = common.TARGET[args.dataset] if args.target is None else args.target
    epsilon = common.EPSILON[args.dataset] if args.epsilon is None else args.epsilon
    trained_target = target if args.trained_target is None else args.trained_target
    pools = pool_files(args, None if args.method == 'curate_vanilla' else trained_target)
    q = common.query(args.dataset)
    os.makedirs(os.path.join(args.out, 'augmented') if args.save_augmented else args.out, exist_ok=True)
    table = os.path.join(args.out, 'curate_runs.csv')

    for run, pool in enumerate(pools, args.first_run):
        common.drop_page_cache([q['ori_path'], pool])
        start = time.time()
        result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=target, epsilon=epsilon,
                                     max_change_pct=args.budget)).run()
        seconds = time.time() - start
        _, ci_low, ci_high = common.ate_ci(result.dataset_after, q)
        append(table, COLUMNS, [[args.dataset, args.method, run, result.n_selected, result.final_ate,
                                 ci_low, ci_high, round(seconds, 2)]])
        if args.save_augmented:
            result.dataset_after.to_csv(os.path.join(
                args.out, 'augmented', f'{args.dataset}_{args.method}_run_{run:03d}.csv'), index=False)
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
