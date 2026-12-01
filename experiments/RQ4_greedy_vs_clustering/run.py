"""Greedy selection vs. clustering (Figures 6 and 15-18): tuples inserted and selection time of each
procedure run alone, by candidate pool size or, with --granularity, by granularity.

    python experiments/RQ4_greedy_vs_clustering/run.py --dataset compas --procedure greedy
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
CLUSTERING_THRESHOLD = {'greedy': None, 'clustering': 0}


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
    p.add_argument('--procedure', required=True, choices=list(CLUSTERING_THRESHOLD))
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=10, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--trained_target', type=float, help='target of the model behind the ATE-guided pools')
    p.add_argument('--pool_size_factor', type=int, default=1, help='size of the given pools / default size')
    p.add_argument('--granularity', type=int)
    p.add_argument('--target', type=float)
    p.add_argument('--epsilon', type=float)
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    target = common.TARGET[args.dataset] if args.target is None else args.target
    epsilon = common.EPSILON[args.dataset] if args.epsilon is None else args.epsilon
    pools = pool_files(args, target if args.trained_target is None else args.trained_target)
    q = common.query(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    if args.granularity is None:
        name, knob, value, options = 'pool_size_runs.csv', 'pool_size_factor', args.pool_size_factor, {}
    else:
        name, knob, value = 'granularity_runs.csv', 'granularity', args.granularity
        options = {'default_granularity': args.granularity}
    table = os.path.join(args.out, name)

    for run, pool in enumerate(pools, args.first_run):
        common.drop_page_cache([q['ori_path'], pool])
        start = time.time()
        result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=target, epsilon=epsilon,
                                     clustering_threshold=CLUSTERING_THRESHOLD[args.procedure], **options)).run()
        seconds = time.time() - start
        append(table, ['dataset', 'procedure', knob, 'run', 'n_inserted', 'selection_time_s'],
               [[args.dataset, args.procedure, value, run, result.n_selected, round(seconds, 3)]])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
