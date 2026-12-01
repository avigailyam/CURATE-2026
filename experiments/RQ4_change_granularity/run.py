"""Granularity (Figure 14): selection time and ATE change after the first b% insertions (b = 1, 2, ... up to
the budget) of a run toward an unreachable target, for one value of the granularity parameter.

    python experiments/RQ4_change_granularity/run.py --dataset compas --granularity 5
"""
import argparse
import csv
import math
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig  # noqa: E402
from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
COLUMNS = ['dataset', 'granularity', 'run', 'budget_pct', 'selection_time_s', 'abs_ate_change']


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


def timed_run(engine):
    """Run the engine; also return the seconds from the start of the run to each insertion."""
    seconds = []
    start = time.time()
    apply = engine._model.apply

    def timed_apply(indices, mode, approx=False):
        ate = apply(indices, mode, approx)
        seconds.append(time.time() - start)
        return ate

    engine._model.apply = timed_apply
    return engine.run(), seconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--granularity', type=int, default=20)
    p.add_argument('--direction', default='up', choices=['up', 'down'])
    p.add_argument('--pool', nargs='+', help='candidate-pool CSV files, one run each')
    p.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    p.add_argument('--runs', type=int, default=100, help='number of pools of --pool_dir')
    p.add_argument('--first_run', type=int, default=0, help='index of the first pool')
    p.add_argument('--trained_target', type=float,
                   help='target of the model behind the ATE-guided pools (default: the default target of the '
                        'dataset; use --trained_target=inf or --trained_target=-inf for the model of one '
                        'steering direction)')
    p.add_argument('--budget', type=float, default=0.20, help='insertions as a share of the dataset')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    pools = pool_files(args, common.TARGET[args.dataset] if args.trained_target is None else args.trained_target)
    target = math.inf if args.direction == 'up' else -math.inf
    q = common.query(args.dataset)
    os.makedirs(args.out, exist_ok=True)
    table = os.path.join(args.out, 'granularity_curves.csv')

    for run, pool in enumerate(pools, args.first_run):
        result, seconds = timed_run(CURATE(CURATEConfig(
            **q, syn_path=pool, target_ate=target, max_change_pct=args.budget,
            default_granularity=args.granularity)))
        log = result.iteration_log
        n_data = len(result.dataset_after) - result.n_selected
        rows = []
        for pct in range(1, round(args.budget * 100) + 1):
            n = min(int(round(pct / 100 * n_data)), len(log))
            rows.append([args.dataset, args.granularity, run, pct, seconds[n - 1],
                         abs(float(log['ate_after'].iloc[n - 1]) - result.original_ate)])
        append(table, COLUMNS, rows)
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
