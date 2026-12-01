# sample_pool is adapted from TabSyn's tabsyn/sample.py (https://github.com/amazon-science/tabsyn).
# TabSyn's license: Apache-2.0.
"""Candidate pool size, target ATE and feasibility tolerance (Figures 7-9 and 20-25): runs of the full protocol,
which samples a candidate pool, selects tuples with CURATE, checks feasibility and resamples when the check fails.

    python experiments/RQ4_pool_target_tolerance/run.py --dataset compas --sweep tolerance
"""
import argparse
import concurrent.futures
import csv
import multiprocessing
import os
import random
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
STAGE1 = os.path.join(REPO_ROOT, 'ATE-Guided-Tabsyn')
sys.path[:0] = [REPO_ROOT, STAGE1]

from curate import CURATE, CURATEConfig  # noqa: E402
from curate.ate import LinearATEModel  # noqa: E402
from curate.feasibility import FeasibilityCheck  # noqa: E402
from experiments import common  # noqa: E402

GRID = {'pool_size': list(range(1, 11)), 'target': list(range(1, 9)),
        'tolerance': [0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2]}
# The seed of a pool depends only on the run and on the resampling attempt (SEED + 1000 * run + attempt),
# so in the target sweep run r uses the same pool for every target.
SEED = {'pool_size': 10_000, 'target': 20_000, 'tolerance': 10_000}
STEP = 0.05


def sample_pool(args, factor, seed, path):
    """Sample factor times the default number of tuples from the trained model into path; returns the seconds."""
    import torch
    from tabsyn.diffusion_utils import sample
    from tabsyn.latent_utils import get_input_generate, recover_data, split_num_cat_target
    from tabsyn.model import MLPDiffusion, Model
    from tabsyn.sample import checkpoint_subdir

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    trained = argparse.Namespace(dataname=args.dataset, mode='curate', target_ate=args.trained_target)
    train_z, _, _, ckpt_dir, info, num_inverse, cat_inverse = get_input_generate(trained)
    in_dim = train_z.shape[1]
    mean = train_z.mean(0)
    denoise_fn = MLPDiffusion(in_dim, 1024).to(args.device)
    model = Model(denoise_fn=denoise_fn, hid_dim=in_dim).to(args.device)
    checkpoint = os.path.join(ckpt_dir, checkpoint_subdir(trained), 'model.pt')
    model.load_state_dict(torch.load(checkpoint, map_location=args.device))

    names = {int(k): v for k, v in info['idx_name_mapping'].items()}
    frames, remaining = [], factor * train_z.shape[0]
    while remaining > 0:
        n = min(remaining, args.chunk)
        x = sample(model.denoise_fn_D, n, in_dim, num_steps=args.steps, device=args.device)
        x = x * 2 + mean.to(args.device)
        syn = split_num_cat_target(x.float().cpu().numpy(), info, num_inverse, cat_inverse, args.device)
        frames.append(recover_data(*syn, info).rename(columns=names))
        remaining -= n
    pool = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    pool.to_csv(path, index=False)
    return time.time() - t0


def append(out, name, row):
    path = os.path.join(out, name)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
        if new:
            writer.writeheader()
        writer.writerow(row)


def setting(args, value):
    """Target, tolerance, pool-size factor and key columns of one point of the sweep."""
    target, delta, factor = args.target, args.delta, 1
    if args.sweep == 'pool_size':
        factor = int(value)
        key = dict(pool_size_factor=factor)
    elif args.sweep == 'tolerance':
        delta = value
        key = dict(delta=delta)
    else:
        q = common.query(args.dataset)
        X, T, Y = common.encode(pd.read_csv(q['ori_path']), q)
        shift = (1 if args.direction == 'up' else -1) * int(value) * (STEP * float(Y.max() - Y.min()))
        target = round(LinearATEModel(X, T, Y).ate + shift, 6)
        key = dict(direction=args.direction, target_index=int(value) - 1, target_shift=round(shift, 10),
                   target_ate=target)
    return target, delta, factor, key


def protocol(args, value, run):
    """One run: up to args.attempts pools, each sampled (or read), selected from and checked."""
    q = common.query(args.dataset)
    target, delta, factor, key = setting(args, value)
    if not args.pool_dir:
        import torch
        import tabsyn.sample  # noqa: F401  (stage 1 is loaded before the timed part)
        args.device = f'cuda:{args.gpu}' if args.gpu != -1 and torch.cuda.is_available() else 'cpu'
        os.chdir(STAGE1)

    t_start = time.time()
    check = FeasibilityCheck(q['ori_path'], os.path.join(common.dataset_dir(args.dataset), 'info.json'),
                             common.FEASIBILITY_COLUMNS.get(args.dataset))
    attempts = []
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        for attempt in range(args.attempts):
            if args.pool_dir:
                name = common.pool_path(args.dataset, args.attempts * run + attempt, args.trained_target)
                pool, t_sample = os.path.join(args.pool_dir, os.path.basename(name)), 0.0
            else:
                pool = os.path.join(tmp, f'pool_{attempt}.csv')
                t_sample = sample_pool(args, factor, SEED[args.sweep] + 1000 * run + attempt, pool)
            common.drop_page_cache([q['ori_path'], pool])
            t0 = time.time()
            result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=target, epsilon=args.epsilon)).run()
            t_select = time.time() - t0
            t0 = time.time()
            passed, distance = check(result.dataset_after, delta)
            t_check = time.time() - t0
            attempts.append(dict(attempt=attempt, feasibility_distance=round(distance, 6),
                                 n_inserted=int(result.n_selected), passed=bool(passed),
                                 target_reached=bool(abs(result.final_ate - target) <= args.epsilon),
                                 times=[round(t, 3) for t in (t_sample, t_select, t_check)]))
            if passed:
                break
            if not args.pool_dir:
                os.remove(pool)
    write_rows(args, key, run, attempts, round(time.time() - t_start, 3))


def write_rows(args, key, run, attempts, total):
    """Append the rows of one run to the tables of its sweep."""
    last = attempts[-1]
    status = 'accepted' if last['passed'] else 'rejected'
    sampling, selection, feasibility = (round(sum(a['times'][i] for a in attempts), 3) for i in range(3))
    times = dict(sampling_time_s=sampling, selection_time_s=selection, feasibility_time_s=feasibility)
    row = dict(dataset=args.dataset, **key, run=run)
    if args.sweep == 'pool_size':
        append(args.out, 'pool_size_runs.csv', dict(row, n_inserted=last['n_inserted'], **times))
    elif args.sweep == 'tolerance':
        for a in attempts:
            append(args.out, 'tolerance_runs.csv', dict(row, attempt=a['attempt'], status=status,
                                                        total_time_s=total, n_inserted=a['n_inserted']))
    else:
        append(args.out, 'target_protocol_runs.csv', dict(row, status=status, **times))
        for a in attempts:
            append(args.out, 'target_attempts.csv',
                   dict(dataset=args.dataset, direction=args.direction, target_index=key['target_index'], run=run,
                        **{k: v for k, v in a.items() if k != 'times'}))
        if args.direction == 'up':
            del row['direction']
            append(args.out, 'target_runs.csv', dict(row, n_inserted=last['n_inserted'],
                                                     target_reached=last['target_reached'], status=status))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    parser.add_argument('--sweep', required=True, choices=sorted(GRID))
    parser.add_argument('--values', type=float, nargs='+',
                        help='pool sizes (multiples of the default size), targets (numbers of 5%% steps away '
                             'from the initial ATE) or tolerances; default: the grid of the paper')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--direction', choices=['up', 'down'], default='up', help='of the target sweep')
    parser.add_argument('--trained_target', type=float,
                        help='target of the model behind the ATE-guided pools (default: --target; use '
                             '--trained_target=inf or --trained_target=-inf for the model of one steering '
                             'direction)')
    parser.add_argument('--target', type=float, help='default: Table 1 of the paper')
    parser.add_argument('--epsilon', type=float, help='default: Table 1 of the paper')
    parser.add_argument('--delta', type=float, default=0.15, help='feasibility tolerance')
    parser.add_argument('--attempts', type=int, default=10, help='pools per run, at most')
    parser.add_argument('--pool_dir', help='read the pools from this folder instead of sampling them: '
                                           'attempt a of run r reads pool number attempts * r + a '
                                           '(not with --sweep pool_size)')
    parser.add_argument('--gpu', type=int, default=0, help='-1: CPU')
    parser.add_argument('--steps', type=int, default=50, help='sampling steps')
    parser.add_argument('--chunk', type=int, default=1_100_000, help='tuples sampled per call')
    parser.add_argument('--out', default=os.path.join(HERE, 'runs'))
    args = parser.parse_args()
    if args.pool_dir and args.sweep == 'pool_size':
        parser.error('--sweep pool_size samples its pools; --pool_dir is for the tolerance and target sweeps')
    if args.target is None:
        args.target = common.TARGET[args.dataset]
    if args.epsilon is None:
        args.epsilon = common.EPSILON[args.dataset]
    if args.trained_target is None:
        args.trained_target = args.target
    if args.pool_dir:
        args.pool_dir = os.path.abspath(args.pool_dir)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)

    for value in args.values or GRID[args.sweep]:
        for run in range(args.runs):
            with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as fresh:
                fresh.submit(protocol, args, value, run).result()


if __name__ == '__main__':
    main()
