"""Runtime breakdown (Table 5): seconds of one stage of CURATE, which is the VAE training, computing q_D,
sampling a candidate pool, or the feasibility check of a solution.

    python experiments/RQ3_runtime_breakdown/run.py --dataset compas --stage q_d
"""
import argparse
import concurrent.futures
import csv
import json
import multiprocessing
import os
import re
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
from curate.feasibility import FeasibilityCheck  # noqa: E402
from experiments import common  # noqa: E402

RUNS = {'vae': 5, 'q_d': 5, 'sampling': 80, 'feasibility': 100}
SAMPLING_SEED = 10_000


def time_vae(args, run):
    """Seconds tabsyn.vae.main reports for latent space `run` of the training-time experiment."""
    with open(os.path.join(common.dataset_dir(f'{args.dataset}_latent{run}'), 'vae_training.log')) as f:
        return float(re.search(r'Training time:\s*([\d.]+)\s*mins', f.read()).group(1)) * 60


def time_q_d(args, run):
    """Seconds of the OLS fit on the training data, the influence of every training tuple and their q_D."""
    from tabsyn.influence_weights import build_ols_state, compute_raw_deltas
    folder = common.dataset_dir(args.dataset)
    with open(os.path.join(folder, 'info.json')) as f:
        query = json.load(f)['ate_config']
    t0 = time.perf_counter()
    ols = build_ols_state(os.path.join(folder, 'train.csv'), treatment_name=query['treatment'],
                          outcome_name=query['outcome'], confounder_names=query['confounders'],
                          categorical_cols=query.get('categorical_confounders', []),
                          treatment_binarize=query.get('treatment_binarize'))
    signed = 1.0 * compute_raw_deltas(ols)
    positive = signed[signed > 0]
    np.quantile(positive if len(positive) >= 20 else np.abs(signed), 0.95)
    return round(time.perf_counter() - t0, 3)


def time_sampling(args, run):
    """Seconds of one tabsyn.sample call, from its seeding to the written pool."""
    import torch
    from tabsyn import sample as sampler
    device = f'cuda:{args.gpu}' if args.gpu != -1 and torch.cuda.is_available() else 'cpu'
    os.chdir(STAGE1)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        options = argparse.Namespace(dataname=args.dataset, mode='curate', target_ate=args.trained_target,
                                     steps=args.steps, device=device, sampling_seed=SAMPLING_SEED + 1000 * run,
                                     save_path=os.path.join(tmp, 'pool.csv'))
        t0 = time.time()
        sampler.main(options)
        return round(time.time() - t0, 3)


def time_feasibility(args, run, check):
    """Seconds of reading and checking the dataset CURATE augments from pool `run`, and whether it passes."""
    q = common.query(args.dataset)
    pool = os.path.join(args.pool_dir, os.path.basename(common.pool_path(args.dataset, run, args.trained_target)))
    result = CURATE(CURATEConfig(**q, syn_path=pool, target_ate=args.target, epsilon=args.epsilon)).run()
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        augmented = os.path.join(tmp, 'dataset_after.csv')
        result.dataset_after.to_csv(augmented, index=False)
        t0 = time.time()
        passed, _ = check(pd.read_csv(augmented), args.delta)
        return round(time.time() - t0, 1), bool(passed)


def append(out, name, row):
    path = os.path.join(out, name)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    parser.add_argument('--stage', required=True, choices=list(RUNS))
    parser.add_argument('--runs', type=int, help='default: the number of runs of the paper')
    parser.add_argument('--trained_target', type=float, help='target of the model behind the ATE-guided pools')
    parser.add_argument('--target', type=float, help='default: Table 1 of the paper')
    parser.add_argument('--epsilon', type=float, help='default: Table 1 of the paper')
    parser.add_argument('--delta', type=float, default=0.15, help='feasibility tolerance')
    parser.add_argument('--pool_dir', default=common.SYNTHETIC_DIR, help='folder of the stage-1 pools')
    parser.add_argument('--gpu', type=int, default=0, help='-1: CPU')
    parser.add_argument('--steps', type=int, default=50, help='sampling steps')
    parser.add_argument('--out', default=os.path.join(HERE, 'runs'))
    args = parser.parse_args()
    if args.target is None:
        args.target = common.TARGET[args.dataset]
    if args.epsilon is None:
        args.epsilon = common.EPSILON[args.dataset]
    if args.trained_target is None:
        args.trained_target = args.target
    args.pool_dir, args.out = os.path.abspath(args.pool_dir), os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)

    if args.stage == 'feasibility':
        check = FeasibilityCheck(common.query(args.dataset)['ori_path'],
                                 os.path.join(common.dataset_dir(args.dataset), 'info.json'),
                                 common.FEASIBILITY_COLUMNS.get(args.dataset))
    for run in range(RUNS[args.stage] if args.runs is None else args.runs):
        row = dict(dataset=args.dataset, stage=args.stage, run=run)
        if args.stage == 'feasibility':
            seconds, passed = time_feasibility(args, run, check)
            append(args.out, 'feasibility_runs.csv', dict(dataset=args.dataset, run=run, time_s=seconds,
                                                          feasibility_pass=passed))
        elif args.stage == 'sampling':
            with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as fresh:
                append(args.out, 'stage_times.csv', dict(row, time_s=fresh.submit(time_sampling, args, run).result()))
        else:
            seconds = (time_vae if args.stage == 'vae' else time_q_d)(args, run)
            append(args.out, 'stage_times.csv', dict(row, time_s=seconds))


if __name__ == '__main__':
    main()
