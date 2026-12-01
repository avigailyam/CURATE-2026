"""Training time (Figure 12, Tables 4 and 10): minutes and epochs of the diffusion training of vanilla TabSyn
or of the ATE-guided model (steering up or down), repeated in one VAE latent space.

    python experiments/RQ3_training_time/run.py --dataset compas --latent_space 0 --config vanilla
"""
import argparse
import concurrent.futures
import contextlib
import csv
import multiprocessing
import os
import random
import re
import runpy
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
STAGE1 = os.path.join(REPO_ROOT, 'ATE-Guided-Tabsyn')
sys.path[:0] = [REPO_ROOT, STAGE1]

from experiments import common  # noqa: E402

# Every training run is seeded: SEED + run for a diffusion training, VAE_SEED + k for latent space k.
# The times reported in the paper were measured with each training run executed on a dedicated GPU.
SEED = {'vanilla': 1000, 'curate_up': 2000, 'curate_down': 3000}
VAE_SEED = 42_000
DIAGNOSTICS = 'diagnostics_curate.csv'


def train_vae(name, seed, gpu, log):
    """tabsyn.vae.main with seeded generators; what it prints goes to log."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.chdir(STAGE1)
    sys.argv = ['tabsyn.vae.main', '--dataname', name, '--gpu', str(gpu)]
    with open(log, 'w') as f, contextlib.redirect_stdout(f):
        runpy.run_module('tabsyn.vae.main', run_name='__main__')


def latent_space(dataset, k, gpu):
    """Name of the dataset folder of latent space k: a copy of the dataset with its own VAE, trained on first use."""
    name = f'{dataset}_latent{k}'
    folder = common.dataset_dir(name)
    if not os.path.isdir(folder):
        shutil.copytree(common.dataset_dir(dataset), folder, ignore=shutil.ignore_patterns('vae_ckpt'))
    if not os.path.exists(os.path.join(folder, 'vae_ckpt', 'train_z.npy')):
        with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as fresh:
            fresh.submit(train_vae, name, VAE_SEED + k, gpu, os.path.join(folder, 'vae_training.log')).result()
    return name


def train(name, config, run, gpu, log):
    """One tabsyn.main training in its own process; what it prints goes to log."""
    command = [sys.executable, '-u', '-m', 'tabsyn.main', '--dataname', name, '--gpu', str(gpu),
               '--seed', str(SEED[config] + run), '--save_log']
    if config != 'vanilla':
        command += ['--mode', 'curate', '--target_ate=' + ('inf' if config == 'curate_up' else '-inf')]
    with open(log, 'w') as f:
        subprocess.run(command, cwd=STAGE1, stdout=f, stderr=subprocess.STDOUT, check=True)


def measure(config, log):
    """Minutes of the training loop and number of epochs, from the log of a training."""
    with open(log, errors='replace') as f:
        text = f.read()
    minutes = float(re.findall(r'^Time:\s*([\d.]+)', text, re.M)[-1]) / 60
    if config == 'vanilla':
        return minutes, max(int(n) for n in re.findall(r'Epoch (\d+)/', text)) + 1
    checkpoint_dir = re.search(r'Checkpoint dir: (.+)', text).group(1).strip()
    with open(os.path.join(checkpoint_dir, DIAGNOSTICS)) as f:
        return minutes, sum(1 for _ in f) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    parser.add_argument('--latent_space', type=int, default=0, help='index of the VAE latent space')
    parser.add_argument('--config', required=True, choices=list(SEED))
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--gpu', type=int, default=0, help='-1: CPU')
    parser.add_argument('--out', default=os.path.join(HERE, 'runs'))
    args = parser.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)

    name = latent_space(args.dataset, args.latent_space, args.gpu)
    table = os.path.join(out, 'training_runs.csv')
    for run in range(args.runs):
        log = os.path.join(out, 'logs', f'{name}_{args.config}_{run}.log')
        train(name, args.config, run, args.gpu, log)
        minutes, epochs = measure(args.config, log)
        new = not os.path.exists(table)
        with open(table, 'a', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            if new:
                writer.writerow(['dataset', 'latent_space', 'config', 'run', 'train_minutes', 'epochs'])
            writer.writerow([args.dataset, args.latent_space, args.config, run, repr(minutes), epochs])


if __name__ == '__main__':
    main()
