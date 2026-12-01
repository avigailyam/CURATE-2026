# Part of CURATE; added to the TabSyn code base.
"""Compute datasets/<name>/vae_ckpt/train_z.npy (VAE latents of the training rows) from vae_ckpt/encoder.pt.

Run inside ATE-Guided-Tabsyn/:  python -m tabsyn.vae.regenerate_train_z --dataname acs
"""

import argparse
import json

import numpy as np
import torch

from tabsyn.vae.model import Encoder_model
from utils_train import preprocess

D_TOKEN = 4
N_HEAD = 1
FACTOR = 32
NUM_LAYERS = 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataname', type=str, required=True)
    args = p.parse_args()

    data_dir = f'../datasets/{args.dataname}'
    with open(f'{data_dir}/info.json') as f:
        info = json.load(f)

    X_num, X_cat, categories, d_numerical = preprocess(data_dir, task_type=info['task_type'])
    X_train_num, _ = X_num
    X_train_cat, _ = X_cat
    X_train_num = torch.tensor(X_train_num).float()
    X_train_cat = torch.tensor(X_train_cat)

    pre_encoder = Encoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR)
    pre_encoder.load_state_dict(torch.load(f'{data_dir}/vae_ckpt/encoder.pt', map_location='cpu'))
    pre_encoder.eval()

    with torch.no_grad():
        train_z = pre_encoder(X_train_num, X_train_cat).cpu().numpy()

    out_path = f'{data_dir}/vae_ckpt/train_z.npy'
    np.save(out_path, train_z)
    print(f'Wrote {out_path}  shape={train_z.shape}')


if __name__ == '__main__':
    main()
