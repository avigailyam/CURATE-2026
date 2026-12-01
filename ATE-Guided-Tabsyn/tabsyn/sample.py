# Modified for CURATE from TabSyn (https://github.com/amazon-science/tabsyn). TabSyn's license: Apache-2.0.
import os
import torch
import numpy as np
import argparse
import warnings
import time

from tabsyn.model import MLPDiffusion, Model
from tabsyn.latent_utils import get_input_generate, recover_data, split_num_cat_target
from tabsyn.diffusion_utils import sample

warnings.filterwarnings('ignore')


def checkpoint_subdir(args) -> str:
    """Checkpoint subfolder of the run (the same function is in main.py)."""
    if args.mode == 'vanilla':
        tag = "vanilla"
        if getattr(args, "num_epochs", 10000) != 10000:
            tag += f"_ep{args.num_epochs}"
        if getattr(args, "seed", None) is not None:
            tag += f"_seed{args.seed}"
        return tag

    if getattr(args, "cate", False):
        tag = "curate_cate"
        if getattr(args, "warmup_mode", "none") != "none":
            tag += f"_warmup{args.warmup_mode}"
            if getattr(args, "min_warmup_epochs", 200) != 200:
                tag += f"_min{args.min_warmup_epochs}"
        return tag
    ate_str = f"{args.target_ate:.4f}".replace("-", "neg")
    tag = f"curate_ate_{ate_str}_q95_safeauto"
    if getattr(args, "warmup_mode", "none") != "none":
        tag += f"_warmup{args.warmup_mode}"
        if getattr(args, "min_warmup_epochs", 200) != 200:
            tag += f"_min{args.min_warmup_epochs}"
    return tag


def main(args):
    device = torch.device(args.device)

    if getattr(args, 'sampling_seed', None) is not None:
        import random
        random.seed(args.sampling_seed)
        np.random.seed(args.sampling_seed)
        torch.manual_seed(args.sampling_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.sampling_seed)
        print(f"[sample] sampling_seed={args.sampling_seed}")

    train_z, _, _, ckpt_path, info, num_inverse, cat_inverse = get_input_generate(args)

    ckpt_path = os.path.join(ckpt_path, checkpoint_subdir(args))

    checkpoint_name = getattr(args, 'checkpoint_name', 'model.pt')
    if os.path.basename(checkpoint_name) != checkpoint_name:
        raise ValueError(f"--checkpoint_name must be a bare filename, got: {checkpoint_name!r}")
    if not checkpoint_name.endswith('.pt'):
        raise ValueError(f"--checkpoint_name must end with '.pt', got: {checkpoint_name!r}")

    print(f"[sample] checkpoint_name={checkpoint_name}")
    print(f"[sample] checkpoint_path={ckpt_path}")

    in_dim = train_z.shape[1]
    mean = train_z.mean(0)

    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    model = Model(denoise_fn=denoise_fn, hid_dim=train_z.shape[1]).to(device)

    ckpt_file = os.path.join(ckpt_path, checkpoint_name)
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
    model.load_state_dict(torch.load(ckpt_file, map_location=device))

    start_time = time.time()
    num_samples = train_z.shape[0]


    x_next = sample(model.denoise_fn_D, num_samples, in_dim, num_steps=args.steps, device=str(device))
    x_next = x_next * 2 + mean.to(device)

    syn_data = x_next.float().cpu().numpy()
    syn_num, syn_cat, syn_target = split_num_cat_target(
        syn_data, info, num_inverse, cat_inverse, args.device
    )
    syn_df = recover_data(syn_num, syn_cat, syn_target, info)

    idx_name_mapping = {int(k): v for k, v in info['idx_name_mapping'].items()}
    syn_df.rename(columns=idx_name_mapping, inplace=True)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    syn_df.to_csv(args.save_path, index=False)

    print(f'Time: {time.time() - start_time:.1f}s')
    print(f'Saved synthetic data to: {args.save_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sampling from a trained ATE-Guided Tabsyn model (vanilla / curate)')
    parser.add_argument('--dataname', type=str, default='adult')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--save_path', type=str, default='synthetic/adult_syn.csv')
    parser.add_argument('--checkpoint_name', type=str, default='model.pt',
                        help="Checkpoint file to load from the checkpoint folder: model.pt "
                             "(lowest loss) or a periodic model_<epoch>.pt.")
    parser.add_argument('--sampling_seed', type=int, default=None,
                        help='Seed of random, numpy and torch for the sampling. Independent of '
                             '--seed, which only selects the checkpoint folder of a vanilla run.')

    # Options of the training run, used to find its checkpoint folder (see checkpoint_subdir).
    parser.add_argument('--mode', type=str, default='vanilla', choices=['vanilla', 'curate'])
    parser.add_argument('--num_epochs', type=int, default=10000,
                        help='Vanilla checkpoint-path resolution only (must match training).')
    parser.add_argument('--seed', type=int, default=None,
                        help='Vanilla checkpoint-path resolution only (must match training --seed).')
    parser.add_argument('--target_ate', type=float, default=0.0)
    parser.add_argument('--cate', action='store_true',
                        help='Load checkpoint from a CATE training run (curate mode).')
    parser.add_argument('--warmup_mode', type=str, default='none',
                        choices=['none', 'size', 'stability'])
    parser.add_argument('--min_warmup_epochs', type=int, default=200)
    parser.add_argument('--warmup_threshold', type=float, default=0.10)

    args = parser.parse_args()

    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
    elif torch.backends.mps.is_available():
        args.device = 'mps'
    else:
        args.device = 'cpu'
    print(f'Device: {args.device}')

    main(args)
