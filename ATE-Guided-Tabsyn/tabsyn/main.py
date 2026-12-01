# Modified for CURATE from TabSyn (https://github.com/amazon-science/tabsyn). TabSyn's license: Apache-2.0.
import os
import torch
import numpy as np

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import warnings
import time

from tqdm import tqdm
from tabsyn.model import MLPDiffusion, Model
from tabsyn.latent_utils import get_input_train
from tabsyn.diagnostics import DiagCSVLogger
from tabsyn.curate import (
    build_curate_state, extract_curate_features, compute_curate_delta,
    compute_curate_influence_loss, compute_safe_autolambda, assign_combined_gradients,
    build_fixed_probe, evaluate_fixed_probe,
    build_curate_cate_state, extract_curate_cate_group_probs, compute_curate_cate_delta,
    evaluate_fixed_probe_cate,
)

warnings.filterwarnings('ignore')


def checkpoint_subdir(args) -> str:
    """Checkpoint subfolder of the run (the same function is in sample.py)."""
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

    if getattr(args, 'seed', None) is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        print(f"[INFO] seed={args.seed}")

    train_z, _, dataset_dir, ckpt_path, info = get_input_train(args)

    ckpt_path = os.path.join(ckpt_path, checkpoint_subdir(args))

    mode = args.mode
    os.makedirs(ckpt_path, exist_ok=True)

    if getattr(args, 'save_log', False):
        import sys
        log_path = os.path.join(ckpt_path, "training.log")
        log_file = open(log_path, "a", buffering=1)

        class Tee:
            def __init__(self, *streams): self.streams = streams
            def write(self, data):
                for s in self.streams: s.write(data)
            def flush(self):
                for s in self.streams: s.flush()
            def fileno(self): return self.streams[0].fileno()

        sys.stdout = Tee(sys.__stdout__, log_file)
        sys.stderr = Tee(sys.__stderr__, log_file)
        print(f"[INFO] Logging to: {log_path}")

    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Checkpoint dir: {ckpt_path}")

    in_dim = train_z.shape[1]
    mean, std = train_z.mean(0), train_z.std(0)
    train_z = (train_z - mean) / 2

    train_csv_path = os.path.join(dataset_dir, "train.csv")

    curate_state = None
    curate_cate_state = None
    if mode == "curate":
        if args.cate:
            print("[curate CATE] ===== Configuration =====")
            print(f"dataset={args.dataname} warmup_mode={getattr(args, 'warmup_mode', 'none')} "
                  f"min_warmup_epochs={getattr(args, 'min_warmup_epochs', 200)} "
                  f"warmup_threshold={getattr(args, 'warmup_threshold', 0.10)} "
                  f"influence_quantile=0.95 lambda_mode=safe_auto utility=tanh scale=original_data_scale")

            curate_cate_state = build_curate_cate_state(
                dataset_dir, train_csv_path, info, device=device,
            )
        else:
            print("[curate] ===== Configuration =====")
            print(f"dataset={args.dataname} target_ate={args.target_ate} warmup_mode={getattr(args, 'warmup_mode', 'none')} "
                  f"min_warmup_epochs={getattr(args, 'min_warmup_epochs', 200)} "
                  f"warmup_threshold={getattr(args, 'warmup_threshold', 0.10)} "
                  f"influence_quantile=0.95 lambda_mode=safe_auto utility=tanh scale=original_data_scale")

            curate_state = build_curate_state(
                dataset_dir, train_csv_path, info, target_ate=args.target_ate, device=device,
            )
        pre_decoder = info["pre_decoder"].to(device)
        for param in pre_decoder.parameters():
            param.requires_grad_(False)

    batch_size = 4096
    train_loader = DataLoader(train_z, batch_size=batch_size, shuffle=True, num_workers=4)

    num_epochs = getattr(args, 'num_epochs', 10000) + 1

    denoise_fn = MLPDiffusion(in_dim, 1024).to(device)
    print(denoise_fn)
    print("Parameters:", sum(p.numel() for p in denoise_fn.parameters()))

    model = Model(denoise_fn=denoise_fn, hid_dim=train_z.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20)
    model.train()

    if mode == "curate":
        token_dim = info["token_dim"]
        num_tokens = in_dim // token_dim
        z_mean_dev = mean.to(device)
        P_mean     = model.loss_fn.P_mean
        P_std      = model.loss_fn.P_std
        sigma_data = model.loss_fn.sigma_data

    # curate: optional warmup (--warmup_mode) during which the influence loss is off.
    warmup_mode      = getattr(args, 'warmup_mode', 'none')
    warmup_threshold = getattr(args, 'warmup_threshold', 0.10)
    ate_active       = True
    ema_t_std        = 0.0
    warmup_until     = 0

    min_warmup_epochs = getattr(args, 'min_warmup_epochs', 200)

    if mode == "curate" and warmup_mode != 'none':
        ate_active = False
        if warmup_mode == 'size':
            n_train      = len(train_z)
            warmup_until = max(500, min(3000, n_train // 20))
            print(f"[Warmup] mode=size  activate after epoch {warmup_until} "
                  f"(n_train={n_train}, n_train//20={n_train // 20})")
        else:  # stability
            print(f"[Warmup] mode=stability  T_col EMA std threshold={warmup_threshold}  "
                  f"min_warmup_epochs={min_warmup_epochs}")

    # curate: diagnostics, logged to diagnostics_curate.csv in the checkpoint folder.
    fixed_probe = build_fixed_probe(train_z, P_mean, P_std, device) if mode == "curate" else None
    diag_logger = DiagCSVLogger(os.path.join(ckpt_path, "diagnostics_curate.csv")) if mode == "curate" else None

    best_loss = float('inf')
    patience = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        pbar = tqdm(train_loader, total=len(train_loader))
        pbar.set_description(f"Epoch {epoch+1}/{num_epochs}")

        batch_loss = 0.0
        len_input = 0

        if mode == "curate":
            recon_loss_accum = 0.0
            recon_loss_n = 0
            epoch_diag = {k: [] for k in [
                "recon_loss", "influence_loss", "total_loss", "bonus",
                "signed_mean", "signed_median", "signed_p90", "signed_p95", "helpful_fraction",
                "normalized_mean", "normalized_p90", "normalized_p95",
                "positive_saturation_fraction", "negative_saturation_fraction",
                "grad_norm_recon", "grad_norm_influence", "grad_cosine",
                "lambda_norm", "lambda_safe", "lambda_selected",
                "scaled_to_recon_ratio", "raw_gradient_first_order_recon_margin",
            ]}

        if mode == "curate" and warmup_mode == 'size' and not ate_active and epoch >= warmup_until:
            ate_active = True
            print(f"\n[Warmup] ATE constraint activated at epoch {epoch + 1}")

        for batch in pbar:
            e_used_direct_grad = False

            if mode == "curate":
                inputs = batch.float().to(device)
                B = inputs.shape[0]
                rnd_normal = torch.randn(B, device=device)
                sigma = (rnd_normal * P_std + P_mean).exp()
                diff_weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data)**2
                n = torch.randn_like(inputs) * sigma.unsqueeze(1)
                D_yn = model.denoise_fn_D(inputs + n, sigma)
                per_sample = diff_weight.unsqueeze(1) * ((D_yn - inputs)**2)
                recon_loss = per_sample.mean()
                recon_loss_accum += recon_loss.item() * B
                recon_loss_n += B

                if ate_active or warmup_mode == 'stability':
                    z_syn = D_yn * 2 + z_mean_dev
                    x_hat_num, x_hat_cat = pre_decoder(z_syn.reshape(B, num_tokens, token_dim))
                    if args.cate:
                        Z_new, Y_new = extract_curate_features(
                            x_hat_num, x_hat_cat, curate_cate_state["col_order"],
                            curate_cate_state["torch_inv"], B, device,
                        )
                    else:
                        Z_new, Y_new = extract_curate_features(
                            x_hat_num, x_hat_cat, curate_state["col_order"],
                            curate_state["torch_inv"], B, device,
                        )
                    if warmup_mode == 'stability' and not ate_active:
                        ema_t_std = 0.9 * ema_t_std + 0.1 * float(Z_new[:, 1].std())
                        if epoch >= min_warmup_epochs and ema_t_std > warmup_threshold:
                            ate_active = True
                            print(f"\n[Warmup] ATE constraint activated at epoch {epoch + 1} "
                                  f"(T_col EMA std={ema_t_std:.4f} > {warmup_threshold}, "
                                  f"min_warmup={min_warmup_epochs} satisfied)")

                if ate_active:
                    assert D_yn.requires_grad
                    assert not any(p.requires_grad for p in pre_decoder.parameters())

                    if args.cate:
                        p_0, p_1 = extract_curate_cate_group_probs(
                            x_hat_cat, curate_cate_state["cate_col_positions"],
                        )
                        delta = compute_curate_cate_delta(
                            Z_new, Y_new,
                            curate_cate_state["P_D_0"], curate_cate_state["beta_D_0"],
                            curate_cate_state["P_D_1"], curate_cate_state["beta_D_1"],
                            p_0, p_1,
                            curate_cate_state["direction_0"], curate_cate_state["direction_1"],
                        )
                        # The group directions are already applied by compute_curate_cate_delta.
                        influence_result = compute_curate_influence_loss(
                            delta, 1.0, curate_cate_state["positive_quantile_scale"],
                        )
                    else:
                        delta = compute_curate_delta(
                            Z_new, Y_new, curate_state["P_D"], curate_state["beta_D"],
                        )
                        influence_result = compute_curate_influence_loss(
                            delta, curate_state["direction"], curate_state["positive_quantile_scale"],
                        )
                    influence_loss = influence_result["influence_loss"]
                    assert influence_loss.requires_grad
                    assert influence_result["bonus"].requires_grad

                    trainable_params = [p for p in model.parameters() if p.requires_grad]
                    optimizer.zero_grad(set_to_none=True)
                    autolambda = compute_safe_autolambda(trainable_params, recon_loss, influence_loss)
                    lambda_t = float(autolambda["lambda_selected"])
                    assign_combined_gradients(trainable_params, autolambda["g_R"], autolambda["g_I"], lambda_t)
                    e_used_direct_grad = True

                    loss = recon_loss + lambda_t * influence_loss   # for logging; gradients are set above
                    pbar.set_postfix({
                        "Loss": loss.item(), "recon": recon_loss.item(),
                        "bonus": influence_result["bonus"].item(), "lam": lambda_t, "ATE": "ON",
                    })

                    with torch.no_grad():
                        si = influence_result["signed_influence"].detach()
                        ni = influence_result["normalized_influence"].detach()
                        epoch_diag["recon_loss"].append(float(recon_loss.item()))
                        epoch_diag["influence_loss"].append(float(influence_loss.item()))
                        epoch_diag["total_loss"].append(float(loss.item()))
                        epoch_diag["bonus"].append(float(influence_result["bonus"].item()))
                        epoch_diag["signed_mean"].append(float(si.mean().item()))
                        epoch_diag["signed_median"].append(float(si.median().item()))
                        epoch_diag["signed_p90"].append(float(torch.quantile(si, 0.90).item()))
                        epoch_diag["signed_p95"].append(float(torch.quantile(si, 0.95).item()))
                        epoch_diag["helpful_fraction"].append(float((si > 0).float().mean().item()))
                        epoch_diag["normalized_mean"].append(float(ni.mean().item()))
                        epoch_diag["normalized_p90"].append(float(torch.quantile(ni, 0.90).item()))
                        epoch_diag["normalized_p95"].append(float(torch.quantile(ni, 0.95).item()))
                        epoch_diag["positive_saturation_fraction"].append(float((ni > 2.0).float().mean().item()))
                        epoch_diag["negative_saturation_fraction"].append(float((ni < -2.0).float().mean().item()))
                        epoch_diag["grad_norm_recon"].append(autolambda["grad_norm_recon"])
                        epoch_diag["grad_norm_influence"].append(autolambda["grad_norm_influence"])
                        epoch_diag["grad_cosine"].append(autolambda["grad_cosine"])
                        epoch_diag["lambda_norm"].append(autolambda["lambda_norm"])
                        epoch_diag["lambda_safe"].append(autolambda["lambda_safe"])
                        epoch_diag["lambda_selected"].append(lambda_t)
                        epoch_diag["scaled_to_recon_ratio"].append(autolambda["scaled_to_recon_ratio"])
                        epoch_diag["raw_gradient_first_order_recon_margin"].append(
                            autolambda["raw_gradient_first_order_recon_margin"])

                    if getattr(args, 'debug_diag', False) and epoch % args.diag_every == 0 and len_input == 0:
                        with torch.no_grad():
                            print(f"\n[curate DIAG ep={epoch}] ---- batch {B} samples ----")
                            print(f"  loss: recon_loss={recon_loss.item():.6f} influence_loss={influence_loss.item():.6f} "
                                  f"bonus={influence_result['bonus'].item():.6f} lambda={lambda_t:.6g} "
                                  f"scaled_influence_term={lambda_t*influence_loss.item():.6f} total_loss={loss.item():.6f}")
                            dl = delta.detach()
                            print(f"  raw delta: min={dl.min().item():.6g} median={dl.median().item():.6g} "
                                  f"mean={dl.mean().item():.6g} max={dl.max().item():.6g}")
                            si = influence_result["signed_influence"].detach()
                            helpful_fraction = float((si > 0).float().mean().item())
                            print(f"  signed influence: min={si.min().item():.6g} median={si.median().item():.6g} "
                                  f"mean={si.mean().item():.6g} max={si.max().item():.6g} helpful_fraction={helpful_fraction:.4f}")
                            ni = influence_result["normalized_influence"].detach()
                            print(f"  normalized influence: min={ni.min().item():.6g} median={ni.median().item():.6g} "
                                  f"mean={ni.mean().item():.6g} max={ni.max().item():.6g}")
                            print(f"  automatic lambda: grad_norm_recon={autolambda['grad_norm_recon']:.6g} "
                                  f"grad_norm_influence={autolambda['grad_norm_influence']:.6g} "
                                  f"grad_cosine={autolambda['grad_cosine']:.6g} "
                                  f"lambda_norm={autolambda['lambda_norm']:.6g} lambda_safe={autolambda['lambda_safe']:.6g} "
                                  f"lambda_selected={lambda_t:.6g} "
                                  f"raw_gradient_first_order_recon_margin={autolambda['raw_gradient_first_order_recon_margin']:.6g}")
                            print("[curate DIAG] ---- end ----")
                else:
                    loss = recon_loss
                    if warmup_mode == 'stability':
                        pbar.set_postfix({"Loss": loss.item(), "T_std_ema": f"{ema_t_std:.4f}", "ATE": "warmup"})
                    else:
                        pbar.set_postfix({"Loss": loss.item(), "ep": f"{epoch+1}/{warmup_until}", "ATE": "warmup"})

            else:  # vanilla
                inputs = batch.float().to(device)
                loss = model(inputs)

            batch_loss += loss.item() * len(inputs)
            len_input += len(inputs)

            if mode == "curate" and e_used_direct_grad:
                optimizer.step()
            else:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if mode != "curate":
                pbar.set_postfix({"Loss": loss.item()})

        # curate: the LR schedule, early stopping and model.pt use the diffusion loss only.
        if mode == "curate":
            curr_loss = recon_loss_accum / recon_loss_n
        else:
            curr_loss = batch_loss / len_input
        scheduler.step(curr_loss)

        if curr_loss < best_loss:
            best_loss = curr_loss
            patience = 0
            torch.save(model.state_dict(), f'{ckpt_path}/model.pt')
        else:
            patience += 1
            if patience == 500:
                print('Early stopping')
                break

        if mode == "curate":
            def _avg(key):
                vals = epoch_diag[key]
                return float(np.mean(vals)) if vals else None

            probe_metrics = {}
            if epoch % args.diag_every == 0:
                if args.cate:
                    probe_metrics = evaluate_fixed_probe_cate(
                        model, fixed_probe, curate_cate_state, pre_decoder,
                        sigma_data, z_mean_dev, num_tokens, token_dim, device,
                    )
                else:
                    probe_metrics = evaluate_fixed_probe(
                        model, fixed_probe, curate_state, pre_decoder,
                        sigma_data, z_mean_dev, num_tokens, token_dim, device,
                    )
                if getattr(args, 'debug_diag', False):
                    print(f"[curate FIXED PROBE ep={epoch}] " + " ".join(
                        f"{k}={v:.6g}" for k, v in probe_metrics.items()))

            if epoch_diag["recon_loss"]:
                diag_logger.log({
                    "epoch": epoch,
                    "recon_loss": _avg("recon_loss"),
                    "influence_loss": _avg("influence_loss"),
                    "total_loss": _avg("total_loss"),
                    "q_D": curate_cate_state["positive_quantile_scale"] if args.cate
                           else curate_state["positive_quantile_scale"],
                    "signed_mean": _avg("signed_mean"),
                    "signed_median": _avg("signed_median"),
                    "signed_p90": _avg("signed_p90"),
                    "signed_p95": _avg("signed_p95"),
                    "helpful_fraction": _avg("helpful_fraction"),
                    "normalized_mean": _avg("normalized_mean"),
                    "normalized_p90": _avg("normalized_p90"),
                    "normalized_p95": _avg("normalized_p95"),
                    "positive_saturation_fraction": _avg("positive_saturation_fraction"),
                    "negative_saturation_fraction": _avg("negative_saturation_fraction"),
                    "grad_norm_recon": _avg("grad_norm_recon"),
                    "grad_norm_influence": _avg("grad_norm_influence"),
                    "grad_cosine": _avg("grad_cosine"),
                    "lambda_norm": _avg("lambda_norm"),
                    "lambda_safe": _avg("lambda_safe"),
                    "lambda_selected": _avg("lambda_selected"),
                    "scaled_to_recon_ratio": _avg("scaled_to_recon_ratio"),
                    "raw_gradient_first_order_recon_margin": _avg("raw_gradient_first_order_recon_margin"),
                    **{k: v for k, v in probe_metrics.items() if k in (
                        "fixed_probe_signed_mean", "fixed_probe_signed_p90",
                        "fixed_probe_signed_p95", "fixed_probe_helpful_fraction")},
                })

        if epoch % 1000 == 0:
            torch.save(model.state_dict(), f'{ckpt_path}/model_{epoch}.pt')

    if diag_logger is not None:
        diag_logger.close()

    print('Time:', time.time() - start_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ATE-Guided Tabsyn training (vanilla / curate)')
    parser.add_argument('--dataname', type=str, default='adult')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed of random, numpy and torch, set before the model is built. In '
                             'vanilla mode it is also added to the checkpoint folder name, together '
                             'with --num_epochs when that differs from the default.')
    parser.add_argument('--mode', type=str, default='vanilla', choices=['vanilla', 'curate'])
    parser.add_argument('--cate', action='store_true',
                        help='curate mode only: equalize ATE across condition groups (Section 4.4) '
                             'instead of steering a single ATE. Requires cate_config in info.json.')
    parser.add_argument('--target_ate', type=float, default=0.0,
                        help='Desired ATE (curate mode). Column config comes from info.json.')
    parser.add_argument('--warmup_mode', type=str, default='none',
                        choices=['none', 'size', 'stability'],
                        help='curate mode: skip ATE weighting until the decoder stabilises. '
                             '"none" (default): ATE active from epoch 1. '
                             '"size": activate after max(500, min(3000, n_train//20)) epochs. '
                             '"stability": activate when T_col batch-std EMA > --warmup_threshold.')
    parser.add_argument('--warmup_threshold', type=float, default=0.10,
                        help='EMA threshold for T_col std to activate the ATE constraint '
                             '(only used with --warmup_mode stability).')
    parser.add_argument('--min_warmup_epochs', type=int, default=200,
                        help='Minimum number of epochs before the ATE constraint can activate '
                             '(only used with --warmup_mode stability).')
    parser.add_argument('--save_log', action='store_true',
                        help='Write output to training.log inside the checkpoint directory.')
    parser.add_argument('--debug_diag', action='store_true',
                        help='curate mode: print detailed diagnostics every --diag_every epochs.')
    parser.add_argument('--num_epochs', type=int, default=10000,
                        help='Number of training epochs (both modes).')
    parser.add_argument('--diag_every', type=int, default=200,
                        help='Epoch interval for curate mode diagnostics (fixed-probe evaluation, debug prints).')

    args = parser.parse_args()

    if args.gpu != -1 and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu}'
        print(f'Using CUDA GPU: {args.device}')
    elif torch.backends.mps.is_available():
        args.device = 'mps'
        print('Using Apple Silicon GPU (MPS)')
    else:
        args.device = 'cpu'
        print('Using CPU')

    main(args)
