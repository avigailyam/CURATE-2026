# Part of CURATE; added to the TabSyn code base.
"""Influence loss of curate-mode training (ATE and CATE).

Maps decoder outputs back to the original table scale, scores each decoded tuple by its closed-form
OLS ATE influence on the training data, and computes lambda = min(lambda_norm, lambda_safe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

import utils_train
from tabsyn.influence_weights import (
    encoder_categories,
    _build_design_matrix,
    _encode_outcome,
    build_ols_state,
    build_ols_state_cate,
    compute_raw_deltas,
    get_ate_col_positions,
    get_cate_col_positions,
)

SQRT_2 = math.sqrt(2.0)
BOUNDS_THRESHOLD = 1e-7   # sklearn.preprocessing._data.BOUNDS_THRESHOLD


def torch_normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / SQRT_2))


def torch_interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Differentiable np.interp for an ascending 1-D xp (constant outside [xp[0], xp[-1]])."""
    xp = xp.contiguous()
    fp = fp.contiguous()
    idx = torch.searchsorted(xp, x.contiguous(), right=False)
    idx = torch.clamp(idx, 1, xp.shape[0] - 1)
    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = fp[idx - 1]
    y1 = fp[idx]
    slope = (y1 - y0) / (x1 - x0).clamp_min(1e-12)
    out = y0 + slope * (x - x0)
    out = torch.where(x <= xp[0], fp[0].expand_as(out), out)
    out = torch.where(x >= xp[-1], fp[-1].expand_as(out), out)
    return out


def torch_quantile_inverse_col(z: torch.Tensor, references: torch.Tensor,
                                quantiles_col: torch.Tensor) -> torch.Tensor:
    """Differentiable inverse of QuantileTransformer(output_distribution='normal') for one column."""
    p = torch_normal_cdf(z)
    out = torch_interp(p, references, quantiles_col)
    lower_bound_y = quantiles_col[0]
    upper_bound_y = quantiles_col[-1]
    lower_mask = (p - BOUNDS_THRESHOLD) < 0.0
    upper_mask = (p + BOUNDS_THRESHOLD) > 1.0
    out = torch.where(upper_mask, upper_bound_y.expand_as(out), out)
    out = torch.where(lower_mask, lower_bound_y.expand_as(out), out)
    return out


@dataclass
class TorchQuantileInverse:
    """A fitted QuantileTransformer as torch tensors, with a differentiable per-column inverse."""
    references: torch.Tensor          # (Q,)
    quantiles: torch.Tensor           # (Q, n_num_cols)
    device: torch.device

    @classmethod
    def from_sklearn(cls, transformer, device):
        assert transformer.output_distribution == "normal", (
            f"CURATE only implements the differentiable inverse for "
            f"output_distribution='normal', got {transformer.output_distribution!r}."
        )
        references = torch.tensor(transformer.references_, dtype=torch.float64, device=device)
        quantiles = torch.tensor(transformer.quantiles_, dtype=torch.float64, device=device)
        return cls(references=references, quantiles=quantiles, device=device)

    def inverse_col(self, z: torch.Tensor, col: int) -> torch.Tensor:
        """Map column `col` of the decoder's numerical output to the table scale (keeps z's dtype)."""
        in_dtype = z.dtype
        z64 = z.to(torch.float64)
        out = torch_quantile_inverse_col(z64, self.references, self.quantiles[:, col])
        return out.to(in_dtype)


def validate_torch_inverse(transformer, device, n_test: int = 2000, seed: int = 0):
    """Return a TorchQuantileInverse checked against sklearn's inverse_transform (max error <= 1e-4)."""
    torch_inv = TorchQuantileInverse.from_sklearn(transformer, device)
    n_cols = transformer.quantiles_.shape[1]
    rng = np.random.default_rng(seed)

    print("[curate scale check]")
    worst_max_err = 0.0
    for col in range(n_cols):
        z_np = rng.normal(0.0, 1.5, size=n_test).astype(np.float64)
        z_np = np.concatenate([z_np, [-5.5, -3.0, -0.001, 0.0, 0.001, 3.0, 5.5]])

        X_col = np.zeros((len(z_np), n_cols), dtype=np.float64)
        X_col[:, col] = z_np
        ref_inverse = transformer.inverse_transform(X_col)[:, col]

        z_t = torch.tensor(z_np, dtype=torch.float64, device=device)
        torch_out = torch_inv.inverse_col(z_t, col).cpu().numpy()

        abs_err = np.abs(torch_out - ref_inverse)
        max_abs_error = float(abs_err.max())
        mean_abs_error = float(abs_err.mean())
        worst_max_err = max(worst_max_err, max_abs_error)
        print(f"  col={col}: max_abs_error={max_abs_error:.8g} mean_abs_error={mean_abs_error:.8g}")

    tol = 1e-4
    if worst_max_err > tol:
        raise RuntimeError(
            f"[curate scale check] Torch inverse does not match sklearn reference "
            f"within tolerance ({worst_max_err:.6g} > {tol:g}). Refusing to proceed with "
            f"a mismatched-scale influence computation."
        )
    print(f"[curate scale check] PASSED (worst max_abs_error={worst_max_err:.6g} <= {tol:g})")
    return torch_inv


def resolve_curate_column_order(info: dict, train_csv_path: str) -> dict:
    """Decoder-output positions of treatment, outcome and confounders (confounders in ate_config order)."""
    base = get_ate_col_positions(info, train_csv_path=train_csv_path)

    ate_cfg = info["ate_config"]
    column_names = info["column_names"]
    num_col_idx = info["num_col_idx"]
    cat_col_idx = info.get("cat_col_idx", [])
    target_col_idx = info["target_col_idx"]
    task_type = info.get("task_type", "binclass")
    num_offset = len(target_col_idx) if task_type == "regression" else 0
    cat_offset = len(target_col_idx) if task_type != "regression" else 0
    name_to_colidx = {name: i for i, name in enumerate(column_names)}
    categorical_confounders = set(ate_cfg.get("categorical_confounders", []))

    def _resolve_conf(name):
        colidx = name_to_colidx[name]
        expand_onehot = name in categorical_confounders
        if colidx in num_col_idx:
            i = num_col_idx.index(colidx)
            return {"name": name, "is_categorical": False, "expand_onehot": False,
                    "num_pos": num_offset + i, "cat_idx": None, "cat_values": None}
        if colidx in cat_col_idx:
            i = cat_col_idx.index(colidx)
            cat_values = None
            if not expand_onehot:
                # Categorical in the VAE but numeric in the OLS design: use the expected
                # numeric value of its categories (see extract_curate_features).
                cats_sorted = encoder_categories(train_csv_path, i)
                try:
                    cat_values = [float(c) for c in cats_sorted]
                except ValueError as e:
                    raise NotImplementedError(
                        f"CURATE: confounder '{name}' is categorical (per cat_col_idx) and not "
                        f"in categorical_confounders, but its category labels are not numeric "
                        f"({cats_sorted}), so there is no well-defined raw-value passthrough "
                        f"matching build_ols_state's col.values.astype(float) convention."
                    ) from e
            return {"name": name, "is_categorical": True, "expand_onehot": expand_onehot,
                    "num_pos": None, "cat_idx": cat_offset + i, "cat_values": cat_values}
        raise ValueError(f"CURATE: confounder '{name}' must be a plain num/cat column, not the target.")

    confounders = [_resolve_conf(cname) for cname in ate_cfg.get("confounders", [])]

    return {
        "treatment_is_categorical": base["treatment_num_pos"] is None,
        "treatment_num_pos": base["treatment_num_pos"],
        "treatment_cat_idx": base["treatment_cat_idx"],
        "treatment_binarize_1_idxs": base["treatment_binarize_1_cat_idxs"],
        "outcome_is_categorical": base["outcome_cat_idx"] is not None,
        "outcome_num_pos": base["outcome_num_pos"],
        "outcome_cat_idx": base["outcome_cat_idx"],
        "confounders": confounders,
    }


def extract_curate_features(x_hat_num, x_hat_cat, col_order: dict, torch_inv: TorchQuantileInverse,
                                B: int, device, outcome_positive_idx: int = 1):
    """Differentiable (Z, Y) in the table scale; Z = [1, T, confounder blocks] as in build_ols_state."""
    def _numeric(pos):
        return torch_inv.inverse_col(x_hat_num[:, pos], pos)

    if not col_order["treatment_is_categorical"]:
        T_col = _numeric(col_order["treatment_num_pos"])
    elif col_order["treatment_binarize_1_idxs"] is not None:
        probs = torch.softmax(x_hat_cat[col_order["treatment_cat_idx"]], dim=-1)
        T_col = probs[:, col_order["treatment_binarize_1_idxs"]].sum(dim=-1)
    else:
        raise NotImplementedError(
            "CURATE requires 'treatment_binarize' in ate_config for categorical "
            "treatments (needs a scalar 0/1 treatment column, matching build_ols_state)."
        )

    if col_order["outcome_is_categorical"]:
        probs = torch.softmax(x_hat_cat[col_order["outcome_cat_idx"]], dim=-1)
        Y_col = probs[:, outcome_positive_idx]
    else:
        Y_col = _numeric(col_order["outcome_num_pos"])

    blocks = []
    for conf in col_order["confounders"]:
        if conf["is_categorical"]:
            probs = torch.softmax(x_hat_cat[conf["cat_idx"]], dim=-1)   # (B, k)
            if conf["expand_onehot"]:
                blocks.append(probs)
            else:
                cat_values = torch.tensor(conf["cat_values"], device=device, dtype=probs.dtype)
                blocks.append((probs * cat_values).sum(dim=-1, keepdim=True))   # (B, 1)
        else:
            blocks.append(_numeric(conf["num_pos"]).unsqueeze(1))       # (B, 1)

    ones = torch.ones(B, 1, device=device, dtype=T_col.dtype)
    X_conf = torch.cat(blocks, dim=1) if blocks else torch.empty(B, 0, device=device, dtype=T_col.dtype)
    Z = torch.cat([ones, T_col.unsqueeze(1), X_conf], dim=1)
    return Z, Y_col


def compute_curate_delta(Z: torch.Tensor, Y: torch.Tensor, P_D: torch.Tensor, beta_D: torch.Tensor) -> torch.Tensor:
    """Sherman-Morrison change of the OLS treatment coefficient when each row (Z_i, Y_i) is added."""
    H = Z @ P_D
    h_treat = H[:, 1]
    leverage = (Z * H).sum(dim=1)
    residual = Y - (Z @ beta_D).squeeze(-1)
    delta = h_treat * residual / (1.0 + leverage)
    return delta


def compute_curate_influence_loss(delta: torch.Tensor, direction: float, q_D: float,
                                      epsilon_q: float = 1e-12) -> dict:
    """influence_loss = -mean(tanh(direction * delta / (q_D + epsilon_q))), with its parts."""
    signed_influence = direction * delta
    normalized_influence = signed_influence / (q_D + epsilon_q)
    utility_per_example = torch.tanh(normalized_influence)
    bonus = utility_per_example.mean()
    influence_loss = -bonus
    return {
        "signed_influence": signed_influence,
        "normalized_influence": normalized_influence,
        "utility_per_example": utility_per_example,
        "bonus": bonus,
        "influence_loss": influence_loss,
    }


def compute_safe_autolambda(params, recon_loss: torch.Tensor, influence_loss: torch.Tensor,
                             grad_eps: float = 1e-12, safety_margin: float = 0.99) -> dict:
    """lambda = min(lambda_norm, lambda_safe) from both loss gradients; 0 if g_I is ~0 or not finite."""
    g_R_raw = torch.autograd.grad(recon_loss, params, retain_graph=True, allow_unused=True)
    g_I_raw = torch.autograd.grad(influence_loss, params, retain_graph=False, allow_unused=True)

    g_R, g_I = [], []
    n_R2 = torch.zeros((), device=recon_loss.device, dtype=torch.float64)
    n_I2 = torch.zeros((), device=recon_loss.device, dtype=torch.float64)
    dot = torch.zeros((), device=recon_loss.device, dtype=torch.float64)
    for p, gr, gi in zip(params, g_R_raw, g_I_raw):
        gr = gr if gr is not None else torch.zeros_like(p)
        gi = gi if gi is not None else torch.zeros_like(p)
        g_R.append(gr)
        g_I.append(gi)
        n_R2 = n_R2 + (gr.double() * gr.double()).sum()
        n_I2 = n_I2 + (gi.double() * gi.double()).sum()
        dot = dot + (gr.double() * gi.double()).sum()

    n_R_f = float(torch.sqrt(n_R2).item())
    n_I_f = float(torch.sqrt(n_I2).item())
    dot_f = float(dot.item())

    if n_I_f <= grad_eps:
        lambda_selected = 0.0
        lambda_norm = float("inf")
        lambda_safe = float("inf")
    else:
        lambda_norm = n_R_f / (n_I_f + grad_eps)
        if dot_f >= 0:
            lambda_safe = float("inf")
        else:
            lambda_safe = safety_margin * (n_R_f ** 2) / (-dot_f + grad_eps)
        lambda_selected = min(lambda_norm, lambda_safe)

    if not np.isfinite(lambda_selected):
        print(f"[curate] WARNING: non-finite lambda_selected ({lambda_selected!r}) -- using 0.0.")
        lambda_selected = 0.0

    grad_cosine = (dot_f / (n_R_f * n_I_f + grad_eps)) if (n_R_f > 0 and n_I_f > 0) else 0.0
    raw_gradient_first_order_recon_margin = n_R_f ** 2 + lambda_selected * dot_f  # dot(gR, gR + lambda*gI)

    return {
        "g_R": g_R, "g_I": g_I,
        "grad_norm_recon": n_R_f, "grad_norm_influence": n_I_f, "grad_dot": dot_f,
        "grad_cosine": grad_cosine,
        "lambda_norm": lambda_norm, "lambda_safe": lambda_safe, "lambda_selected": lambda_selected,
        "raw_gradient_first_order_recon_margin": raw_gradient_first_order_recon_margin,
        "scaled_influence_grad_norm": lambda_selected * n_I_f,
        "scaled_to_recon_ratio": (lambda_selected * n_I_f) / (n_R_f + grad_eps),
    }


def assign_combined_gradients(params, g_R, g_I, lambda_t: float) -> None:
    """Set p.grad = g_R + lambda_t * g_I for every parameter."""
    for p, gr, gi in zip(params, g_R, g_I):
        p.grad = gr + lambda_t * gi


def build_curate_state(dataset_dir: str, train_csv_path: str, info: dict,
                           target_ate: float, device, epsilon_q: float = 1e-12) -> dict:
    ate_cfg = info["ate_config"]
    task_type = info["task_type"]

    # OLS fit on the training data, in the original table scale.
    ols_state = build_ols_state(
        train_csv_path,
        treatment_name=ate_cfg["treatment"],
        outcome_name=ate_cfg["outcome"],
        confounder_names=ate_cfg["confounders"],
        categorical_cols=ate_cfg.get("categorical_confounders", []),
        treatment_binarize=ate_cfg.get("treatment_binarize"),
    )
    current_ate = ols_state["current_ate"]
    direction = float(np.sign(target_ate - current_ate))
    if direction == 0.0:
        raise ValueError(
            f"CURATE: target_ate ({target_ate}) exactly equals the original estimated "
            f"ATE ({current_ate}); there is no steering direction."
        )

    # q_D: 95th percentile of the positive signed influences of the training rows.
    train_delta = compute_raw_deltas(ols_state)
    train_signed_influence = direction * train_delta

    positive = train_signed_influence[train_signed_influence > 0]
    if len(positive) < 20:
        print(f"[curate] WARNING: only {len(positive)} train records have positive signed "
              f"influence (<20) -- falling back to q_D = Q95(|signed_influence|).")
        q_D = float(np.quantile(np.abs(train_signed_influence), 0.95))
    else:
        q_D = float(np.quantile(positive, 0.95))

    if not np.isfinite(q_D) or q_D < epsilon_q:
        raise RuntimeError(
            f"[curate] positive_quantile_scale q_D is non-finite or smaller than epsilon_q "
            f"({q_D!r}); refusing to continue with an arbitrary influence scale."
        )

    _, _, _, _, _, _, transformer = utils_train.preprocess(
        dataset_dir, task_type=task_type, inverse=True, return_transformer=True
    )
    torch_inv = validate_torch_inverse(transformer, device)

    col_order = resolve_curate_column_order(info, train_csv_path)

    n_train, design_dim = ols_state["Z"].shape
    cond_number = float(np.linalg.cond(ols_state["Z"].T @ ols_state["Z"]))

    print("[curate] ===== Real-data OLS =====")
    print(f"n_train={n_train} design_dim={design_dim} original_ate={current_ate:.6f} "
          f"target_ate={target_ate:.6f} direction={direction:+.1f} condition_number_ZTZ={cond_number:.6g}")

    def _pctl(arr, q):
        return float(np.quantile(arr, q)) if len(arr) else float("nan")

    d, s = train_delta, train_signed_influence
    print("[curate] ===== Train influence calibration =====")
    print(f"delta_min={d.min():.6g} delta_p01={_pctl(d,.01):.6g} delta_p05={_pctl(d,.05):.6g} "
          f"delta_median={np.median(d):.6g} delta_mean={d.mean():.6g} delta_p90={_pctl(d,.90):.6g} "
          f"delta_p95={_pctl(d,.95):.6g} delta_p99={_pctl(d,.99):.6g} delta_max={d.max():.6g}")
    print(f"signed_min={s.min():.6g} signed_p01={_pctl(s,.01):.6g} signed_p05={_pctl(s,.05):.6g} "
          f"signed_median={np.median(s):.6g} signed_mean={s.mean():.6g} signed_p90={_pctl(s,.90):.6g} "
          f"signed_p95={_pctl(s,.95):.6g} signed_p99={_pctl(s,.99):.6g} signed_max={s.max():.6g}")
    print(f"positive_count={len(positive)} positive_fraction={len(positive)/len(s):.6g} "
          f"positive_median={_pctl(positive,.5):.6g} positive_p90={_pctl(positive,.90):.6g} "
          f"positive_p95_qD={q_D:.6g} positive_p99={_pctl(positive,.99):.6g}")

    return {
        "ols_state": ols_state,
        "direction": direction,
        "train_delta": train_delta,
        "train_signed_influence": train_signed_influence,
        "positive_quantile_scale": q_D,
        "torch_inv": torch_inv,
        "col_order": col_order,
        "P_D": torch.tensor(ols_state["ZTZ_inv"], dtype=torch.float32, device=device),
        "beta_D": torch.tensor(ols_state["beta"], dtype=torch.float32, device=device),
        "train_statistics": {
            "n_train": n_train, "design_dim": design_dim,
            "original_ate": current_ate, "condition_number_ZTZ": cond_number,
        },
        "column_metadata": col_order,
    }


def build_curate_cate_state(dataset_dir: str, train_csv_path: str, info: dict,
                                device, epsilon_q: float = 1e-12) -> dict:
    ate_cfg = info["ate_config"]
    cate_cfg = info.get("cate_config")
    if cate_cfg is None:
        raise ValueError(
            "--cate requires 'cate_config' in info.json with condition_col and condition_mapping."
        )

    # The condition column is not a confounder of the per-group regressions.
    cate_confounders = [c for c in ate_cfg["confounders"] if c != cate_cfg["condition_col"]]
    cate_categorical_confounders = [c for c in ate_cfg.get("categorical_confounders", [])
                                     if c != cate_cfg["condition_col"]]
    if len(cate_confounders) != len(ate_cfg["confounders"]):
        print(f"[curate CATE] NOTE: condition_col '{cate_cfg['condition_col']}' is also a "
              f"confounder in ate_config -- dropping it from the per-group regressions "
              f"(CATE-only; constant within each group).")

    # One OLS fit per condition group.
    ols_0, ols_1, group_labels = build_ols_state_cate(
        train_csv_path,
        treatment_name=ate_cfg["treatment"],
        outcome_name=ate_cfg["outcome"],
        confounder_names=cate_confounders,
        categorical_cols=cate_categorical_confounders,
        condition_col=cate_cfg["condition_col"],
        condition_mapping=cate_cfg["condition_mapping"],
        treatment_binarize=ate_cfg.get("treatment_binarize"),
    )
    gap = ols_1["current_ate"] - ols_0["current_ate"]
    direction_0 = float(np.sign(gap))
    direction_1 = -direction_0
    if direction_0 == 0.0:
        raise ValueError(
            f"curate CATE: gap (ATE_1 - ATE_0 = {gap}) is exactly zero; no steering direction."
        )

    # q_D: each training row is scored with its own group's OLS fit and direction.
    train_delta = np.zeros(len(group_labels), dtype=np.float64)
    mask_0 = (group_labels == 0)
    mask_1 = (group_labels == 1)
    if mask_0.sum() > 0:
        train_delta[mask_0] = compute_raw_deltas(ols_0)
    if mask_1.sum() > 0:
        train_delta[mask_1] = compute_raw_deltas(ols_1)
    train_signed_influence = np.where(mask_1, train_delta * direction_1, train_delta * direction_0)

    positive = train_signed_influence[train_signed_influence > 0]
    if len(positive) < 20:
        print(f"[curate CATE] WARNING: only {len(positive)} train records have positive signed "
              f"influence (<20) -- falling back to q_D = Q95(|signed_influence|).")
        q_D = float(np.quantile(np.abs(train_signed_influence), 0.95))
    else:
        q_D = float(np.quantile(positive, 0.95))
    if not np.isfinite(q_D) or q_D < epsilon_q:
        raise RuntimeError(
            f"[curate CATE] positive_quantile_scale q_D is non-finite or smaller than epsilon_q "
            f"({q_D!r}); refusing to continue with an arbitrary influence scale."
        )

    _, _, _, _, _, _, transformer = utils_train.preprocess(
        dataset_dir, task_type=info["task_type"], inverse=True, return_transformer=True
    )
    torch_inv = validate_torch_inverse(transformer, device)

    # Same confounders as the per-group fits; `info` itself is not modified.
    info_for_col_order = dict(info)
    info_for_col_order["ate_config"] = dict(ate_cfg)
    info_for_col_order["ate_config"]["confounders"] = cate_confounders
    info_for_col_order["ate_config"]["categorical_confounders"] = cate_categorical_confounders
    col_order = resolve_curate_column_order(info_for_col_order, train_csv_path)
    cate_col_positions = get_cate_col_positions(info, train_csv_path=train_csv_path)

    n_train_0, design_dim = ols_0["Z"].shape
    n_train_1, _ = ols_1["Z"].shape

    print("[curate CATE] ===== Real-data OLS (per group) =====")
    print(f"n_group0={n_train_0} n_group1={n_train_1} design_dim={design_dim} "
          f"ATE_0={ols_0['current_ate']:.6f} ATE_1={ols_1['current_ate']:.6f} gap={gap:.6f} "
          f"direction_0={direction_0:+.1f} direction_1={direction_1:+.1f}")
    print("[curate CATE] ===== Train influence calibration =====")
    print(f"positive_count={len(positive)} positive_fraction={len(positive) / len(train_signed_influence):.6g} "
          f"positive_p95_qD={q_D:.6g}")

    return {
        "ols_0": ols_0, "ols_1": ols_1,
        "gap": gap, "direction_0": direction_0, "direction_1": direction_1,
        "train_delta": train_delta, "train_signed_influence": train_signed_influence,
        "positive_quantile_scale": q_D,
        "torch_inv": torch_inv,
        "col_order": col_order,
        "cate_col_positions": cate_col_positions,
        "P_D_0": torch.tensor(ols_0["ZTZ_inv"], dtype=torch.float32, device=device),
        "beta_D_0": torch.tensor(ols_0["beta"], dtype=torch.float32, device=device),
        "P_D_1": torch.tensor(ols_1["ZTZ_inv"], dtype=torch.float32, device=device),
        "beta_D_1": torch.tensor(ols_1["beta"], dtype=torch.float32, device=device),
        "train_statistics": {
            "n_group0": n_train_0, "n_group1": n_train_1, "design_dim": design_dim,
            "ate_0": ols_0["current_ate"], "ate_1": ols_1["current_ate"], "gap": gap,
        },
    }


def extract_curate_cate_group_probs(x_hat_cat, cate_col_positions: dict):
    """Softmax mass (p_0, p_1) of the two condition groups; a group may span several categories."""
    cond_logits = x_hat_cat[cate_col_positions["condition_cat_idx"]]
    cond_probs = torch.softmax(cond_logits, dim=-1)
    p_0 = cond_probs[:, cate_col_positions["group0_cat_indices"]].sum(dim=-1)
    p_1 = cond_probs[:, cate_col_positions["group1_cat_indices"]].sum(dim=-1)
    return p_0, p_1


def compute_curate_cate_delta(Z: torch.Tensor, Y: torch.Tensor,
                                  P_D_0: torch.Tensor, beta_D_0: torch.Tensor,
                                  P_D_1: torch.Tensor, beta_D_1: torch.Tensor,
                                  p_0: torch.Tensor, p_1: torch.Tensor,
                                  direction_0: float, direction_1: float) -> torch.Tensor:
    """Signed delta of each row under the OLS fit and direction of its more probable group."""
    delta_0 = compute_curate_delta(Z, Y, P_D_0, beta_D_0)
    delta_1 = compute_curate_delta(Z, Y, P_D_1, beta_D_1)
    is_group_1 = p_1 > p_0
    return torch.where(is_group_1, delta_1 * direction_1, delta_0 * direction_0)


def build_fixed_probe(train_z: torch.Tensor, P_mean: float, P_std: float, device,
                       probe_size: int = 4096, seed: int = 12345) -> dict:
    """Seeded batch, noise and sigma on which the training diagnostics are evaluated."""
    cpu_gen = torch.Generator().manual_seed(seed)
    n = min(probe_size, train_z.shape[0])
    idx = torch.randperm(train_z.shape[0], generator=cpu_gen)[:n]
    inputs = train_z[idx].clone().to(device)
    B = inputs.shape[0]
    rnd_normal = torch.randn(B, generator=cpu_gen).to(device)
    noise = torch.randn(inputs.shape, generator=cpu_gen).to(device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    return {"inputs": inputs, "noise": noise, "sigma": sigma, "B": B}


def evaluate_fixed_probe(model, probe: dict, curate_state: dict, pre_decoder,
                          sigma_data, z_mean_dev, num_tokens: int, token_dim: int, device) -> dict:
    with torch.no_grad():
        inputs, noise, sigma, B = probe["inputs"], probe["noise"], probe["sigma"], probe["B"]
        diff_weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data)**2
        D_yn = model.denoise_fn_D(inputs + noise * sigma.unsqueeze(1), sigma)
        per_sample = diff_weight.unsqueeze(1) * ((D_yn - inputs)**2)
        recon_loss = per_sample.mean()

        z_syn = D_yn * 2 + z_mean_dev
        x_hat_num, x_hat_cat = pre_decoder(z_syn.reshape(B, num_tokens, token_dim))
        Z_new, Y_new = extract_curate_features(
            x_hat_num, x_hat_cat, curate_state["col_order"], curate_state["torch_inv"], B, device,
        )
        delta = compute_curate_delta(Z_new, Y_new, curate_state["P_D"], curate_state["beta_D"])
        influence_result = compute_curate_influence_loss(
            delta, curate_state["direction"], curate_state["positive_quantile_scale"],
        )
        signed = influence_result["signed_influence"]
        normalized = influence_result["normalized_influence"]

        return {
            "fixed_probe_recon_loss": float(recon_loss.item()),
            "fixed_probe_signed_mean": float(signed.mean().item()),
            "fixed_probe_signed_p90": float(torch.quantile(signed, 0.90).item()),
            "fixed_probe_signed_p95": float(torch.quantile(signed, 0.95).item()),
            "fixed_probe_helpful_fraction": float((signed > 0).float().mean().item()),
            "fixed_probe_normalized_mean": float(normalized.mean().item()),
            "fixed_probe_bonus": float(influence_result["bonus"].item()),
        }


def evaluate_fixed_probe_cate(model, probe: dict, curate_cate_state: dict, pre_decoder,
                               sigma_data, z_mean_dev, num_tokens: int, token_dim: int, device) -> dict:
    """evaluate_fixed_probe for --cate runs."""
    with torch.no_grad():
        inputs, noise, sigma, B = probe["inputs"], probe["noise"], probe["sigma"], probe["B"]
        diff_weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data)**2
        D_yn = model.denoise_fn_D(inputs + noise * sigma.unsqueeze(1), sigma)
        per_sample = diff_weight.unsqueeze(1) * ((D_yn - inputs)**2)
        recon_loss = per_sample.mean()

        z_syn = D_yn * 2 + z_mean_dev
        x_hat_num, x_hat_cat = pre_decoder(z_syn.reshape(B, num_tokens, token_dim))
        Z_new, Y_new = extract_curate_features(
            x_hat_num, x_hat_cat, curate_cate_state["col_order"],
            curate_cate_state["torch_inv"], B, device,
        )
        p_0, p_1 = extract_curate_cate_group_probs(x_hat_cat, curate_cate_state["cate_col_positions"])
        delta = compute_curate_cate_delta(
            Z_new, Y_new,
            curate_cate_state["P_D_0"], curate_cate_state["beta_D_0"],
            curate_cate_state["P_D_1"], curate_cate_state["beta_D_1"],
            p_0, p_1,
            curate_cate_state["direction_0"], curate_cate_state["direction_1"],
        )
        influence_result = compute_curate_influence_loss(
            delta, 1.0, curate_cate_state["positive_quantile_scale"],
        )
        signed = influence_result["signed_influence"]
        normalized = influence_result["normalized_influence"]

        return {
            "fixed_probe_recon_loss": float(recon_loss.item()),
            "fixed_probe_signed_mean": float(signed.mean().item()),
            "fixed_probe_signed_p90": float(torch.quantile(signed, 0.90).item()),
            "fixed_probe_signed_p95": float(torch.quantile(signed, 0.95).item()),
            "fixed_probe_helpful_fraction": float((signed > 0).float().mean().item()),
            "fixed_probe_normalized_mean": float(normalized.mean().item()),
            "fixed_probe_bonus": float(influence_result["bonus"].item()),
        }
