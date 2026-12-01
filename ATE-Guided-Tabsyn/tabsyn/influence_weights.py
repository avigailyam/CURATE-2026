# Part of CURATE; added to the TabSyn code base.
"""OLS fits on the training data, closed-form (Sherman-Morrison) per-row ATE influence, and the
positions of the ATE and CATE columns in the VAE decoder output. Used by curate.py."""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


def encoder_categories(train_csv_path: str, cat_train_pos: int) -> list:
    """Categories of a column of X_cat_train.npy, as stripped strings, in the order of the VAE's encoder."""
    X_cat = np.load(os.path.join(os.path.dirname(train_csv_path), "X_cat_train.npy"), allow_pickle=True)
    return [str(c).strip() for c in OrdinalEncoder().fit(X_cat[:, [cat_train_pos]]).categories_[0]]


def _apply_binarize_map(series: pd.Series, binarize_map: dict) -> np.ndarray:
    """Map values to 0/1 with a dict such as {"Married-civ-spouse": 1, "else": 0}."""
    default = binarize_map.get("else")
    vals = series.str.strip() if series.dtype == object else series.astype(str)
    result = np.empty(len(vals), dtype=np.float64)
    for i, v in enumerate(vals):
        if v in binarize_map:
            result[i] = float(binarize_map[v])
        elif default is not None:
            result[i] = float(default)
        else:
            raise ValueError(
                f"Value '{v}' not in treatment_binarize map and no 'else' default. "
                f"Map keys: {list(binarize_map.keys())}"
            )
    return result

def _binary_encode(series: pd.Series, positive_value=None) -> np.ndarray:
    """Encode a two-valued column as 0/1 (positive_value -> 1, otherwise by sorted order)."""
    vals = series.str.strip() if series.dtype == object else series.astype(str)
    unique = sorted(vals.unique(), key=str)
    assert len(unique) == 2, f"Expected binary column, got {unique}"
    if positive_value is not None:
        pv = str(positive_value).strip()
        mapping = {v: (1.0 if v == pv else 0.0) for v in unique}
    else:
        mapping = {v: float(i) for i, v in enumerate(unique)}
    return vals.map(mapping).values.astype(np.float64)

def _build_design_matrix(df, treatment_name, confounder_names, categorical_cols,
                          treatment_positive_value=None, treatment_binarize=None):
    t_col = df[treatment_name]
    if treatment_binarize is not None:
        T_vec = _apply_binarize_map(t_col, treatment_binarize)
    elif t_col.dtype == object or hasattr(t_col, "cat"):
        T_vec = _binary_encode(t_col, treatment_positive_value)
    else:
        T_vec = t_col.values.astype(np.float64)

    blocks = []
    for c in confounder_names:
        col = df[c]
        if c in categorical_cols:
            stripped = col.str.strip() if col.dtype == object else col
            dummies = pd.get_dummies(stripped, prefix=c, drop_first=False).values.astype(np.float64)
            blocks.append(dummies)
        else:
            blocks.append(col.values.astype(np.float64).reshape(-1, 1))

    ones = np.ones((len(df), 1))
    parts = [ones, T_vec.reshape(-1, 1)] + blocks
    return np.hstack(parts), T_vec

def _encode_outcome(series: pd.Series, positive_value=None) -> np.ndarray:
    if series.dtype == object or hasattr(series, "cat"):
        return _binary_encode(series, positive_value)
    return series.values.astype(np.float64)

def build_ols_state(train_csv_path, treatment_name, outcome_name,
                    confounder_names, categorical_cols,
                    treatment_positive_value=None, treatment_binarize=None,
                    outcome_positive_value=None):
    """OLS fit (pseudoinverse) on the CSV: design matrix Z, outcome Y, pinv(Z'Z), beta and the ATE."""
    df = pd.read_csv(train_csv_path)
    Z, _ = _build_design_matrix(df, treatment_name, confounder_names,
                                 categorical_cols, treatment_positive_value,
                                 treatment_binarize=treatment_binarize)
    Y = _encode_outcome(df[outcome_name], outcome_positive_value)

    ZTZ_inv = np.linalg.pinv(Z.T @ Z)
    ZTY = Z.T @ Y.reshape(-1, 1)
    beta = ZTZ_inv @ ZTY
    current_ate = float(beta[1])

    print(f"[OLS] ATE on D = {current_ate:.6f}")
    return {"Z": Z, "Y": Y, "ZTZ_inv": ZTZ_inv, "beta": beta, "current_ate": current_ate}

def get_cate_col_positions(info: dict, train_csv_path: str = None) -> dict:
    """Position of the CATE condition column (decoder output, X_cat_train) and each group's categories."""
    cate_cfg = info["cate_config"]
    column_names = info["column_names"]
    cat_col_idx = info.get("cat_col_idx", [])
    target_col_idx = info["target_col_idx"]
    task_type = info.get("task_type", "binclass")
    cat_offset = len(target_col_idx) if task_type != "regression" else 0

    condition_col = cate_cfg["condition_col"]
    condition_mapping = cate_cfg["condition_mapping"]
    colidx = column_names.index(condition_col)

    if colidx not in cat_col_idx:
        raise ValueError(f"CATE condition column '{condition_col}' must be categorical")

    cat_pos = cat_col_idx.index(colidx)
    condition_cat_idx = cat_offset + cat_pos   # index in x_hat_cat (decoder output)
    condition_cat_train_pos = cat_pos           # index in X_cat_train.npy

    # A group may span several categories (through the "else" entry of condition_mapping).
    group0_cat_indices, group1_cat_indices = [], []
    if train_csv_path is not None:
        cats_sorted = encoder_categories(train_csv_path, cat_pos)
        else_val = condition_mapping.get("else")
        for idx, cat in enumerate(cats_sorted):
            val = condition_mapping.get(cat, else_val)
            if val == 0:
                group0_cat_indices.append(idx)
            elif val == 1:
                group1_cat_indices.append(idx)
        print(f"[CATE] condition cats (sorted): {cats_sorted}")
        print(f"[CATE] group0_cat_indices={group0_cat_indices}, group1_cat_indices={group1_cat_indices}")

    return {
        "condition_col": condition_col,
        "condition_mapping": condition_mapping,
        "condition_cat_idx": condition_cat_idx,
        "condition_cat_train_pos": condition_cat_train_pos,
        "group0_cat_indices": group0_cat_indices,
        "group1_cat_indices": group1_cat_indices,
    }

def build_ols_state_cate(train_csv_path, treatment_name, outcome_name,
                          confounder_names, categorical_cols,
                          condition_col, condition_mapping,
                          treatment_binarize=None, outcome_positive_value=None):
    """One OLS fit per condition group; returns (ols_0, ols_1, group label 0/1 of each row)."""
    df = pd.read_csv(train_csv_path)
    raw_condition = df[condition_col].str.strip()
    else_val = condition_mapping.get("else")
    if else_val is not None:
        groups = raw_condition.apply(lambda v: condition_mapping.get(v, else_val))
    else:
        groups = raw_condition.map(condition_mapping)
    group_labels = groups.values.astype(int)

    df_0 = df[groups == 0].reset_index(drop=True)
    df_1 = df[groups == 1].reset_index(drop=True)

    def _build_state(sub_df, label):
        Z, _ = _build_design_matrix(sub_df, treatment_name, confounder_names,
                                     categorical_cols, treatment_binarize=treatment_binarize)
        Y = _encode_outcome(sub_df[outcome_name], outcome_positive_value)
        ZTZ_inv = np.linalg.pinv(Z.T @ Z)
        beta = ZTZ_inv @ Z.T @ Y
        ate = float(beta[1])
        print(f"[CATE-OLS] ATE_{label} (n={len(sub_df)}): {ate:.6f}")
        return {"Z": Z, "Y": Y, "ZTZ_inv": ZTZ_inv, "beta": beta, "current_ate": ate}

    ols_0 = _build_state(df_0, 0)
    ols_1 = _build_state(df_1, 1)
    gap = ols_1["current_ate"] - ols_0["current_ate"]
    print(f"[CATE-OLS] gap = ATE_1 - ATE_0 = {gap:.6f}")
    return ols_0, ols_1, group_labels

def get_ate_col_positions(info: dict, train_csv_path: str = None) -> dict:
    """Positions of the ATE columns in the decoder output and in the X_num / X_cat training arrays."""
    ate_cfg = info["ate_config"]
    column_names = info["column_names"]
    num_col_idx = info["num_col_idx"]
    cat_col_idx = info.get("cat_col_idx", [])
    target_col_idx = info["target_col_idx"]
    task_type = info.get("task_type", "binclass")

    num_offset = len(target_col_idx) if task_type == "regression" else 0
    cat_offset = len(target_col_idx) if task_type != "regression" else 0

    name_to_colidx = {name: i for i, name in enumerate(column_names)}

    def _resolve(colidx, role):
        """Return (num_pos, cat_idx, num_train_pos, cat_train_pos) for a column."""
        if colidx in num_col_idx:
            i = num_col_idx.index(colidx)
            return num_offset + i, None, i, None
        if colidx in cat_col_idx:
            i = cat_col_idx.index(colidx)
            return None, cat_offset + i, None, i
        if colidx in target_col_idx:
            i = target_col_idx.index(colidx)
            if task_type == "regression":
                return i, None, None, None   # target at front of x_hat_num; not in train arrays
            else:
                return None, i, None, None   # target at front of x_hat_cat; not in train arrays
        raise ValueError(f"{role} col {colidx} not found in num/cat/target columns")

    t_colidx = name_to_colidx[ate_cfg["treatment"]]
    o_colidx = name_to_colidx[ate_cfg["outcome"]]

    t_num, t_cat, t_num_tr, t_cat_tr = _resolve(t_colidx, "Treatment")
    o_num, o_cat, _, _ = _resolve(o_colidx, "Outcome")

    c_num_pos, c_cat_pos, c_num_tr, c_cat_tr = [], [], [], []
    for cname in ate_cfg.get("confounders", []):
        cidx = name_to_colidx[cname]
        n, c, nt, ct = _resolve(cidx, f"Confounder '{cname}'")
        if n is not None:
            c_num_pos.append(n); c_num_tr.append(nt)
        else:
            c_cat_pos.append(c); c_cat_tr.append(ct)

    # treatment_binarize: indices of the sorted categories mapped to 1 and to 0.
    treatment_binarize = ate_cfg.get("treatment_binarize")
    treatment_binarize_1_cat_idxs = None
    treatment_binarize_0_cat_idxs = None
    if treatment_binarize and t_cat is not None:
        if train_csv_path is not None:
            if t_cat_tr is not None:
                cats_sorted = encoder_categories(train_csv_path, t_cat_tr)
            else:
                df_tmp = pd.read_csv(train_csv_path)
                cats_sorted = sorted(df_tmp[ate_cfg["treatment"]].astype(str).str.strip().unique())
        else:
            cats_sorted = None

        if cats_sorted is not None:
            default = treatment_binarize.get("else")
            ones, zeros = [], []
            for idx_c, cat in enumerate(cats_sorted):
                val = treatment_binarize.get(cat, default)
                if val is None:
                    raise ValueError(
                        f"treatment_binarize: category '{cat}' has no mapping and no 'else' key."
                    )
                if int(val) == 1:
                    ones.append(idx_c)
                else:
                    zeros.append(idx_c)
            treatment_binarize_1_cat_idxs = ones
            treatment_binarize_0_cat_idxs = zeros
            print(f"[ATE] treatment_binarize: cats={cats_sorted}")
            print(f"[ATE] treatment_binarize: indices mapped to 1: {ones}, to 0: {zeros}")

    return {
        # decoder output (x_hat_num / x_hat_cat)
        "treatment_num_pos":      t_num,
        "treatment_cat_idx":      t_cat,
        "outcome_num_pos":        o_num,
        "outcome_cat_idx":        o_cat,
        "confounder_num_pos":     c_num_pos,
        "confounder_cat_pos":     c_cat_pos,
        # X_num_train / X_cat_train
        "treatment_num_train_pos":  t_num_tr,
        "treatment_cat_train_pos":  t_cat_tr,
        "confounder_num_train_pos": c_num_tr,
        "confounder_cat_train_pos": c_cat_tr,
        # None without treatment_binarize
        "treatment_binarize":           treatment_binarize,
        "treatment_binarize_1_cat_idxs": treatment_binarize_1_cat_idxs,
        "treatment_binarize_0_cat_idxs": treatment_binarize_0_cat_idxs,
    }

def compute_raw_deltas(ols_state: dict) -> np.ndarray:
    """Sherman-Morrison ATE change from inserting a copy of each row of the fit."""
    Z, Y, ZTZ_inv, beta = ols_state["Z"], ols_state["Y"], ols_state["ZTZ_inv"], ols_state["beta"]
    H = ZTZ_inv @ Z.T
    h_treat = H[1, :]
    S = (Z * H.T).sum(axis=1)
    Y_hat = (Z @ beta).ravel()
    return h_treat * (Y - Y_hat) / (1.0 + S)   # (N,)
