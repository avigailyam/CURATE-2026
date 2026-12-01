"""CURATE tuple selection (paper Sections 4.2-4.4): inserts candidate tuples until the OLS ATE
is within epsilon of target_ate. The procedure is chosen once from the pool size: greedy
re-ranking in batches of greedy_batch_size below clustering_threshold (500,000 candidates),
K-means clustering of the top_n_absolute highest-influence candidates at or above it. A run stops
when the target is reached, the budget is used up, or no remaining candidate moves the estimate
toward the target. With cate=True the same procedure closes the CATE gap between two groups.

CURATEConfig       parameters of a run
CURATE             the algorithm: CURATE(config).run() returns a result
CURATEResult       result of an ATE run
CURATECATEResult   result of a CATE run
"""

from __future__ import annotations

import json
import math
import os
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from .ate     import LinearATEModel, LinearCATEModel
from .cluster import ClusterIndex


def _load_and_encode(
    path: str,
    confounders: list[str],
    treatment: str,
    outcome: str,
    categorical_cols: list[str],
    treatment_mapping: dict | None,
    reference_columns: list[str] | None = None,
    outcome_mapping: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Return (X, T, Y, raw rows) of a CSV: rows missing a used value (or ' ?') are dropped, X is
    one-hot encoded and, when reference_columns is given, aligned to it (missing columns = 0).
    """
    cols_needed = confounders + [treatment, outcome]
    df = pd.read_csv(path).replace(' ?', np.nan).dropna(subset=cols_needed).reset_index(drop=True)

    X = df[confounders].copy()
    T = df[treatment].copy()

    if outcome_mapping is not None:
        else_val = outcome_mapping.get("else")
        raw_Y = df[outcome].astype(str).str.strip()
        Y = raw_Y.apply(
            lambda v: outcome_mapping.get(v, else_val if else_val is not None else np.nan)
        )
        Y = pd.to_numeric(Y, errors='coerce')
    else:
        Y = pd.to_numeric(df[outcome].copy(), errors='coerce')

    if treatment_mapping:
        else_val = treatment_mapping.get("else")
        raw_T = T.astype(str).str.strip().str.upper()
        if else_val is not None:
            T = raw_T.apply(lambda v: treatment_mapping.get(v, else_val))
        else:
            T = raw_T.map(treatment_mapping)
    T = pd.to_numeric(T, errors='coerce').astype(float)

    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=False).astype(float)

    if reference_columns is not None:
        for col in reference_columns:
            if col not in X.columns:
                X[col] = 0.0
        X = X[reference_columns]

    return X, T, Y, df


def load_dataset_config(repo_root: str, name: str) -> dict:
    """CURATEConfig data fields of a dataset, from datasets/<name>/info.json (ate_config).

    ori_path is datasets/compas/train.csv for COMPAS and datasets/<name>/<name>.csv otherwise, or
    datasets/<name>/train.csv when that file does not exist. Treatment keys are upper-cased, as
    _load_and_encode upper-cases the treatment values.
    """
    info_path = os.path.join(repo_root, 'datasets', name, 'info.json')
    with open(info_path) as f:
        info = json.load(f)
    ate_cfg = info['ate_config']

    treatment_binarize = ate_cfg.get('treatment_binarize')
    treatment_mapping = None
    if treatment_binarize:
        treatment_mapping = {
            (k if k.lower() == 'else' else k.upper()): v
            for k, v in treatment_binarize.items()
        }

    if name == 'compas':
        ori_path = os.path.join(repo_root, 'datasets', 'compas', 'train.csv')
    else:
        full_csv = os.path.join(repo_root, 'datasets', name, f'{name}.csv')
        if os.path.isfile(full_csv):
            ori_path = full_csv
        else:
            ori_path = os.path.join(repo_root, 'datasets', name, 'train.csv')

    return dict(
        ori_path          = ori_path,
        treatment         = ate_cfg['treatment'],
        outcome           = ate_cfg['outcome'],
        confounders       = ate_cfg['confounders'],
        categorical_cols  = ate_cfg.get('categorical_confounders', []),
        treatment_mapping = treatment_mapping,
        outcome_mapping   = ate_cfg.get('outcome_mapping'),
    )


def _resolve_cluster_cols(
    original_cols: list[str],
    categorical_cols: list[str],
    encoded_columns: list[str],
) -> list[str]:
    """One-hot column names of cluster_cols (a categorical column gives all its dummies)."""
    result: list[str] = []
    for col in original_cols:
        if col in categorical_cols:
            prefix = f"{col}_"
            result.extend(c for c in encoded_columns if c.startswith(prefix))
        elif col in encoded_columns:
            result.append(col)
    return result


def _apply_condition_mapping(series: pd.Series, mapping: dict) -> pd.Series:
    """Map the stripped values to 0/1 with mapping (its "else" key covers unlisted values)."""
    else_val = mapping.get("else")

    def _map(v):
        key = str(v).strip()
        if key in mapping:
            return int(mapping[key])
        if else_val is not None:
            return int(else_val)
        raise ValueError(
            f"Value '{key}' not found in condition_mapping and no 'else' fallback provided."
        )

    return series.astype(str).str.strip().apply(_map)


@dataclass
class CURATEResult:
    """Result of an ATE run (target_ate is the resolved target).

    iteration_log has one row per selected tuple: candidate_index, phase ('greedy' or
    'clustering_phase'), iteration, action, ate_after and, for the clustering procedure, cluster_id.
    changed_records holds the selected rows with these columns except candidate_index; dataset_after
    is the data after the change.
    """
    original_ate:    float
    final_ate:       float
    target_ate:      float
    n_selected:      int
    mode:            str
    iteration_log:   pd.DataFrame
    dataset_after:   pd.DataFrame
    changed_records: pd.DataFrame
    config:          CURATEConfig

    @property
    def ate_delta(self) -> float:
        return self.final_ate - self.original_ate

    def summary(self) -> str:
        lines = [
            "=== CURATE Result ===",
            f"Mode:           {self.mode}",
            f"Original ATE:   {self.original_ate:.6f}",
            f"Target ATE:     {self.target_ate:.6f} +- {self.config.epsilon}",
            f"Final ATE:      {self.final_ate:.6f}",
            f"ATE delta:      {self.ate_delta:+.6f}",
            f"Rows {'added' if self.mode == 'add' else 'removed'}:     {self.n_selected}",
        ]
        return '\n'.join(lines)

    def save(self):
        """Write changed_records and dataset_after to output_dir as <output_prefix>_<name>.csv."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        p = os.path.join(self.config.output_dir, self.config.output_prefix)
        self.changed_records.to_csv(f"{p}_changed_records.csv", index=False)
        self.dataset_after.to_csv(f"{p}_dataset_after.csv", index=False)
        print(f"Saved: {p}_changed_records.csv")
        print(f"Saved: {p}_dataset_after.csv")


@dataclass
class CURATECATEResult:
    """Result of a CATE run: gap = ATE_1 - ATE_0 and the two group ATEs, before and after.

    The log columns are those of CURATEResult, with gap_after, ate_0_after and ate_1_after in
    place of ate_after.
    """
    original_gap:    float
    final_gap:       float
    target_gap:      float
    original_ate_0:  float
    original_ate_1:  float
    final_ate_0:     float
    final_ate_1:     float
    n_selected:      int
    mode:            str
    iteration_log:   pd.DataFrame
    dataset_after:   pd.DataFrame
    changed_records: pd.DataFrame
    config:          CURATEConfig

    @property
    def gap_delta(self) -> float:
        return self.final_gap - self.original_gap

    def summary(self) -> str:
        lines = [
            "=== CURATE CATE Result ===",
            f"Mode:             {self.mode}",
            f"Original ATE_0:   {self.original_ate_0:.6f}",
            f"Original ATE_1:   {self.original_ate_1:.6f}",
            f"Original gap:     {self.original_gap:.6f}",
            f"Target gap:       {self.target_gap:.6f} +- {self.config.epsilon}",
            f"Final ATE_0:      {self.final_ate_0:.6f}",
            f"Final ATE_1:      {self.final_ate_1:.6f}",
            f"Final gap:        {self.final_gap:.6f}",
            f"Gap delta:        {self.gap_delta:+.6f}",
            f"Rows {'added' if self.mode == 'add' else 'removed'}:       {self.n_selected}",
        ]
        return '\n'.join(lines)

    def save(self):
        """Write changed_records and dataset_after to output_dir as <output_prefix>_<name>.csv."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        p = os.path.join(self.config.output_dir, self.config.output_prefix)
        self.changed_records.to_csv(f"{p}_changed_records.csv", index=False)
        self.dataset_after.to_csv(f"{p}_dataset_after.csv", index=False)
        print(f"Saved: {p}_changed_records.csv")
        print(f"Saved: {p}_dataset_after.csv")


@dataclass
class CURATEConfig:
    """Parameters of a CURATE run; load_dataset_config() returns the data fields of a dataset."""

    # Data. treatment_mapping / outcome_mapping send raw values to numbers ("else": all other
    # values; treatment values are upper-cased first). syn_path is the candidate pool.
    ori_path:           str
    treatment:          str
    outcome:            str
    confounders:        list[str]
    categorical_cols:   list[str]        = field(default_factory=list)
    treatment_mapping:  dict | None      = None
    outcome_mapping:    dict | None      = None
    syn_path:           str | None       = None

    # mode 'add' inserts rows of syn_path, 'remove' deletes rows of ori_path; approx=True uses
    # first-order (Neumann) updates instead of the exact (Woodbury) ones.
    mode:               str              = 'add'
    approx:             bool             = False

    # Target: target_ate, or the original ATE * (1 + target_ate_pct); reached within epsilon.
    target_ate:         float | None     = None
    target_ate_pct:     float | None     = None
    epsilon:            float            = 0.003

    # Budget: at most max_change rows, or max_change_pct of the original rows (None: no budget).
    max_change:         int | None       = None
    max_change_pct:     float | None     = None

    # Pools with at least clustering_threshold candidates (rows of syn_path, or of ori_path in
    # mode 'remove') use the clustering procedure, smaller ones greedy re-ranking
    # (None: always greedy, 0: always clustering).
    clustering_threshold: int | None     = 500_000

    # Greedy: insertions between two re-rankings (tau in the paper).
    greedy_batch_size:  int | None       = None

    # Default of greedy_batch_size, target_cluster_size and influence_recalc_interval when None.
    default_granularity: int             = 20

    # Clustering: n_clusters defaults to max(sqrt(n_top), n_top // target_cluster_size), n_top
    # being the hot-zone size; a cluster is scored by its n_cluster_samples points closest to the
    # centroid (default: cluster_sample_pct of its size); clusters are rescored every
    # influence_recalc_interval iterations. Features: cluster_cols (default: all confounders), T,
    # and Y when include_outcome is set.
    include_outcome:           bool             = True
    n_clusters:                int | None       = None
    target_cluster_size:       int | None       = None
    random_seed:               int              = 42
    n_init:                    int              = 10
    n_cluster_samples:         int | None       = None
    cluster_sample_pct:        float            = 0.10
    cluster_cols:              list[str] | None = None
    influence_recalc_interval: int | None       = None

    top_n_absolute:     int | None       = 1500   # hot-zone size (N_clustering in the paper)

    # CATE: steer gap = ATE_1 - ATE_0 toward target_gap; condition_mapping sends the values of
    # condition_col to group 0 or 1 ("else": all other values).
    cate:               bool             = False
    condition_col:      str | None       = None
    condition_mapping:  dict | None      = None
    target_gap:         float            = 0.0

    output_dir:         str              = 'output'
    output_prefix:      str              = 'curate'

    def __post_init__(self):
        if self.target_cluster_size is None:
            self.target_cluster_size = self.default_granularity
        if self.influence_recalc_interval is None:
            self.influence_recalc_interval = self.default_granularity
        if self.greedy_batch_size is None:
            self.greedy_batch_size = self.default_granularity
        if self.clustering_threshold is not None and self.clustering_threshold < 0:
            raise ValueError("clustering_threshold must be >= 0 or None.")
        if self.cate:
            if self.condition_col is None or self.condition_mapping is None:
                raise ValueError("cate=True requires condition_col and condition_mapping.")
        else:
            if self.target_ate is None and self.target_ate_pct is None:
                raise ValueError("Set either target_ate or target_ate_pct.")
            if self.target_ate is not None and self.target_ate_pct is not None:
                raise ValueError("Set only one of target_ate / target_ate_pct, not both.")
        if self.mode == 'add' and self.syn_path is None:
            raise ValueError("mode='add' requires syn_path.")
        if self.mode not in ('add', 'remove'):
            raise ValueError(f"mode must be 'add' or 'remove', got '{self.mode}'.")
        if self.max_change is not None and self.max_change_pct is not None:
            raise ValueError("Set only one of max_change / max_change_pct, not both.")


class CURATE:
    """CURATE(config).run() returns a CURATEResult (a CURATECATEResult when config.cate is set)."""

    def __init__(self, config: CURATEConfig):
        self.config = config
        self._result = None
        cfg = config

        self._X_ori, self._T_ori, self._Y_ori, self._raw_ori = _load_and_encode(
            cfg.ori_path, cfg.confounders, cfg.treatment, cfg.outcome,
            cfg.categorical_cols, cfg.treatment_mapping,
            outcome_mapping=cfg.outcome_mapping,
        )
        self._feature_cols = list(self._X_ori.columns)

        if cfg.mode == 'add':
            self._X_cand, self._T_cand, self._Y_cand, self._raw_cand = _load_and_encode(
                cfg.syn_path, cfg.confounders, cfg.treatment, cfg.outcome,
                cfg.categorical_cols, cfg.treatment_mapping,
                reference_columns=self._feature_cols,
                outcome_mapping=cfg.outcome_mapping,
            )
        else:
            self._X_cand   = self._X_ori
            self._T_cand   = self._T_ori
            self._Y_cand   = self._Y_ori
            self._raw_cand = self._raw_ori

        self._model = LinearATEModel(
            self._X_ori, self._T_ori, self._Y_ori,
            X_cand = self._X_cand if cfg.mode == 'add' else None,
            T_cand = self._T_cand if cfg.mode == 'add' else None,
            Y_cand = self._Y_cand if cfg.mode == 'add' else None,
        )

        self._cate_model = None
        if cfg.cate:
            ori_grp  = _apply_condition_mapping(self._raw_ori[cfg.condition_col],  cfg.condition_mapping)
            cand_grp = _apply_condition_mapping(self._raw_cand[cfg.condition_col], cfg.condition_mapping)

            orig_group_mask = ori_grp.values.astype(int)
            cand_group_mask = cand_grp.values.astype(int)

            mask_0_ori = ori_grp == 0
            mask_1_ori = ori_grp == 1
            X_0_ori = self._X_ori[mask_0_ori].reset_index(drop=True)
            T_0_ori = self._T_ori[mask_0_ori].reset_index(drop=True)
            Y_0_ori = self._Y_ori[mask_0_ori].reset_index(drop=True)
            X_1_ori = self._X_ori[mask_1_ori].reset_index(drop=True)
            T_1_ori = self._T_ori[mask_1_ori].reset_index(drop=True)
            Y_1_ori = self._Y_ori[mask_1_ori].reset_index(drop=True)

            if cfg.mode == 'add':
                mask_0_cand = cand_grp == 0
                mask_1_cand = cand_grp == 1
                X_0_cand = self._X_cand[mask_0_cand].reset_index(drop=True)
                T_0_cand = self._T_cand[mask_0_cand].reset_index(drop=True)
                Y_0_cand = self._Y_cand[mask_0_cand].reset_index(drop=True)
                X_1_cand = self._X_cand[mask_1_cand].reset_index(drop=True)
                T_1_cand = self._T_cand[mask_1_cand].reset_index(drop=True)
                Y_1_cand = self._Y_cand[mask_1_cand].reset_index(drop=True)
            else:
                X_0_cand = T_0_cand = Y_0_cand = None
                X_1_cand = T_1_cand = Y_1_cand = None

            self._cate_model = LinearCATEModel(
                X_0_ori, T_0_ori, Y_0_ori,
                X_1_ori, T_1_ori, Y_1_ori,
                X_0_cand, T_0_cand, Y_0_cand,
                X_1_cand, T_1_cand, Y_1_cand,
                cand_group_mask = cand_group_mask,
                orig_group_mask = orig_group_mask if cfg.mode == 'remove' else None,
            )

        self._cluster_feature_cols = (
            _resolve_cluster_cols(cfg.cluster_cols, cfg.categorical_cols, self._feature_cols)
            if cfg.cluster_cols else None
        )

    def run(self) -> 'CURATEResult | CURATECATEResult':
        if self._result is None:
            self._result = self._run()
        return self._result

    def _run(self) -> 'CURATEResult | CURATECATEResult':
        if self.config.cate:
            return self._run_cate()

        cfg          = self.config
        original_ate = self._model.ate
        n_cand       = len(self._X_cand)

        if cfg.target_ate is not None:
            target_ate = cfg.target_ate
        else:
            target_ate = original_ate * (1 + cfg.target_ate_pct)

        if cfg.max_change is not None:
            cap = cfg.max_change
        elif cfg.max_change_pct is not None:
            cap = max(1, int(len(self._X_ori) * cfg.max_change_pct))
        else:
            cap = n_cand

        x           = abs(target_ate - original_ate)   # initial gap
        available   = set(range(n_cand))
        current_ate = original_ate
        log_rows: list[dict] = []
        procedure   = self._procedure(n_cand)

        print(f"[CURATE] mode={cfg.mode} | original_ate={original_ate:.6f} "
              f"| target={target_ate:.6f} +- {cfg.epsilon} | initial_gap={x:.6f} "
              f"| pool={n_cand} -> {procedure} "
              f"(clustering_threshold={cfg.clustering_threshold})")

        if x == 0 or abs(current_ate - target_ate) <= cfg.epsilon:
            return self._build_result(log_rows, original_ate, current_ate, target_ate)

        if procedure == 'clustering':
            self._run_clustering_phase(available, target_ate, current_ate, cap, log_rows)
        else:
            self._run_greedy(available, target_ate, current_ate, cap, log_rows)

        current_ate = self._model.ate
        print(f"[CURATE] done ({procedure}) | {len(log_rows)} rows "
              f"{'added' if cfg.mode == 'add' else 'removed'} | final_ate={current_ate:.6f}")
        return self._build_result(log_rows, original_ate, current_ate, target_ate)

    def _procedure(self, n_cand: int) -> str:
        """'clustering' if the pool has at least clustering_threshold candidates, else 'greedy'."""
        thr = self.config.clustering_threshold
        return 'clustering' if (thr is not None and n_cand >= thr) else 'greedy'

    def _run_greedy(
        self, available: set, target_ate: float, current_ate: float,
        cap: int, log_rows: list[dict],
    ) -> None:
        """Greedy: insert by signed influence and re-rank every greedy_batch_size insertions."""
        cfg = self.config

        while available and len(log_rows) < cap:
            if abs(current_ate - target_ate) <= cfg.epsilon:
                break

            desired_dir = 1 if target_ate > current_ate else -1
            avail_arr   = np.array(sorted(available), dtype=np.intp)
            influences  = self._model.influence_vec(avail_arr, cfg.mode, cfg.approx) * desired_dir
            order       = np.argsort(-influences)
            batch       = order[influences[order] > 0][:cfg.greedy_batch_size]
            if len(batch) == 0:
                break   # no remaining candidate moves the ATE toward the target

            for best_local in batch:
                if not available or len(log_rows) >= cap:
                    break
                best_idx = int(avail_arr[best_local])
                available.discard(best_idx)
                current_ate = self._model.apply([best_idx], cfg.mode, cfg.approx)

                n_total = len(log_rows) + 1
                log_rows.append({
                    'candidate_index': best_idx,
                    'phase':           'greedy',
                    'iteration':       n_total,
                    'action':          cfg.mode,
                    'ate_after':       current_ate,
                })

                if n_total <= 5 or n_total % 50 == 0:
                    print(f"  [greedy] iter {n_total:4d}: idx={best_idx} "
                          f"| ATE={current_ate:.6f}")

                if abs(current_ate - target_ate) <= cfg.epsilon:
                    return

    # run() for cate=True: the same procedures on the gap ATE_1 - ATE_0.

    def _run_cate(self) -> CURATECATEResult:
        cfg            = self.config
        cate_model     = self._cate_model
        original_gap   = cate_model.gap
        original_ate_0 = cate_model.ate_0
        original_ate_1 = cate_model.ate_1
        target_gap     = cfg.target_gap
        n_cand         = len(self._X_cand)

        if cfg.max_change is not None:
            cap = cfg.max_change
        elif cfg.max_change_pct is not None:
            cap = max(1, int(len(self._X_ori) * cfg.max_change_pct))
        else:
            cap = n_cand

        x           = abs(target_gap - original_gap)   # initial gap-to-target
        available   = set(range(n_cand))
        current_gap = original_gap
        log_rows: list[dict] = []
        procedure   = self._procedure(n_cand)

        print(f"[CURATE-CATE] mode={cfg.mode} | ATE_0={cate_model.ate_0:.6f} "
              f"| ATE_1={cate_model.ate_1:.6f} | gap={original_gap:.6f} "
              f"| target_gap={target_gap:.6f} +- {cfg.epsilon} | initial_gap={x:.6f} "
              f"| pool={n_cand} -> {procedure} "
              f"(clustering_threshold={cfg.clustering_threshold})")

        if x == 0 or abs(current_gap - target_gap) <= cfg.epsilon:
            return self._build_cate_result(
                log_rows, original_gap, current_gap, target_gap,
                original_ate_0, original_ate_1,
            )

        if procedure == 'clustering':
            self._run_clustering_phase_cate(available, target_gap, current_gap, cap, log_rows)
        else:
            self._run_greedy_cate(available, target_gap, current_gap, cap, log_rows)

        current_gap = cate_model.gap
        print(f"[CURATE-CATE] done ({procedure}) | {len(log_rows)} rows "
              f"{'added' if cfg.mode == 'add' else 'removed'} "
              f"| final_gap={current_gap:.6f} (ATE_0={cate_model.ate_0:.6f}, "
              f"ATE_1={cate_model.ate_1:.6f})")
        return self._build_cate_result(
            log_rows, original_gap, current_gap, target_gap,
            original_ate_0, original_ate_1,
        )

    def _run_greedy_cate(
        self, available: set, target_gap: float, current_gap: float,
        cap: int, log_rows: list[dict],
    ) -> None:
        """_run_greedy for the CATE gap."""
        cfg        = self.config
        cate_model = self._cate_model

        while available and len(log_rows) < cap:
            if abs(current_gap - target_gap) <= cfg.epsilon:
                break

            desired_dir = 1 if target_gap > current_gap else -1
            avail_arr   = np.array(sorted(available), dtype=np.intp)
            influences  = cate_model.gap_influence_vec(avail_arr, cfg.mode, cfg.approx) * desired_dir
            order       = np.argsort(-influences)
            batch       = order[influences[order] > 0][:cfg.greedy_batch_size]
            if len(batch) == 0:
                break   # no remaining candidate moves the gap toward the target

            for best_local in batch:
                if not available or len(log_rows) >= cap:
                    break
                best_idx = int(avail_arr[best_local])
                available.discard(best_idx)
                current_gap = cate_model.apply(best_idx, cfg.mode, cfg.approx)

                n_total = len(log_rows) + 1
                log_rows.append({
                    'candidate_index': best_idx,
                    'phase':           'greedy',
                    'iteration':       n_total,
                    'action':          cfg.mode,
                    'gap_after':       current_gap,
                    'ate_0_after':     cate_model.ate_0,
                    'ate_1_after':     cate_model.ate_1,
                })

                if n_total <= 5 or n_total % 50 == 0:
                    print(f"  [greedy] iter {n_total:4d}: idx={best_idx} "
                          f"| gap={current_gap:.6f} (ATE_0={cate_model.ate_0:.6f}, "
                          f"ATE_1={cate_model.ate_1:.6f})")

                if abs(current_gap - target_gap) <= cfg.epsilon:
                    return

    def _run_clustering_phase_cate(
        self, available: set, target_gap: float, current_gap: float,
        cap: int, log_rows: list[dict],
    ) -> None:
        """_run_clustering_phase for the CATE gap."""
        cfg        = self.config
        cate_model = self._cate_model

        cluster_scores:   dict       = {}
        point_scores:     dict       = {}
        top_pool_indices: np.ndarray = np.empty(0, dtype=np.intp)
        top_available:    set        = set()
        hot_zone_available: set      = set()   # available hot-zone candidates, all clusters
        cluster_idx                  = None
        batch_num                    = 0
        last_recalc                  = 0
        n_top                        = 0
        picks_this_hotzone           = 0
        prev_dir:         int | None = None
        iteration                    = 0
        gap_influence_fn              = None

        while available and len(log_rows) < cap:
            if abs(current_gap - target_gap) <= cfg.epsilon:
                break

            iteration  += 1
            desired_dir = 1 if target_gap > current_gap else -1

            need_recalc = (
                iteration == 1
                or len(hot_zone_available) == 0
                or desired_dir != prev_dir
                or picks_this_hotzone >= n_top / 2
            )
            need_rescore = (
                not need_recalc
                and cfg.influence_recalc_interval > 0
                and (iteration - last_recalc) >= cfg.influence_recalc_interval
            )
            need_next_cluster = (
                not need_recalc
                and not need_rescore
                and len(top_available) == 0
            )
            prev_dir    = desired_dir

            if need_recalc:
                cluster_scores.clear()
                point_scores.clear()
                batch_num   += 1
                last_recalc  = iteration
                picks_this_hotzone = 0

                avail_arr  = np.array(sorted(available), dtype=np.intp)
                influences = (
                    cate_model.gap_influence_vec(avail_arr, cfg.mode, cfg.approx) * desired_dir
                )

                valid_locals = np.where(influences > 0)[0]
                if len(valid_locals) == 0:
                    break

                n_top = (
                    min(cfg.top_n_absolute, len(valid_locals))
                    if cfg.top_n_absolute is not None else len(valid_locals)
                )
                n_top = max(1, n_top)

                valid_inf        = influences[valid_locals]
                best_among_valid = np.argpartition(
                    -valid_inf, min(n_top - 1, len(valid_inf) - 1)
                )[:n_top]
                top_pool_indices = avail_arr[valid_locals[best_among_valid]]

                n_clust = (
                    cfg.n_clusters if cfg.n_clusters is not None
                    else int(max(math.sqrt(n_top), n_top // cfg.target_cluster_size))
                )
                X_top = pd.DataFrame(
                    self._X_cand.values[top_pool_indices], columns=self._X_cand.columns
                )
                T_top = pd.Series(self._T_cand.values[top_pool_indices])
                Y_top = pd.Series(self._Y_cand.values[top_pool_indices])

                cluster_idx = ClusterIndex(
                    X_top, T_top, Y_top,
                    include_outcome      = cfg.include_outcome,
                    n_clusters           = n_clust,
                    random_seed          = cfg.random_seed,
                    n_init               = cfg.n_init,
                    cluster_feature_cols = self._cluster_feature_cols,
                )

                top_available = {
                    i for i, g in enumerate(top_pool_indices) if g in available
                }
                hot_zone_available = set(top_available)   # snapshot before narrowing

                gap_influence_fn = lambda loc, _idx=top_pool_indices: (
                    cate_model.gap_influence(int(_idx[loc]), cfg.mode, cfg.approx)
                )

                if hot_zone_available:
                    cluster_idx._rebuild_cluster_scores_if_empty(
                        hot_zone_available, gap_influence_fn, cluster_scores,
                        cfg.n_cluster_samples, cfg.cluster_sample_pct,
                    )
                    _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                    if _active:
                        best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                        top_available = hot_zone_available & cluster_idx.clusters[best_cid]

                print(f"  [clustering-phase] batch {batch_num}: "
                      f"n_clusters={n_clust}, n_top={n_top}, available={len(available)}")

            elif need_rescore:
                # every influence_recalc_interval iterations: rescore the clusters (same hot zone)
                cluster_scores.clear()
                point_scores.clear()
                batch_num   += 1
                last_recalc  = iteration

                if hot_zone_available:
                    cluster_idx._rebuild_cluster_scores_if_empty(
                        hot_zone_available, gap_influence_fn, cluster_scores,
                        cfg.n_cluster_samples, cfg.cluster_sample_pct,
                    )
                    _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                    if _active:
                        best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                        top_available = hot_zone_available & cluster_idx.clusters[best_cid]

                print(f"  [clustering-phase] rescore at batch {batch_num} "
                      f"(influence_recalc_interval={cfg.influence_recalc_interval})")

            elif need_next_cluster:
                _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                if _active:
                    best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                    top_available = hot_zone_available & cluster_idx.clusters[best_cid]

            best_local = cluster_idx.best_candidate(
                top_available, desired_dir, gap_influence_fn,
                cluster_scores, point_scores,
                n_cluster_samples=cfg.n_cluster_samples,
                cluster_sample_pct=cfg.cluster_sample_pct,
            )

            if best_local is None:
                top_available = set()
                continue

            best_global = int(top_pool_indices[best_local])
            top_available.discard(best_local)
            hot_zone_available.discard(best_local)
            picks_this_hotzone += 1
            available.discard(best_global)
            current_gap = cate_model.apply(best_global, cfg.mode, cfg.approx)

            n_total = len(log_rows) + 1
            log_rows.append({
                'candidate_index': best_global,
                'phase':           'clustering_phase',
                'cluster_id':      cluster_idx.membership[best_local],
                'iteration':       batch_num,
                'action':          cfg.mode,
                'gap_after':       current_gap,
                'ate_0_after':     cate_model.ate_0,
                'ate_1_after':     cate_model.ate_1,
            })

            if n_total <= 5 or n_total % 50 == 0:
                print(f"  [clustering-phase] iter {n_total:4d} (batch {batch_num}): "
                      f"idx={best_global} | gap={current_gap:.6f} "
                      f"(ATE_0={cate_model.ate_0:.6f}, ATE_1={cate_model.ate_1:.6f})")

    def _build_cate_result(
        self,
        log_rows: list[dict],
        original_gap: float, final_gap: float, target_gap: float,
        original_ate_0: float, original_ate_1: float,
    ) -> CURATECATEResult:
        """_build_result for the CATE gap."""
        cfg = self.config
        cate_model = self._cate_model
        iteration_log = pd.DataFrame(log_rows)
        selected_indices = iteration_log['candidate_index'].tolist() if log_rows else []

        changed_raw = self._raw_cand.iloc[selected_indices].copy().reset_index(drop=True)
        META_COLS = ['phase', 'cluster_id', 'iteration', 'action',
                     'gap_after', 'ate_0_after', 'ate_1_after']
        if log_rows:
            for col in META_COLS:
                if col in iteration_log.columns:
                    changed_raw[col] = iteration_log[col].values

        if cfg.mode == 'add':
            ori_part = self._raw_ori.copy()
            for col in META_COLS:
                ori_part[col] = pd.NA
            if selected_indices:
                keep_cols = self._raw_ori.columns.tolist() + [
                    c for c in META_COLS if c in changed_raw.columns
                ]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', FutureWarning)
                    dataset_after = pd.concat(
                        [ori_part, changed_raw[keep_cols]], ignore_index=True
                    )
            else:
                dataset_after = ori_part
        else:
            dataset_after = self._raw_ori.drop(index=selected_indices).reset_index(drop=True)
            for col in META_COLS:
                dataset_after[col] = pd.NA

        return CURATECATEResult(
            original_gap    = original_gap,
            final_gap       = final_gap,
            target_gap      = target_gap,
            original_ate_0  = original_ate_0,
            original_ate_1  = original_ate_1,
            final_ate_0     = cate_model.ate_0,
            final_ate_1     = cate_model.ate_1,
            n_selected      = len(selected_indices),
            mode            = cfg.mode,
            iteration_log   = iteration_log,
            dataset_after   = dataset_after,
            changed_records = changed_raw,
            config          = cfg,
        )

    def _run_clustering_phase(
        self, available: set, target_ate: float, current_ate: float,
        cap: int, log_rows: list[dict],
    ) -> None:
        """Clustering procedure over the hot zone, the top_n_absolute highest-influence candidates.

        n_clusters = max(sqrt(n_top), n_top // target_cluster_size) unless set. The hot zone is
        rebuilt at the start, on a change of direction, and when it is used up or half consumed; in
        between, the clusters are rescored every influence_recalc_interval iterations.
        """
        cfg = self.config

        cluster_scores:   dict       = {}
        point_scores:     dict       = {}
        top_pool_indices: np.ndarray = np.empty(0, dtype=np.intp)
        top_available:    set        = set()
        hot_zone_available: set      = set()   # available hot-zone candidates, all clusters
        cluster_idx                  = None
        iteration                    = 0
        batch_num                    = 0
        last_recalc                  = 0
        n_top                        = 0
        picks_this_hotzone           = 0
        prev_dir:         int | None = None
        influence_fn                 = None

        while available and len(log_rows) < cap:
            if abs(current_ate - target_ate) <= cfg.epsilon:
                break

            iteration  += 1
            desired_dir = 1 if target_ate > current_ate else -1

            need_recalc = (
                iteration == 1
                or len(hot_zone_available) == 0
                or desired_dir != prev_dir
                or picks_this_hotzone >= n_top / 2
            )
            need_rescore = (
                not need_recalc
                and cfg.influence_recalc_interval > 0
                and (iteration - last_recalc) >= cfg.influence_recalc_interval
            )
            need_next_cluster = (
                not need_recalc
                and not need_rescore
                and len(top_available) == 0
            )
            prev_dir    = desired_dir

            if need_recalc:
                cluster_scores.clear()
                point_scores.clear()
                batch_num   += 1
                last_recalc  = iteration
                picks_this_hotzone = 0

                avail_arr  = np.array(sorted(available), dtype=np.intp)
                influences = (
                    self._model.influence_vec(avail_arr, cfg.mode, cfg.approx) * desired_dir
                )

                valid_locals = np.where(influences > 0)[0]
                if len(valid_locals) == 0:
                    break   # no remaining candidate moves the ATE toward the target

                n_top = (
                    min(cfg.top_n_absolute, len(valid_locals))
                    if cfg.top_n_absolute is not None else len(valid_locals)
                )
                n_top = max(1, n_top)

                valid_inf        = influences[valid_locals]
                best_among_valid = np.argpartition(
                    -valid_inf, min(n_top - 1, len(valid_inf) - 1)
                )[:n_top]
                top_pool_indices = avail_arr[valid_locals[best_among_valid]]

                n_clust = (
                    cfg.n_clusters if cfg.n_clusters is not None
                    else int(max(math.sqrt(n_top), n_top // cfg.target_cluster_size))
                )
                cluster_size = n_top / n_clust   # for logging only
                X_top = pd.DataFrame(
                    self._X_cand.values[top_pool_indices], columns=self._X_cand.columns
                )
                T_top = pd.Series(self._T_cand.values[top_pool_indices])
                Y_top = pd.Series(self._Y_cand.values[top_pool_indices])

                cluster_idx = ClusterIndex(
                    X_top, T_top, Y_top,
                    include_outcome      = cfg.include_outcome,
                    n_clusters           = n_clust,
                    random_seed          = cfg.random_seed,
                    n_init               = cfg.n_init,
                    cluster_feature_cols = self._cluster_feature_cols,
                )

                top_available = {
                    i for i, g in enumerate(top_pool_indices) if g in available
                }
                hot_zone_available = set(top_available)   # snapshot before narrowing

                # Capture indices in closure to avoid late-binding.
                influence_fn = lambda loc, _idx=top_pool_indices: (
                    self._model.influence([int(_idx[loc])], cfg.mode, cfg.approx)
                )

                # score all clusters; the scores are reused when moving to the next cluster
                if hot_zone_available:
                    cluster_idx._rebuild_cluster_scores_if_empty(
                        hot_zone_available, influence_fn, cluster_scores,
                        cfg.n_cluster_samples, cfg.cluster_sample_pct,
                    )
                    _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                    if _active:
                        best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                        top_available = hot_zone_available & cluster_idx.clusters[best_cid]

                print(f"  [clustering-phase] batch {batch_num}: "
                      f"cluster_size={cluster_size:.1f}, n_clusters={n_clust}, "
                      f"n_top={n_top}, available={len(available)}")

            elif need_rescore:
                # every influence_recalc_interval iterations: rescore the clusters (same hot zone)
                cluster_scores.clear()
                point_scores.clear()
                batch_num   += 1
                last_recalc  = iteration

                if hot_zone_available:
                    cluster_idx._rebuild_cluster_scores_if_empty(
                        hot_zone_available, influence_fn, cluster_scores,
                        cfg.n_cluster_samples, cfg.cluster_sample_pct,
                    )
                    _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                    if _active:
                        best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                        top_available = hot_zone_available & cluster_idx.clusters[best_cid]

                print(f"  [clustering-phase] rescore at batch {batch_num} "
                      f"(influence_recalc_interval={cfg.influence_recalc_interval})")

            elif need_next_cluster:
                # current cluster used up: move to the next best cluster, with the cached scores
                _active = cluster_idx._active_clusters(hot_zone_available, cluster_scores)
                if _active:
                    best_cid      = cluster_idx._pick_best_cluster(_active, desired_dir)
                    top_available = hot_zone_available & cluster_idx.clusters[best_cid]

            best_local = cluster_idx.best_candidate(
                top_available, desired_dir, influence_fn,
                cluster_scores, point_scores,
                n_cluster_samples=cfg.n_cluster_samples,
                cluster_sample_pct=cfg.cluster_sample_pct,
            )

            if best_local is None:
                top_available = set()   # choose a cluster again in the next iteration
                continue

            best_global = int(top_pool_indices[best_local])
            top_available.discard(best_local)
            hot_zone_available.discard(best_local)
            picks_this_hotzone += 1
            available.discard(best_global)
            current_ate = self._model.apply([best_global], cfg.mode, cfg.approx)

            n_total = len(log_rows) + 1
            log_rows.append({
                'candidate_index': best_global,
                'phase':           'clustering_phase',
                'cluster_id':      cluster_idx.membership[best_local],
                'iteration':       batch_num,
                'action':          cfg.mode,
                'ate_after':       current_ate,
            })

            if n_total <= 5 or n_total % 50 == 0:
                print(f"  [clustering-phase] iter {n_total:4d} (batch {batch_num}): "
                      f"idx={best_global} | ATE={current_ate:.6f}")

    def _build_result(
        self,
        log_rows: list[dict],
        original_ate: float,
        final_ate: float,
        target_ate: float,
    ) -> CURATEResult:
        cfg = self.config
        iteration_log = pd.DataFrame(log_rows)

        selected_indices = iteration_log['candidate_index'].tolist() if log_rows else []

        changed_raw = self._raw_cand.iloc[selected_indices].copy().reset_index(drop=True)
        META_COLS   = ['phase', 'cluster_id', 'iteration', 'action', 'ate_after']
        if log_rows:
            for col in META_COLS:
                if col in iteration_log.columns:
                    changed_raw[col] = iteration_log[col].values

        if cfg.mode == 'add':
            ori_part = self._raw_ori.copy()
            for col in META_COLS:
                ori_part[col] = pd.NA
            if selected_indices:
                keep_cols = self._raw_ori.columns.tolist() + [
                    c for c in META_COLS if c in changed_raw.columns
                ]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', FutureWarning)
                    dataset_after = pd.concat(
                        [ori_part, changed_raw[keep_cols]], ignore_index=True
                    )
            else:
                dataset_after = ori_part
        else:
            dataset_after = self._raw_ori.drop(index=selected_indices).reset_index(drop=True)
            for col in META_COLS:
                dataset_after[col] = pd.NA

        return CURATEResult(
            original_ate    = original_ate,
            final_ate       = final_ate,
            target_ate      = target_ate,
            n_selected      = len(selected_indices),
            mode            = cfg.mode,
            iteration_log   = iteration_log,
            dataset_after   = dataset_after,
            changed_records = changed_raw,
            config          = cfg,
        )
