"""OLS estimate of the ATE (the treatment coefficient of Y ~ 1 + T + X), updated in place when
rows are added or removed: exact Woodbury updates, or first-order Neumann ones with approx=True.
"""

import numpy as np
import pandas as pd


def _build_dm(T: pd.Series, X: pd.DataFrame) -> pd.DataFrame:
    """Design matrix [1 | T | X]."""
    intercept = pd.Series(np.ones(len(T)), index=T.index, name='intercept')
    return pd.concat([intercept, T.rename('treatment'), X], axis=1)


class LinearATEModel:
    """OLS ATE with incremental updates; X_cand, T_cand, Y_cand form the pool of mode 'add'."""

    def __init__(
        self,
        X_orig: pd.DataFrame,
        T_orig: pd.Series,
        Y_orig: pd.Series,
        X_cand: pd.DataFrame = None,
        T_cand: pd.Series    = None,
        Y_cand: pd.Series    = None,
    ):
        X_orig = X_orig.reset_index(drop=True)
        T_orig = T_orig.reset_index(drop=True)
        Y_orig = Y_orig.reset_index(drop=True)

        # design matrices of the data and of the pool; never modified
        self._dm_orig = _build_dm(T_orig, X_orig)
        self._Y_orig  = Y_orig

        if X_cand is not None:
            self._dm_cand = _build_dm(
                T_cand.reset_index(drop=True),
                X_cand.reset_index(drop=True),
            )
            self._Y_cand = Y_cand.reset_index(drop=True)
        else:
            self._dm_cand = None
            self._Y_cand  = None

        X_mat         = self._dm_orig.values
        Y_mat         = Y_orig.values.reshape(-1, 1)
        self._XTX_inv = np.linalg.pinv(X_mat.T @ X_mat)
        self._XTY     = X_mat.T @ Y_mat       # running sum, updated by apply()
        self._beta    = self._XTX_inv @ self._XTY

        # for ci(), updated by apply()
        self._n   = len(Y_orig)
        self._YTY = float(Y_mat.ravel() @ Y_mat.ravel())

    @property
    def ate(self) -> float:
        """Current ATE: the OLS treatment coefficient."""
        return float(self._beta[1, 0])

    @property
    def n_obs(self) -> int:
        return self._n

    def ci(self, alpha: float = 0.05) -> tuple[float, float]:
        """Confidence interval (level 1 - alpha) of the ATE from the running sums, no refit."""
        from scipy.stats import t as t_dist
        p   = self._dm_orig.shape[1]            # design-matrix columns
        df  = max(self._n - p, 1)
        rss = max(self._YTY - float((self._beta.T @ self._XTY).ravel()[0]), 0.0)
        se  = float(np.sqrt(rss / df * self._XTX_inv[1, 1]))
        tc  = float(t_dist.ppf(1 - alpha / 2, df=df))
        return self.ate - tc * se, self.ate + tc * se

    def influence_vec(self, indices: np.ndarray, mode: str, approx: bool = False) -> np.ndarray:
        """influence() of each index in indices separately, in one matrix operation."""
        dm = self._dm_orig if mode == 'remove' else self._dm_cand
        Y  = self._Y_orig  if mode == 'remove' else self._Y_cand

        X_mat = dm.values[indices]
        Y_arr = Y.values[indices].ravel()

        H       = self._XTX_inv @ X_mat.T
        h_treat = H[1, :]                           # treatment row
        S       = (X_mat * H.T).sum(axis=1)         # leverage scores
        Y_hat   = (X_mat @ self._beta).ravel()      # fitted values

        if approx:
            if mode == 'remove':
                return h_treat * (Y_hat - Y_arr * (1.0 + S))
            else:
                return h_treat * (Y_arr * (1.0 - S) - Y_hat)
        else:
            if mode == 'remove':
                denom = 1.0 - S
                denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
                return h_treat * (Y_hat - Y_arr) / denom
            else:
                denom = 1.0 + S
                denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
                return h_treat * (Y_arr - Y_hat) / denom

    def influence(self, indices: list[int], mode: str, approx: bool = False) -> float:
        """Change of the ATE if the rows in indices were applied; the state is unchanged."""
        if not indices:
            return 0.0
        X_rows, Y_rows       = self._lookup(indices, mode)
        new_inv, new_xty     = self._compute_update(X_rows, Y_rows, mode, approx)
        return float((new_inv @ new_xty)[1, 0]) - self.ate

    def apply(self, indices: list[int], mode: str, approx: bool = False) -> float:
        """Apply the operation to the state and return the new ATE."""
        if not indices:
            return self.ate
        X_rows, Y_rows           = self._lookup(indices, mode)
        self._XTX_inv, self._XTY = self._compute_update(X_rows, Y_rows, mode, approx)
        self._beta               = self._XTX_inv @ self._XTY
        y_sq = float(Y_rows.ravel() @ Y_rows.ravel())
        if mode == 'add':
            self._YTY += y_sq
            self._n   += len(indices)
        else:
            self._YTY -= y_sq
            self._n   -= len(indices)
        return self.ate

    def _lookup(self, indices: list[int], mode: str) -> tuple[np.ndarray, np.ndarray]:
        if mode == 'remove':
            dm, Y = self._dm_orig, self._Y_orig
        elif mode == 'add':
            if self._dm_cand is None:
                raise ValueError("mode='add' requires X_cand/T_cand/Y_cand at construction.")
            dm, Y = self._dm_cand, self._Y_cand
        else:
            raise ValueError(f"mode must be 'add' or 'remove', got '{mode}'")
        return dm.loc[indices].values, Y.loc[indices].values.reshape(-1, 1)

    def _compute_update(
        self, X_rows: np.ndarray, Y_rows: np.ndarray, mode: str, approx: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return updated (XTX_inv, XTY) without mutating self."""
        if mode == 'add':
            new_inv = self._neumann_add(X_rows)    if approx else self._woodbury_add(X_rows)
            new_xty = self._XTY + X_rows.T @ Y_rows
        else:
            new_inv = self._neumann_remove(X_rows) if approx else self._woodbury_remove(X_rows)
            new_xty = self._XTY - X_rows.T @ Y_rows
        return new_inv, new_xty

    # Woodbury rank-k updates of (X^T X)^-1, and their first-order Neumann approximations

    def _woodbury_add(self, U: np.ndarray) -> np.ndarray:
        k   = U.shape[0]
        mid = np.linalg.inv(np.eye(k) + U @ self._XTX_inv @ U.T)
        return self._XTX_inv - self._XTX_inv @ U.T @ mid @ (U @ self._XTX_inv)

    def _woodbury_remove(self, U: np.ndarray) -> np.ndarray:
        k   = U.shape[0]
        mid = np.linalg.inv(np.eye(k) - U @ self._XTX_inv @ U.T)
        return self._XTX_inv + self._XTX_inv @ U.T @ mid @ (U @ self._XTX_inv)

    def _neumann_add(self, U: np.ndarray) -> np.ndarray:
        return self._XTX_inv - self._XTX_inv @ U.T @ (U @ self._XTX_inv)

    def _neumann_remove(self, U: np.ndarray) -> np.ndarray:
        return self._XTX_inv + self._XTX_inv @ U.T @ (U @ self._XTX_inv)


class LinearCATEModel:
    """Two LinearATEModels, one per group, with gap = ATE_1 - ATE_0.

    Indices are positions in the full pool; cand_group_mask (mode 'add') or orig_group_mask
    (mode 'remove') gives the group of each row.
    """

    def __init__(
        self,
        X_0_ori: pd.DataFrame, T_0_ori: pd.Series, Y_0_ori: pd.Series,
        X_1_ori: pd.DataFrame, T_1_ori: pd.Series, Y_1_ori: pd.Series,
        X_0_cand: pd.DataFrame = None, T_0_cand: pd.Series = None, Y_0_cand: pd.Series = None,
        X_1_cand: pd.DataFrame = None, T_1_cand: pd.Series = None, Y_1_cand: pd.Series = None,
        cand_group_mask: np.ndarray = None,
        orig_group_mask: np.ndarray = None,
    ):
        self._model_0 = LinearATEModel(X_0_ori, T_0_ori, Y_0_ori, X_0_cand, T_0_cand, Y_0_cand)
        self._model_1 = LinearATEModel(X_1_ori, T_1_ori, Y_1_ori, X_1_cand, T_1_cand, Y_1_cand)

        # pool index -> index within its group (mode 'add')
        self._cand_to_local_0: dict[int, int] = {}
        self._cand_to_local_1: dict[int, int] = {}
        if cand_group_mask is not None:
            g0 = g1 = 0
            for full, grp in enumerate(cand_group_mask):
                if int(grp) == 0:
                    self._cand_to_local_0[full] = g0; g0 += 1
                else:
                    self._cand_to_local_1[full] = g1; g1 += 1

        # data row index -> index within its group (mode 'remove')
        self._orig_to_local_0: dict[int, int] = {}
        self._orig_to_local_1: dict[int, int] = {}
        if orig_group_mask is not None:
            g0 = g1 = 0
            for full, grp in enumerate(orig_group_mask):
                if int(grp) == 0:
                    self._orig_to_local_0[full] = g0; g0 += 1
                else:
                    self._orig_to_local_1[full] = g1; g1 += 1

    @property
    def gap(self) -> float:
        """Current CATE gap: ATE_1 - ATE_0."""
        return self._model_1.ate - self._model_0.ate

    @property
    def ate_0(self) -> float:
        return self._model_0.ate

    @property
    def ate_1(self) -> float:
        return self._model_1.ate

    def ci_0(self, alpha: float = 0.05) -> tuple[float, float]:
        """Confidence interval of ATE_0."""
        return self._model_0.ci(alpha)

    def ci_1(self, alpha: float = 0.05) -> tuple[float, float]:
        """Confidence interval of ATE_1."""
        return self._model_1.ci(alpha)

    def gap_influence_vec(self, indices: np.ndarray, mode: str, approx: bool = False) -> np.ndarray:
        """gap_influence() of each index in indices, in one call per group."""
        if mode == 'add':
            to_local_0, to_local_1 = self._cand_to_local_0, self._cand_to_local_1
        else:
            to_local_0, to_local_1 = self._orig_to_local_0, self._orig_to_local_1

        result = np.zeros(len(indices), dtype=np.float64)

        pos_0 = [i for i, idx in enumerate(indices) if int(idx) in to_local_0]
        pos_1 = [i for i, idx in enumerate(indices) if int(idx) in to_local_1]

        if pos_0:
            local_0 = np.array([to_local_0[int(indices[i])] for i in pos_0], dtype=np.intp)
            result[pos_0] = -self._model_0.influence_vec(local_0, mode, approx)

        if pos_1:
            local_1 = np.array([to_local_1[int(indices[i])] for i in pos_1], dtype=np.intp)
            result[pos_1] = self._model_1.influence_vec(local_1, mode, approx)

        return result

    def gap_influence(self, full_idx: int, mode: str, approx: bool = False) -> float:
        """Change of the gap if this row were applied (it moves only its group's ATE)."""
        grp, local = self._resolve(full_idx, mode)
        if grp == 0:
            return -self._model_0.influence([local], mode, approx)
        else:
            return self._model_1.influence([local], mode, approx)

    def apply(self, full_idx: int, mode: str, approx: bool = False) -> float:
        """Apply the operation to the row's group and return the new gap."""
        grp, local = self._resolve(full_idx, mode)
        if grp == 0:
            self._model_0.apply([local], mode, approx)
        else:
            self._model_1.apply([local], mode, approx)
        return self.gap

    def _resolve(self, full_idx: int, mode: str) -> tuple[int, int]:
        """Return (group, local_index) for a full-pool index."""
        if mode == 'add':
            if full_idx in self._cand_to_local_0:
                return 0, self._cand_to_local_0[full_idx]
            if full_idx in self._cand_to_local_1:
                return 1, self._cand_to_local_1[full_idx]
        else:
            if full_idx in self._orig_to_local_0:
                return 0, self._orig_to_local_0[full_idx]
            if full_idx in self._orig_to_local_1:
                return 1, self._orig_to_local_1[full_idx]
        raise KeyError(f"Index {full_idx} not found in {mode} pool.")
