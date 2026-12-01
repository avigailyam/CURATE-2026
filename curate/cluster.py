"""K-means clusters of candidate tuples for the clustering procedure of engine.py. A cluster is
scored by the mean influence of its available points closest to the centroid; best_candidate()
returns the best point of the best cluster. The caller owns the score caches (cleared to rescore).
"""

import math
import numpy as np
import pandas as pd
from typing import Callable
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class ClusterIndex:

    def __init__(
        self,
        X: pd.DataFrame,
        T: pd.Series,
        Y: pd.Series,
        include_outcome: bool          = True,
        n_clusters: int                = None,
        random_seed: int               = 42,
        n_init: int                    = 10,
        cluster_feature_cols: list[str] | None = None,
    ):
        n = len(X)
        self.n_clusters = min(n_clusters if n_clusters is not None else max(5, n // 5), n)

        X_clust = X[cluster_feature_cols] if cluster_feature_cols is not None else X

        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X_clust.values)
        T_sc   = scaler.fit_transform(T.values.reshape(-1, 1))

        if include_outcome:
            Y_sc     = scaler.fit_transform(Y.values.reshape(-1, 1))
            features = np.hstack([X_sc, T_sc, Y_sc])
        else:
            features = np.hstack([X_sc, T_sc])

        km     = KMeans(n_clusters=self.n_clusters, random_state=random_seed, n_init=n_init)
        labels = km.fit_predict(features)

        # cluster id -> set of pool indices
        self.clusters: dict[int, set] = {c: set() for c in range(self.n_clusters)}
        # pool index -> cluster id
        self.membership: dict[int, int] = {}
        for idx, cid in enumerate(labels):
            self.clusters[cid].add(idx)
            self.membership[idx] = int(cid)

        # cluster id -> pool indices, closest to the centroid first
        self.sorted_by_centroid: dict[int, list[int]] = {}
        for cid in range(self.n_clusters):
            members = [idx for idx, c in enumerate(labels) if c == cid]
            centroid = km.cluster_centers_[cid]
            dists = np.linalg.norm(features[members] - centroid, axis=1)
            self.sorted_by_centroid[cid] = [members[i] for i in np.argsort(dists)]

    def best_candidate(
        self,
        available: set,
        desired_direction: int,       # +1 = want ATE to increase, -1 = decrease
        influence_fn: Callable,       # influence_fn(idx) -> float, non-mutating
        cluster_scores: dict,         # {cid: score}, cleared by the caller to rescore
        point_scores: dict,           # {cid: {idx: score}}
        n_cluster_samples: int | None = None,  # None: use cluster_sample_pct
        cluster_sample_pct: float = 0.10,      # points per cluster: max(1, ceil(pct * its size))
    ) -> int | None:
        """Best available candidate for desired_direction; None when no scored cluster has one."""
        self._rebuild_cluster_scores_if_empty(
            available, influence_fn, cluster_scores, n_cluster_samples, cluster_sample_pct
        )
        active = self._active_clusters(available, cluster_scores)
        if not active:
            return None

        best_cid = self._pick_best_cluster(active, desired_direction)
        return self._pick_best_point(best_cid, available, desired_direction,
                                     influence_fn, point_scores)

    def _rebuild_cluster_scores_if_empty(
        self, available, influence_fn, cluster_scores,
        n_cluster_samples=None, cluster_sample_pct=0.10,
    ):
        if cluster_scores:
            return
        for cid in self.sorted_by_centroid:
            if n_cluster_samples is not None:
                k = n_cluster_samples
            else:
                k = max(1, math.ceil(cluster_sample_pct * len(self.clusters[cid])))
            # Take the k points closest to the centroid that are still available.
            closest = [i for i in self.sorted_by_centroid[cid] if i in available][:k]
            if not closest:
                continue
            cluster_scores[cid] = float(np.mean([influence_fn(i) for i in closest]))

    def _active_clusters(self, available, cluster_scores):
        return {
            cid: score for cid, score in cluster_scores.items()
            if any(i in available for i in self.clusters[cid])
        }

    def _pick_best_cluster(self, active, desired_direction):
        valid = {cid: s for cid, s in active.items() if s * desired_direction > 0}
        if valid:
            return max(valid, key=lambda c: abs(valid[c]))
        return min(active, key=lambda c: abs(active[c]))    # least harmful

    def _pick_best_point(self, cid, available, desired_direction,
                         influence_fn, point_scores):
        avail_in_cluster = list(self.clusters[cid] & available)

        if cid not in point_scores:
            point_scores[cid] = {i: influence_fn(i) for i in avail_in_cluster}
        else:
            for i in avail_in_cluster:
                if i not in point_scores[cid]:
                    point_scores[cid][i] = influence_fn(i)

        scores    = {i: point_scores[cid][i] for i in avail_in_cluster}
        valid_pts = {i: s for i, s in scores.items() if s * desired_direction > 0}

        if valid_pts:
            return max(valid_pts, key=lambda i: abs(valid_pts[i]))
        return min(scores, key=lambda i: abs(scores[i]))    # least harmful
