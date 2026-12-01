"""Outlier detection on the tuples inserted by the sensitivity analysis (Tables 2 and 7): the percentage of
them flagged by a random detector, Isolation Forest, KNN and LOF, each flagging 5% of the augmented data.

    python experiments/RQ1_outlier/run.py --dataset compas --pool ate_guided --direction up --inserted FILE
"""
import argparse
import csv
import os
import sys
import zlib

import numpy as np
import pandas as pd
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
COLUMNS = ['dataset', 'pool', 'direction', 'run', 'flagged_pct_random', 'flagged_pct_if', 'flagged_pct_knn',
           'flagged_pct_lof']
# Detector settings. Every detector flags the 5% highest-scoring tuples of the augmented data (contamination 0.05).
# Isolation Forest (scikit-learn): 100 trees of 256 sampled tuples. KNN (PyOD): distance to the fifth nearest tuple.
# LOF (PyOD): 20 nearest tuples. Distances are Euclidean; all other settings are the library defaults.
CONTAMINATION = 0.05


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def encode(df):
    """Numeric columns as float, text columns one-hot."""
    text = [c for c in df.columns if df[c].dtype == object]
    out = df.drop(columns=text).astype(float)
    for c in text:
        out = pd.concat([out, pd.get_dummies(df[c].astype(str).str.strip(), prefix=c).astype(int)], axis=1)
    return out


def flagged_pct(original, inserted, seed):
    """Percentage of the inserted tuples flagged by each detector in the shuffled, standardized augmented data."""
    inserted = inserted.copy()
    for c in inserted.columns:
        if original[c].dtype == object:
            inserted[c] = inserted[c].where(inserted[c].notna(), '?')
    is_inserted = np.concatenate([np.zeros(len(original), dtype=bool), np.ones(len(inserted), dtype=bool)])
    augmented = pd.concat([original, inserted[original.columns]], ignore_index=True)
    order = np.random.RandomState(42).permutation(len(augmented))
    X = StandardScaler().fit_transform(encode(augmented.iloc[order].reset_index(drop=True)))
    is_inserted = is_inserted[order]

    forest = IsolationForest(contamination=CONTAMINATION, random_state=42, n_jobs=-1)
    flags = {'if': forest.fit_predict(X) == -1}
    for name, detector in (('knn', KNN(contamination=CONTAMINATION, n_jobs=-1)),
                           ('lof', LOF(contamination=CONTAMINATION, n_jobs=-1))):
        detector.fit(X)
        flags[name] = detector.labels_ == 1
    flags['random'] = np.zeros(len(augmented), dtype=bool)
    flags['random'][np.random.RandomState(seed).choice(len(augmented), size=int(flags['if'].sum()),
                                                       replace=False)] = True
    return {name: 100 * flag[is_inserted].sum() / is_inserted.sum() for name, flag in flags.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--pool', required=True, choices=['ate_guided', 'vanilla'])
    p.add_argument('--direction', required=True, choices=['up', 'down'])
    p.add_argument('--inserted', required=True, nargs='+', help='inserted tuples of the runs, one CSV file each')
    p.add_argument('--first_run', type=int, default=0, help='index of the first file')
    p.add_argument('--seed', type=int, help='seed of the random detector for the first file')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    data = pd.read_csv(common.query(args.dataset)['ori_path'], low_memory=False)
    os.makedirs(args.out, exist_ok=True)
    table = os.path.join(args.out, 'outlier_runs.csv')
    for i, path in enumerate(args.inserted):
        run = args.first_run + i
        inserted = pd.read_csv(path)
        columns = [c for c in inserted.columns if c in data.columns]
        seed = zlib.crc32(f'{args.dataset}_{args.pool}_{args.direction}:{run}'.encode())
        pct = flagged_pct(data[columns], inserted[columns], seed if args.seed is None else args.seed + i)
        append(table, COLUMNS, [[args.dataset, args.pool, args.direction, run,
                                 pct['random'], pct['if'], pct['knn'], pct['lof']]])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
