"""Likelihood of the inserted tuples (Figure 10, Table 6): score of the original tuples and of the tuples
inserted by the sensitivity analysis; histograms, means and share above the 5th percentile of the original scores.

    python experiments/RQ1_likelihood/run.py --dataset compas --inserted ate_guided up FILE [FILE ...]
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
N_BINS = 10
HISTOGRAM_BINS = 60


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def retained(train, columns, numeric):
    """Attributes used by the score: neither identifier-like nor (nearly) constant."""
    kept = []
    for col in columns:
        if col not in train.columns:
            continue
        raw = train[col].dropna()
        if len(raw) == 0 or raw.nunique() / len(train) > 0.50:
            continue
        series = pd.cut(raw, bins=N_BINS, labels=False, duplicates='drop') if col in numeric else raw
        if series.nunique() <= 1 or series.value_counts(normalize=True).iloc[0] > 0.99:
            continue
        kept.append(col)
    return kept


def interval_label(col, interval):
    def fmt(v):
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(np.round(float(v), 6))
    return f'{col}_{fmt(interval.left)}_{fmt(interval.right)}'


def binned(df, binning):
    """Replace numerical columns by the labels of their equal-width bins (a number of bins, or bin edges)."""
    out = df.copy()
    for col, bins in binning.items():
        values = pd.to_numeric(out[col], errors='coerce')
        cut = pd.cut(values, bins=bins, include_lowest=True, duplicates='drop')
        out[col] = cut.map(lambda iv: interval_label(col, iv) if pd.notna(iv) else None)
    return out


def value_label(col, value):
    if pd.isna(value):
        return None
    s = str(value).strip()
    if s == '' or s == '?':
        return None
    return s if s.startswith(col + '_') else f'{col}_{s}'


def marginals(train_path, columns, binning):
    """Univariate and bivariate frequencies of the value labels over the complete training rows."""
    df = pd.read_csv(train_path, usecols=columns)
    df = binned(df.replace(' ?', np.nan).replace('?', np.nan), binning)
    labels = pd.DataFrame(index=df.index)
    for col in columns:
        labels[col] = df[col].map(lambda v: value_label(col, v))
    labels = labels.dropna(axis=0, how='any')
    onehot = pd.concat([pd.get_dummies(labels[col]).astype(float) for col in labels.columns], axis=1)
    onehot = onehot.loc[:, ~onehot.columns.duplicated()]
    index = {label: i for i, label in enumerate(onehot.columns)}
    onehot = onehot.to_numpy(dtype=np.int64, copy=False)
    n = float(len(labels))
    return index, onehot.sum(axis=0) / n, (onehot.T @ onehot) / n


def scores(df, columns, edges, index, one_way, two_way):
    """Score of every row: half its mean univariate frequency plus half its mean bivariate frequency."""
    columns = [c for c in columns if c in df.columns]
    proc = binned(df[columns].copy(), {c: edges[c] for c in columns if c in edges})
    idx = {}
    for col in columns:
        lookup = {v: index.get(value_label(col, v), -1) for v in proc[col].dropna().unique()}
        idx[col] = proc[col].map(lookup).astype('float64').fillna(-1).astype(np.int32).values

    n, k = len(proc), len(columns)
    one, one_valid = np.zeros((n, k), dtype=np.float64), np.zeros((n, k), dtype=bool)
    for j, col in enumerate(columns):
        valid = idx[col] >= 0
        one[valid, j] = one_way[idx[col][valid]]
        one_valid[:, j] = valid
    n_one = one_valid.sum(axis=1)
    mean_one = np.where(n_one > 0, one.sum(axis=1) / np.maximum(n_one, 1), 0.0)

    pairs = list(itertools.combinations(range(k), 2))
    two, two_valid = np.zeros((n, len(pairs)), dtype=np.float64), np.zeros((n, len(pairs)), dtype=bool)
    for j, (a, b) in enumerate(pairs):
        ia, ib = idx[columns[a]], idx[columns[b]]
        valid = (ia >= 0) & (ib >= 0)
        if valid.any():
            two[valid, j] = two_way[ia[valid], ib[valid]]
        two_valid[:, j] = valid
    n_two = two_valid.sum(axis=1)
    mean_two = np.where(n_two > 0, two.sum(axis=1) / np.maximum(n_two, 1), 0.0)
    return 0.5 * mean_one + 0.5 * mean_two


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--inserted', required=True, action='append', nargs='+', metavar='ARG',
                   help='POOL (ate_guided or vanilla), DIRECTION (up or down) and the inserted tuples of its '
                        'runs, one CSV file each; repeat the option for more series')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()
    for pool, direction, *files in args.inserted:
        if pool not in ('ate_guided', 'vanilla') or direction not in ('up', 'down') or not files:
            p.error('--inserted POOL DIRECTION FILE [FILE ...]')

    folder = common.dataset_dir(args.dataset)
    with open(os.path.join(folder, 'info.json')) as f:
        info = json.load(f)
    columns = info['column_names']
    numeric_idx = set(info['num_col_idx'])
    if info['task_type'] == 'regression':
        numeric_idx |= set(info['target_col_idx'])
    numeric = {columns[i] for i in numeric_idx}

    train_path = os.path.join(folder, 'train.csv')
    train = pd.read_csv(train_path)
    kept = retained(train, columns, numeric)
    binning = {c: N_BINS for c in columns if c in numeric and c in kept}
    index, one_way, two_way = marginals(train_path, kept, binning)
    edges = {}
    for col in binning:
        values = pd.to_numeric(train[col], errors='coerce').dropna()
        edges[col] = pd.cut(values, bins=N_BINS, include_lowest=True, duplicates='drop', retbins=True)[1]

    original = scores(train, kept, edges, index, one_way, two_way)
    series = [('original', '', original)]
    for pool, direction, *files in args.inserted:
        series.append((pool, direction, np.concatenate(
            [scores(pd.read_csv(f), kept, edges, index, one_way, two_way) for f in files])))

    p5 = np.percentile(original, 5)
    everything = np.concatenate([s for _, _, s in series])
    bins = np.linspace(everything.min(), everything.max(), HISTOGRAM_BINS + 1)
    histogram, means, above = [], [], []
    for pool, direction, s in series:
        counts = np.histogram(s, bins=bins)[0]
        histogram += [[args.dataset, pool, direction, len(s), i, float(bins[i]), float(bins[i + 1]),
                       int(counts[i])] for i in range(HISTOGRAM_BINS)]
        means.append([args.dataset, pool, direction, float(s.mean())])
        above.append([args.dataset, pool, direction, float(100 * (s >= p5).mean())])

    os.makedirs(args.out, exist_ok=True)
    key = ['dataset', 'pool', 'direction']
    append(os.path.join(args.out, 'likelihood_histograms.csv'),
           key + ['n_tuples', 'bin', 'bin_low', 'bin_high', 'count'], histogram)
    append(os.path.join(args.out, 'likelihood_means.csv'), key + ['mean_likelihood'], means)
    append(os.path.join(args.out, 'likelihood_above_p5.csv'), key + ['pct_above_p5'], above)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
