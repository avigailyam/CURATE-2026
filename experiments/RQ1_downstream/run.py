# Adapted from TabSyn's eval/mle/mle.py (https://github.com/amazon-science/tabsyn). TabSyn's license: Apache-2.0.
"""Downstream prediction (Figures 2 and 11): models trained on the original training data, or on it plus the
tuples inserted by sensitivity-analysis runs, scored on the test split. --tune searches the hyperparameters.

    python experiments/RQ1_downstream/run.py --dataset compas --pool ate_guided --direction up --inserted FILE
"""
import argparse
import csv
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from experiments import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, 'runs')
COLUMNS = ['dataset', 'pool', 'direction', 'run', 'model', 'roc_auc', 'rmse']
MODELS = {   # name: (classifier, regressor, hyperparameter grid)
    'AdaBoost': (AdaBoostClassifier, AdaBoostRegressor, {'n_estimators': [10, 50, 100, 200]}),
    'MLP': (MLPClassifier, MLPRegressor, {'hidden_layer_sizes': [(100,), (200,), (100, 100)],
                                          'max_iter': [50, 100], 'alpha': [0.0001, 0.001]}),
    'RandomForest': (RandomForestClassifier, RandomForestRegressor,
                     {'max_depth': [8, 16, None], 'min_samples_split': [2, 4, 8],
                      'min_samples_leaf': [1, 2, 4, 8], 'n_jobs': [-1]}),
    'XGBoost': (XGBClassifier, XGBRegressor,
                {'n_estimators': [10, 50, 100], 'min_child_weight': [1, 10], 'max_depth': [5, 10, 20],
                 'gamma': [0.0, 1.0], 'nthread': [-1], 'tree_method': ['hist']}),
}


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def build(name, param, regression, device):
    param = {k: tuple(v) if isinstance(v, list) else v for k, v in param.items()}
    if name == 'XGBoost':
        param.update(objective='reg:squarederror' if regression else 'binary:logistic', device=device)
    return MODELS[name][regression](**param)


def features(data, info, label_encoder=None, encoders=None, cmax=None, cmin=None):
    """Feature matrix and target of a table, with the encoders and the scaling fitted on the training table."""
    columns = []
    encoders = encoders or {}
    for idx in range(len(info['num_col_idx'] + info['cat_col_idx'] + info['target_col_idx'])):
        col = data[:, idx]
        if idx in info['target_col_idx']:
            if info['task_type'] != 'regression':
                if not label_encoder:
                    label_encoder = LabelEncoder().fit(col)
                target = label_encoder.transform(col)
            else:
                target = col.astype(np.float32)
            continue
        if idx in info['num_col_idx']:
            col = col.astype(np.float32)
            if cmin is None:
                cmin = col.min()
            if cmax is None:
                cmax = col.max()
            if cmin >= 0 and cmax >= 1e3:
                feature = np.log(np.maximum(col, 1e-2))
            else:
                feature = (col - cmin) / (cmax - cmin) * 5
        elif idx in info['cat_col_idx']:
            col = col.reshape(-1, 1)
            if idx in encoders:
                feature = encoders[idx].transform(col)
            else:
                encoders[idx] = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                feature = encoders[idx].fit_transform(col)
        columns.append(feature)
    return np.column_stack(columns), target, label_encoder, encoders, cmax, cmin


def weighted_f1(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    classes = list(report.keys())[:-3]
    proportion = [report[c]['support'] / len(y_true) for c in classes]
    return np.sum([report[c]['f1-score'] * (1 - p) / (len(classes) - 1) for c, p in zip(classes, proportion)])


def tuning_score(model, X, y, regression):
    """R2 for regression; the mean of binary F1, weighted F1 and AUROC for classification."""
    predicted = model.predict(X)
    if regression:
        return r2_score(y, predicted)
    return (f1_score(y, predicted, average='binary') + weighted_f1(y, predicted)
            + roc_auc_score(y, model.predict_proba(X)[:, 1])) / 3


def tune(train, info, device):
    """Best hyperparameters of every model by grid search, one ninth of the training table held out."""
    regression = info['task_type'] == 'regression'
    X, y = features(train, info)[:2]
    order = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(order)
    held_out, rest = order[:int(len(X) / 9)], order[int(len(X) / 9):]
    best = {}
    for name, (_, _, grid) in MODELS.items():
        candidates = list(ParameterGrid(grid))
        scores = [tuning_score(build(name, param, regression, device).fit(X[rest], y[rest]),
                               X[held_out], y[held_out], regression) for param in candidates]
        best[name] = candidates[int(np.argmax(scores))]
        model = build(name, best[name], regression, device).fit(X[rest], y[rest])
        score = tuning_score(model, X[held_out], y[held_out], regression)
        print(f'{name}: {best[name]}, held-out score {score:.4f}')
    return best


def evaluate(train, test, info, params, device):
    """AUROC or RMSE on the test table of every model in params, trained on the training table."""
    regression = info['task_type'] == 'regression'
    train_X, train_y, *fitted = features(train, info)
    test_X, test_y = features(test, info, *fitted)[:2]
    scores = {}
    for name, param in params.items():
        model = build(name, param, regression, device).fit(train_X, train_y)
        if regression:
            scores[name] = float(np.sqrt(mean_squared_error(test_y, model.predict(test_X))))
        else:
            scores[name] = roc_auc_score(test_y, model.predict_proba(test_X)[:, 1])
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--tune', action='store_true',
                   help='grid search on the training split; writes best_params.json')
    p.add_argument('--inserted', nargs='+', help='inserted tuples of the runs, one CSV file each '
                                                 '(default: the original training data alone)')
    p.add_argument('--pool', choices=['ate_guided', 'vanilla'])
    p.add_argument('--direction', choices=['up', 'down'])
    p.add_argument('--runs', type=int, default=10, help='runs on the original training data')
    p.add_argument('--first_run', type=int, default=0, help='index of the first run')
    p.add_argument('--seed', type=int, help='random seed of the first run (default: its index)')
    p.add_argument('--params', default=os.path.join(HERE, 'best_params.json'))
    p.add_argument('--device', default='cpu', help='XGBoost device')
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()
    if args.inserted and not (args.pool and args.direction):
        p.error('--inserted needs --pool and --direction')
    warnings.simplefilter('ignore', ConvergenceWarning)

    folder = common.dataset_dir(args.dataset)
    with open(os.path.join(folder, 'info.json')) as f:
        info = json.load(f)
    columns = info['column_names']
    train = pd.read_csv(os.path.join(folder, 'train.csv'))
    os.makedirs(args.out, exist_ok=True)

    if args.tune:
        path = os.path.join(args.out, 'best_params.json')
        params = {}
        if os.path.exists(path):
            with open(path) as f:
                params = json.load(f)
        params[args.dataset] = tune(train[columns].to_numpy(), info, args.device)
        with open(path, 'w') as f:
            json.dump(params, f, indent=1)
        print(f'wrote {path}')
        return

    with open(args.params) as f:
        params = json.load(f)[args.dataset]
    test = pd.read_csv(os.path.join(folder, 'test.csv'))[columns].to_numpy()
    pool, direction = (args.pool, args.direction) if args.inserted else ('original', '')
    table = os.path.join(args.out, 'downstream_runs.csv')
    regression = info['task_type'] == 'regression'
    for i, path in enumerate(args.inserted or [None] * args.runs):
        data = train if path is None else pd.concat([train, pd.read_csv(path)], ignore_index=True)
        np.random.seed(i + (args.first_run if args.seed is None else args.seed))
        scores = evaluate(data[columns].to_numpy(), test, info, params, args.device)
        append(table, COLUMNS, [[args.dataset, pool, direction, args.first_run + i, name,
                                 *(('', scores[name]) if regression else (scores[name], ''))]
                                for name in MODELS if name in scores])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
