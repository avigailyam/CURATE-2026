"""Alternative ATE estimators (Figure 19): the ATE under OLS, the doubly robust learner (DR) and double
machine learning (DML), on the original data or, with --augmented, on the augmented data of steering runs.

    python experiments/RQ4_alternative_ATE_estimators/run.py --dataset compas --augmented FILE
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from econml.dr import LinearDRLearner
from econml.sklearn_extensions.linear_model import WeightedLassoCV
from sklearn.linear_model import LogisticRegressionCV

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from experiments import common  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
SEED = 42
ALPHA = 0.05


def append(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def outcome_model():
    return WeightedLassoCV(random_state=SEED)


def treatment_model():
    return LogisticRegressionCV(random_state=SEED, max_iter=1000)


def effect(estimator, X, T, Y):
    """Fit an econml estimator with the confounders as controls; its constant effect and confidence interval."""
    estimator.fit(Y.values, T.values, X=None, W=X.values)
    low, high = estimator.effect_interval(X=None, alpha=ALPHA)
    return tuple(float(np.ravel(v)[0]) for v in (estimator.effect(X=None), low, high))


def dr(X, T, Y):
    return effect(LinearDRLearner(model_regression=outcome_model(), model_propensity=treatment_model(), cv=2,
                                  random_state=SEED), X, T, Y)


def dml(X, T, Y):
    return effect(LinearDML(model_y=outcome_model(), model_t=treatment_model(), discrete_treatment=True, cv=2,
                            random_state=SEED), X, T, Y)


def estimates(df, q, reference_columns=None):
    """(estimator, ATE, CI low, CI high) of a dataset for the three estimators."""
    X, T, Y = common.encode(df, q, reference_columns)
    return [('OLS', *common.ate_ci(df, q, ALPHA)), ('DR', *dr(X, T, Y)), ('DML', *dml(X, T, Y))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=common.DATASETS + [common.CASE_STUDY])
    p.add_argument('--augmented', nargs='+', help='augmented datasets of the steering runs, one CSV file each')
    p.add_argument('--first_run', type=int, default=0, help='index of the first file')
    p.add_argument('--target', type=float)
    p.add_argument('--epsilon', type=float)
    p.add_argument('--out', default=RUNS_DIR)
    args = p.parse_args()

    target = common.TARGET[args.dataset] if args.target is None else args.target
    epsilon = common.EPSILON[args.dataset] if args.epsilon is None else args.epsilon
    q = common.query(args.dataset)
    original = pd.read_csv(q['ori_path'])
    os.makedirs(args.out, exist_ok=True)

    if not args.augmented:
        table = os.path.join(args.out, 'initial_estimates.csv')
        append(table, ['dataset', 'estimator', 'ate', 'ci_low', 'ci_high', 'target_ate', 'epsilon'],
               [[args.dataset, *row, target, epsilon] for row in estimates(original, q)])
    else:
        table = os.path.join(args.out, 'final_estimates.csv')
        reference_columns = list(common.encode(original, q)[0].columns)
        for run, path in enumerate(args.augmented, args.first_run):
            append(table, ['dataset', 'estimator', 'run', 'ate', 'ci_low', 'ci_high'],
                   [[args.dataset, name, run, *values]
                    for name, *values in estimates(pd.read_csv(path, low_memory=False), q, reference_columns)])
    print(f'wrote {table}')


if __name__ == '__main__':
    main()
