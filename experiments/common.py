"""Settings shared by the experiments: datasets, default targets (Table 1 of the paper), file names of the
candidate pools written by stage 1, and the ATE with its 95% confidence interval."""
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from curate import load_dataset_config  # noqa: E402
from curate.ate import LinearATEModel  # noqa: E402

DATASETS = ['compas', 'twins', 'adult', 'stackoverflow', 'acs']
CASE_STUDY = 'german_credit'
DISPLAY_NAME = {'compas': 'COMPAS', 'twins': 'Twins', 'adult': 'Adult', 'stackoverflow': 'Stack Overflow',
                'acs': 'ACS', 'german_credit': 'German Credit'}

TARGET = {d: 0.0 for d in DATASETS + [CASE_STUDY]}
EPSILON = {'compas': 0.001, 'twins': 0.001, 'adult': 0.01, 'stackoverflow': 100.0, 'acs': 500.0,
           'german_credit': 0.01}

SUBGROUP_QUERY = {
    'compas': dict(condition_col='race', condition_mapping={'Caucasian': 1, 'else': 0},
                   groups=('non_white', 'white')),
    'adult': dict(condition_col='sex', condition_mapping={'Female': 0, 'Male': 1},
                  groups=('female', 'non_female'),
                  confounders=['age', 'education.num', 'hours.per.week', 'occupation', 'sex'],
                  categorical_cols=['occupation', 'sex'], complete_rows=True),
}
FEASIBILITY_COLUMNS = {'adult': ['age', 'sex', 'race', 'education.num', 'marital.status', 'income']}

SYNTHETIC_DIR = os.path.join(REPO_ROOT, 'ATE-Guided-Tabsyn', 'synthetic')


def dataset_dir(dataset):
    return os.path.join(REPO_ROOT, 'datasets', dataset)


def query(dataset):
    """Causal query of a dataset as CURATEConfig keyword arguments (original data file, treatment, outcome,
    confounders, value mappings), read from datasets/<dataset>/info.json."""
    return load_dataset_config(REPO_ROOT, dataset)


def pool_path(dataset, sample, trained_target=None):
    """Candidate pool number `sample` written by stage 1 (tabsyn.sample): from vanilla TabSyn when
    trained_target is None, otherwise from the ATE-guided model trained toward trained_target."""
    if trained_target is None:
        name = f'{dataset}_vanilla_sample_{sample:03d}.csv'
    else:
        name = f'{dataset}_curate_ate_{trained_target:.4f}_sample_{sample:03d}.csv'
    return os.path.join(SYNTHETIC_DIR, name)


def cate_pool_path(dataset, sample):
    """Candidate pool number `sample` of the model trained to close the dataset's CATE gap."""
    return os.path.join(SYNTHETIC_DIR, f'{dataset}_curate_cate_sample_{sample:03d}.csv')


def encode(df, q, reference_columns=None):
    """(X, T, Y) of a dataset for the query `q` (from `query`), encoded as the selection engine does."""
    cols = q['confounders'] + [q['treatment'], q['outcome']]
    df = df.replace(' ?', np.nan).dropna(subset=cols).reset_index(drop=True)
    X, T = df[q['confounders']].copy(), df[q['treatment']].copy()
    outcome_mapping = q.get('outcome_mapping')
    if outcome_mapping is not None:
        other = outcome_mapping.get('else')
        Y = df[q['outcome']].astype(str).str.strip().apply(
            lambda v: outcome_mapping.get(v, other if other is not None else np.nan))
        Y = pd.to_numeric(Y, errors='coerce')
    else:
        Y = pd.to_numeric(df[q['outcome']], errors='coerce')
    treatment_mapping = q.get('treatment_mapping')
    if treatment_mapping:
        other = treatment_mapping.get('else')
        T = T.astype(str).str.strip().str.upper()
        T = T.apply(lambda v: treatment_mapping.get(v, other)) if other is not None else T.map(treatment_mapping)
    T = pd.to_numeric(T, errors='coerce').astype(float)
    if q.get('categorical_cols'):
        X = pd.get_dummies(X, columns=q['categorical_cols'], drop_first=False).astype(float)
    if reference_columns is not None:
        for col in reference_columns:
            if col not in X.columns:
                X[col] = 0.0
        X = X[reference_columns]
    return X, T, Y


def ate_ci(df, q, alpha=0.05):
    """ATE of a dataset (OLS adjustment for the confounders) and its (1 - alpha) confidence interval."""
    model = LinearATEModel(*encode(df, q))
    low, high = model.ci(alpha=alpha)
    return float(model.ate), float(low), float(high)


def drop_page_cache(paths):
    """Evict files from the operating system's page cache (Linux), so that timed runs start from a cold read."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass
