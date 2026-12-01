"""Feasibility check: the augmented dataset must stay close to the original one.

For every column and every pair of columns, the distance between the two datasets is one minus the
similarity score of the sdmetrics quality report (KS or total variation for a column; correlation or
contingency similarity for a pair). The feasibility distance is the largest of these distances, and the
check passes when it is at most the tolerance delta.

    check = FeasibilityCheck('datasets/compas/train.csv', 'datasets/compas/info.json')
    passed, distance = check(result.dataset_after, delta=0.15)
"""
import json
import warnings

import pandas as pd
from sdmetrics.reports.single_table import QualityReport


def column_types(info_path, columns):
    """Type of each column ('numerical' or 'categorical') from a dataset's info.json."""
    with open(info_path) as f:
        info = json.load(f)
    names = info['column_names']
    numerical = list(info['num_col_idx'])
    categorical = list(info['cat_col_idx'])
    target = list(info.get('target_col_idx', []))
    if info.get('task_type') == 'regression':
        numerical += target
    else:
        categorical += target
    types = {names[i]: 'numerical' for i in numerical}
    types.update({names[i]: 'categorical' for i in categorical})
    missing = [c for c in columns if c not in types]
    if missing:
        raise KeyError(f'columns missing from {info_path}: {missing}')
    return {c: types[c] for c in columns}


def _as_categories(series):
    """String categories in one spelling: 1, 1.0 and '1' all become '1'."""
    coerced = pd.to_numeric(series, errors='coerce')
    if coerced.notna().sum() == series.notna().sum():
        return coerced.map(lambda v: v if pd.isna(v)
                           else (str(int(v)) if float(v).is_integer() else str(float(v))))
    return series.map(lambda v: v if pd.isna(v) else str(v))


def _normalize(df, types):
    df = df.copy()
    for c in df.columns:
        if types[c] == 'numerical':
            df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
        else:
            df[c] = _as_categories(df[c])
    return df


class FeasibilityCheck:
    """Prepared once per original dataset, then called on each augmented dataset."""

    def __init__(self, original, info_path, columns=None):
        """original: CSV path or DataFrame; columns: optional subset of columns to compare."""
        original = pd.read_csv(original) if isinstance(original, str) else original
        if columns is not None:
            original = original[list(columns)]
        self.columns = original.columns.tolist()
        self.types = column_types(info_path, self.columns)
        self.metadata = {'columns': {c: {'sdtype': self.types[c]} for c in self.columns}}
        self.reference = _normalize(original, self.types)

    def distance(self, augmented):
        """Feasibility distance of an augmented dataset (extra columns are ignored)."""
        after = _normalize(augmented[self.columns], self.types)
        report = QualityReport()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            report.generate(self.reference, after, self.metadata, verbose=False)
        shapes = report.get_details('Column Shapes')['Score']
        trends = report.get_details('Column Pair Trends')['Score']
        return float(max(1 - shapes.min(), 1 - trends.min()))

    def __call__(self, augmented, delta=0.15):
        """Returns (passed, distance)."""
        distance = self.distance(augmented)
        return distance <= delta, distance
