"""Feasibility distance of the augmented COMPAS dataset written by select_tuples.py (run that first):
the largest distance between the original and the augmented data over all columns and column pairs.

    python examples/check_feasibility.py
"""
import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from curate.feasibility import FeasibilityCheck  # noqa: E402

DATA = os.path.join(REPO_ROOT, 'datasets', 'compas')
AUGMENTED = os.path.join(REPO_ROOT, 'output', 'examples', 'compas_dataset_after.csv')


def main():
    check = FeasibilityCheck(os.path.join(DATA, 'train.csv'), os.path.join(DATA, 'info.json'))
    passed, distance = check(pd.read_csv(AUGMENTED), delta=0.15)
    print(f'feasibility distance {distance:.4f}: {"passes" if passed else "fails"} at delta = 0.15')


if __name__ == '__main__':
    main()
