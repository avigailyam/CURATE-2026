"""Draw every figure of the paper into final_figures/out/.

    python final_figures/make_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    'ate_histograms.py', 'downstream.py', 'cate_subgroups.py', 'insertion_budget.py', 'budget_curves.py',
    'greedy_vs_clustering.py', 'pool_size.py', 'target_sweep.py', 'feasibility_vs_target.py',
    'likelihood.py', 'training_time.py', 'granularity.py', 'alt_estimators.py', 'feasibility_tolerance.py',
    'case_study_german_credit.py',
]


def main():
    for script in SCRIPTS:
        print(script, flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)


if __name__ == '__main__':
    main()
