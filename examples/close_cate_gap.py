"""Close the gap between the effect of charge degree on recidivism for White and non-White
defendants in COMPAS (a CATE gap) by inserting synthetic tuples.

    python examples/close_cate_gap.py
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig, load_dataset_config  # noqa: E402


def main():
    config = CURATEConfig(
        **load_dataset_config(REPO_ROOT, 'compas'),
        syn_path=os.path.join(REPO_ROOT, 'examples', 'data', 'compas_cate_pool.csv'),
        cate=True,
        condition_col='race',
        condition_mapping={'Caucasian': 1, 'else': 0},
        target_gap=0.0,
        epsilon=0.0005,
        max_change_pct=0.20,
        output_dir=os.path.join(REPO_ROOT, 'output', 'examples'),
        output_prefix='compas_cate',
    )
    result = CURATE(config).run()
    result.save()
    print(f'CATE gap {result.original_gap:.4f} -> {result.final_gap:.4f} '
          f'after inserting {result.n_selected} synthetic tuples')


if __name__ == '__main__':
    main()
