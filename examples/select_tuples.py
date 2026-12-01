"""Steer the ATE of COMPAS (effect of charge degree on two-year recidivism) to zero by inserting
synthetic tuples from a candidate pool, and save the augmented dataset.

    python examples/select_tuples.py
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig, load_dataset_config  # noqa: E402

OUTPUT_DIR = os.path.join(REPO_ROOT, 'output', 'examples')


def main():
    config = CURATEConfig(
        **load_dataset_config(REPO_ROOT, 'compas'),
        syn_path=os.path.join(REPO_ROOT, 'examples', 'data', 'compas_pool.csv'),
        target_ate=0.0,
        epsilon=0.001,
        output_dir=OUTPUT_DIR,
        output_prefix='compas',
    )
    result = CURATE(config).run()
    result.save()
    print(f'ATE {result.original_ate:.4f} -> {result.final_ate:.4f} '
          f'after inserting {result.n_selected} synthetic tuples')
    print(f'augmented dataset written to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
