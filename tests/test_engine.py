"""Quick checks of the selection engine on the small COMPAS pool of examples/data.

    python -m pytest tests     (or: python tests/test_engine.py)
"""
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from curate import CURATE, CURATEConfig, load_dataset_config  # noqa: E402

POOL = os.path.join(REPO_ROOT, 'examples', 'data', 'compas_pool.csv')
OUT = tempfile.mkdtemp(prefix='curate_tests_')


def run(**overrides):
    kwargs = dict(load_dataset_config(REPO_ROOT, 'compas'), syn_path=POOL, target_ate=0.0,
                  epsilon=0.001, output_dir=OUT)
    kwargs.update(overrides)
    return CURATE(CURATEConfig(**kwargs)).run()


def test_greedy_reaches_target():
    result = run()
    assert abs(result.final_ate) <= 0.001
    assert 0 < result.n_selected < 200


def test_clustering_reaches_target():
    result = run(clustering_threshold=0)
    assert abs(result.final_ate) <= 0.001


def test_deterministic():
    a, b = run(), run()
    assert a.n_selected == b.n_selected and a.final_ate == b.final_ate


def test_budget_is_respected():
    result = run(max_change=10)
    assert result.n_selected <= 10


def test_feasibility_distance_is_small():
    from curate.feasibility import FeasibilityCheck
    data = os.path.join(REPO_ROOT, 'datasets', 'compas')
    check = FeasibilityCheck(os.path.join(data, 'train.csv'), os.path.join(data, 'info.json'))
    passed, distance = check(run().dataset_after, delta=0.15)
    assert passed and 0 <= distance < 0.05


if __name__ == '__main__':
    for name, test in sorted(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'{name}: ok')
