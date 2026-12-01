# CURATE: Causal Sensitivity Through Diffusion-Based Synthetic Data Augmentation

This repository contains the implementation of the paper *Causal Sensitivity Through Diffusion-Based
Synthetic Data Augmentation*. The full version of the paper is [`CURATE_full_paper.pdf`](CURATE_full_paper.pdf).

## Overview

Could a few additional, plausible observations change a causal conclusion? Given a dataset, a causal
question (treatment, outcome, confounders) and a target range for the average treatment effect (ATE),
CURATE finds a small set of realistic synthetic tuples whose addition moves the estimated ATE into the
target range. The size of that set measures how robust the conclusion is, and the inserted tuples point to
the subpopulations the estimate depends on.

```mermaid
flowchart LR
    D[(Dataset)] --> G["Stage 1: ATE-guided diffusion model<br/>(TabSyn with an influence loss)"]
    G --> P[(Candidate tuples)]
    P --> S["Stage 2: influence-guided<br/>tuple selection"]
    D --> S
    S --> A[("Dataset + a few synthetic tuples,<br/>ATE in the target range")]
```

Stage 1 trains a tabular diffusion model whose samples already lean toward the desired shift of the ATE.
Stage 2 inserts the candidates with the largest influence on the ATE estimate, re-ranking them as it goes,
until the estimate reaches the target range, while the augmented data stays close to the original.

## Results

**A few insertions are enough.** Number of synthetic tuples CURATE inserts to steer the ATE to zero,
compared with the number of real tuples SubCure, a removal-based method, has to delete (CURATE: mean over
100 candidate pools; in parentheses, the share of the dataset):

| Dataset | Size | Treatment and outcome | Original ATE | CURATE inserts | SubCure removes | Time, CURATE / SubCure |
|---|---|---|---|---|---|---|
| COMPAS | 6.2K | charge degree, 2-year recidivism | 0.033 | 48 (0.8%) | 80 (1.3%) | 0.2 s / 8.9 s |
| Twins | 24.0K | heavier twin, 1-year mortality | -0.016 | 166 (0.7%) | 236 (1.0%) | 0.7 s / 43.1 s |
| Adult | 32.6K | marital status, income | 0.314 | 7,536 (23.1%) | 13,090 (40.2%) | 8.5 s / 10,324.1 s |
| Stack Overflow | 38K | higher education, annual salary | 13,237 | 65 (0.2%) | 190 (0.5%) | 0.4 s / 38.7 s |
| ACS | 1.2M | disability status, annual wages | 8,774 | 2,287 (0.2%) | 29,600 (2.5%) | 17.9 s / 14,790.1 s |

On Stack Overflow, 65 synthetic tuples (less than 0.2% of the data) move the estimated effect of higher
education on annual salary from $13,237 to zero. On Adult, 559 synthetic tuples (less than 2%) make the
effect of marital status on income the same for females and non-females (0.40 and 0.26 before, 0.26 and
0.26 after).

**Sensitivity analysis.** With 5% inserted tuples, steering toward an unreachable target in each
direction, the ATE moves beyond its original confidence interval on COMPAS, Twins, Stack Overflow and ACS,
and can even change sign; on Adult it leaves the interval in both directions but keeps its sign.
Candidates from the ATE-guided model (CURATE) shift the ATE further than candidates from vanilla TabSyn
(CURATE-Vanilla) on all datasets.

<p align="center"><img src="images/ate_histograms.png" width="100%" alt="ATE histograms after inserting 5% synthetic tuples"></p>

**Both stages matter.** Tuples from the ATE-guided model move the ATE further than tuples from vanilla
TabSyn under every selection strategy, and CURATE's iterative selection moves it further than a one-shot
greedy ranking and than random selection (Adult and ACS, 100 runs):

<p align="center"><img src="images/budget_curves.png" width="60%" alt="Final ATE as a function of the insertion budget"></p>

## Repository layout

| Path | Content |
|---|---|
| `curate/` | Stage 2: tuple selection (`CURATE`, `CURATEConfig`) and the feasibility check |
| `ATE-Guided-Tabsyn/` | Stage 1: TabSyn with the ATE-guided training mode |
| `datasets/` | the six datasets, their causal queries and the VAE checkpoints ([sources](datasets/README.md)) |
| `examples/` | three small runnable examples |
| `experiments/` | a run script for every experiment of the paper, and a notebook that goes through them |
| `results/` | the result tables of the paper's runs |
| `final_figures/` | the scripts that draw every figure and print every table of the paper from `results/` |
| `tests/` | quick checks of the selection engine |

## Installation

Python 3.10. The selection stage and the examples need only

```bash
pip install "setuptools<81" numpy pandas scipy scikit-learn sdmetrics==0.11.1
```

The full pipeline (stage 1 included) needs `pip install -r requirements.txt`; for GPU training, install the
PyTorch build that matches your CUDA version first ([pytorch.org](https://pytorch.org/get-started/locally/)).

## Quick start

From the repository root (each example runs in seconds on a CPU and writes to `output/examples/`):

```bash
python examples/select_tuples.py       # steer the ATE of COMPAS to zero with tuples from a candidate pool
python examples/check_feasibility.py   # how close the augmented data stays to the original
python examples/close_cate_gap.py      # equalize the effect for White and non-White defendants
python tests/test_engine.py            # quick checks of the selection engine
```

The same selection in Python:

```python
from curate import CURATE, CURATEConfig, load_dataset_config

config = CURATEConfig(**load_dataset_config('.', 'compas'),
                      syn_path='examples/data/compas_pool.csv', target_ate=0.0, epsilon=0.001)
result = CURATE(config).run()
print(result.original_ate, result.final_ate, result.n_selected)   # 0.033 -> 0.0007 with 48 tuples
result.save()   # inserted tuples and augmented dataset, as CSV files under output/
```

Main options of `CURATEConfig`:

| Option | Meaning |
|---|---|
| `target_ate`, `epsilon` | stop when the ATE is within `epsilon` of `target_ate` |
| `max_change` or `max_change_pct` | insertion budget (number of tuples, or share of the dataset); none by default |
| `clustering_threshold` | pools with at least this many candidates (default 500,000) use the clustering procedure |
| `greedy_batch_size` | insertions between two re-rankings of the candidates (default 20) |
| `cate`, `condition_col`, `condition_mapping`, `target_gap` | close the gap between the effects in two groups instead |

## Full pipeline

Stage 1 runs inside `ATE-Guided-Tabsyn/` and needs a GPU. The processed files and the VAE checkpoints of the
six datasets are included, so steps 1 and 2 are only needed for a new dataset (ACS needs one more file first,
see [`datasets/README.md`](datasets/README.md)).

```bash
python process_dataset.py --dataname compas                    # 1. train and test files
cd ATE-Guided-Tabsyn
python -m tabsyn.vae.main --dataname compas                    # 2. VAE
python -m tabsyn.main --dataname compas --mode curate --target_ate 0.0     # 3. ATE-guided diffusion model
python -m tabsyn.sample --dataname compas --mode curate --target_ate 0.0 \
    --save_path synthetic/compas_curate_ate_0.0000_sample_000.csv          # 4. a pool of candidate tuples
cd ..
```

`--mode vanilla` trains and samples vanilla TabSyn instead (the CURATE-Vanilla pools), and
`--mode curate --cate` trains toward closing the gap between the two subgroups defined in
`datasets/<name>/info.json`. For more pools, repeat step 4 with another `--sampling_seed` and file number.
Stage 2 then runs on a sampled pool as in the quick start, with `syn_path` set to the pool file.

## Experiments and figures

[`results/`](results/README.md) holds, for every experiment of the paper, the result tables of all its runs.
[`final_figures/`](final_figures/README.md) draws every figure and prints every table of the paper from them:

```bash
python final_figures/make_all.py      # needs matplotlib; writes the figures to final_figures/out/
python final_figures/make_tables.py   # prints the tables
```

[`experiments/`](experiments/README.md) has a run script for every experiment, and the notebook
[`run_experiments.ipynb`](experiments/run_experiments.ipynb) explains how to run each of them on your own
candidate pools.

The result tables are those of the runs reported in the paper, so the figure scripts reproduce the paper's
figures. Only a few small candidate pools of these runs are included (`examples/data/` and
`experiments/RQ2_optimal_solution/pools/`); the others are too large. Stage 1 (training and sampling) is
stochastic, so re-running the pipeline gives numbers close to, but not identical with, the reported ones.

## Acknowledgements

Stage 1 is built on [TabSyn](https://github.com/amazon-science/tabsyn), whose license and notice are kept in
`ATE-Guided-Tabsyn/`. The datasets keep the terms of their sources
([`datasets/README.md`](datasets/README.md)).
