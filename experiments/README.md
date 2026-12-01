# Experiments

One script per experiment of the paper, and a notebook, [`run_experiments.ipynb`](run_experiments.ipynb), that
goes through them one by one.

Every experiment works on candidate pools sampled from a trained model. Except for a few small ones, the pools
of the paper's runs are not included, so train the model of a dataset and sample pools first (main README,
"Full pipeline"). The
experiments of the selection stage can be tried right away on the two small COMPAS pools in `examples/data/`,
as the notebook does.

| Script | Experiment | In the paper |
|---|---|---|
| `RQ1_moving_ATE/run.py` | sensitivity analysis | Figure 1 |
| `RQ1_outlier/run.py` | outlier detection on the inserted tuples | Tables 2 and 7 |
| `RQ1_likelihood/run.py` | likelihood of the inserted tuples | Figure 10, Table 6 |
| `RQ1_downstream/run.py` | downstream prediction | Figures 2 and 11 |
| `RQ1_CATE/run.py` | subgroup ATE consistency | Figure 3 |
| `RQ2_all_datasets/run.py` | steering quality | Table 3 |
| `RQ2_optimal_solution/run.py` | comparison with the optimal solution | Table 11 |
| `RQ3_training_time/run.py` | training time | Figure 12, Tables 4 and 10 |
| `RQ3_runtime_breakdown/run.py` | runtime of each stage | Table 5 |
| `RQ3_insertion_budget/run.py` | insertion budget | Figure 4 |
| `RQ4_baselines/run.py` | candidate pools and selection strategies | Figures 5 and 13 |
| `RQ4_change_granularity/run.py` | granularity | Figure 14 |
| `RQ4_greedy_vs_clustering/run.py` | greedy selection vs. clustering | Figures 6 and 15-18 |
| `RQ4_alternative_ATE_estimators/run.py` | DR and DML estimators | Figure 19 |
| `RQ4_pool_target_tolerance/run.py` | pool size, target ATE and feasibility tolerance | Figures 7-9 and 20-25 |

Each script takes the dataset and the candidate pools as parameters (`--help` lists them) and writes a table
with the columns of the corresponding table in [`results/`](../results/README.md) to a `runs` folder next to it.
`common.py` holds the shared settings. Three scripts need extra packages (`requirements-experiments.txt`).
The two candidate pools that the comparison with the optimal solution draws from are in
`RQ2_optimal_solution/pools/`.
