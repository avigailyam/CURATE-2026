# Results

The result tables of the runs reported in the paper: one folder per experiment, one row per run. The scripts
in `final_figures/` draw the paper's figures and print its tables from these files.

Columns used throughout: `dataset`; `pool` (`ate_guided`: candidates sampled from the ATE-guided model,
`vanilla`: from vanilla TabSyn); `direction` (`up` or `down`); `run` (index of the candidate pool); times in
seconds. Figure and table numbers refer to the full version of the paper.

| Folder | In the paper | Tables |
|---|---|---|
| `RQ1_moving_ATE` | sensitivity analysis, Figure 1 and Table 1 | `ate_runs.csv`: ATE and its 95% confidence interval after inserting 5% tuples; `original_ate.csv` |
| `RQ1_outlier` | outlier detection, Tables 2 and 7 | `outlier_runs.csv`: percentage of the tuples inserted in each run of the sensitivity analysis that a random detector, Isolation Forest, KNN and LOF flag |
| `RQ1_likelihood` | likelihood of the inserted tuples, Figure 10 and Table 6 | `likelihood_histograms.csv` (60 bins), `likelihood_means.csv`; `likelihood_above_p5.csv`: percentage of tuples at or above the 5th percentile of the original scores |
| `RQ1_downstream` | downstream prediction, Figures 2 and 11 | `downstream_runs.csv`: AUROC or RMSE of four models trained on the original data (`pool = original`) and on the augmented data |
| `RQ1_CATE` | subgroup ATE consistency, Figure 3 and Tables 8 and 9 | `cate_before.csv`, `cate_runs.csv`: ATE of each subgroup before and after, and the tuples inserted; `subpopulations.csv`: the cells of Tables 8 and 9 |
| `RQ2_all_datasets` | steering quality, Table 3 | `curate_runs.csv`: inserted tuples, final ATE with its 95% confidence interval and selection time of each run (`method`: `curate`, `curate_vanilla`); `baselines.csv`, `m_values.csv`: the table's cells for CURATE-SCODED, SubCure and the M-value |
| `RQ2_optimal_solution` | comparison with the optimal solution, Table 11 | `optimal_runs.csv`: size of CURATE's insertion set and of the smallest one, per instance size and candidate pool |
| `RQ3_training_time` | training time, Figure 12 and Tables 4 and 10 | `training_runs.csv`: minutes and epochs of each training run (`config`: `vanilla`, `curate_up`, `curate_down`) |
| `RQ3_runtime_breakdown` | runtime breakdown, Table 5 | `stage_times.csv`: VAE training, computing q_D and sampling one candidate pool; `feasibility_runs.csv`: the feasibility check of each CURATE solution of `RQ2_all_datasets` |
| `RQ3_insertion_budget` | insertion budget, Figure 4 | `budget_curves.csv`: selection time, ATE change and feasibility per budget |
| `RQ4_baselines` | candidate pools and selection strategies, Figures 5 and 13 | `budget_curves.csv`: ATE per budget for the methods `curate`, `one_shot` and `random` |
| `RQ4_change_granularity` | granularity, Figure 14 | `granularity_curves.csv` |
| `RQ4_greedy_vs_clustering` | greedy and clustering selection, Figures 6 and 15-18 | `pool_size_runs.csv`, `granularity_runs.csv` |
| `RQ4_alternative_ATE_estimators` | DR and DML estimators, Figure 19 | `initial_estimates.csv`, `final_estimates.csv` |
| `RQ4_pool_target_tolerance` | pool size, target ATE and feasibility tolerance, Figures 7-9 and 20-25 | `pool_size_runs.csv`; `target_runs.csv`: inserted tuples per target; `target_protocol_runs.csv` and `target_attempts.csv`: stage times and the feasibility distance of every attempt; `tolerance_runs.csv` |

In `RQ4_pool_target_tolerance`, the target sweep was run in two separate series with different candidate
pools: `target_runs.csv` (Figures 8 and 22) is one, and `target_protocol_runs.csv` and `target_attempts.csv`
(Figures 9, 23 and 24) are the other; a `run` number does not refer to the same pool in both.

The `german_credit` rows belong to the case study of the full version (Figures 26-28, Table 12).
