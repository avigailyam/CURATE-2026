# Figures and tables

Every figure and table of the paper is produced from the result tables in `results/`. From the repository
root:

```bash
python final_figures/make_all.py         # all figures, written to final_figures/out/
python final_figures/ate_histograms.py   # a single figure script
python final_figures/make_tables.py      # prints the tables (--table NAME for one)
```

Figure numbers refer to the full version of the paper.

| Script | Output in `out/` | Figure |
|---|---|---|
| `ate_histograms.py` | `ate_histograms.pdf` | 1: ATE after inserting 5% synthetic tuples |
| `downstream.py` | `downstream.pdf`, `downstream_all_models.pdf` | 2, 11: downstream prediction on the augmented data |
| `cate_subgroups.py` | `cate_subgroups.pdf` | 3: subgroup ATE before and after |
| `insertion_budget.py` | `insertion_budget.pdf` | 4: selection time and ATE change per insertion budget |
| `budget_curves.py` | `budget_curves.pdf`, `budget_curves_all_datasets.pdf` | 5, 13: candidate pools and selection strategies |
| `greedy_vs_clustering.py` | `greedy_vs_clustering.pdf`, `greedy_vs_clustering_pool_size_{inserted,time}.pdf`, `greedy_vs_clustering_granularity_{inserted,time}.pdf` | 6, 15-18: greedy and clustering selection |
| `pool_size.py` | `pool_size.pdf`, `pool_size_inserted.pdf`, `pool_size_time.pdf` | 7, 20, 21: candidate pool size |
| `target_sweep.py` | `target_sweep.pdf`, `target_sweep_inserted.pdf`, `target_sweep_time.pdf` | 8, 22, 23: target ATE |
| `feasibility_vs_target.py` | `feasibility_vs_target.pdf`, `feasibility_vs_target_all.pdf` | 9, 24: feasibility distance per target |
| `likelihood.py` | `likelihood.pdf` | 10: likelihood of the inserted tuples |
| `training_time.py` | `training_time.pdf` | 12: training time and epochs |
| `granularity.py` | `granularity.pdf` | 14: granularity |
| `alt_estimators.py` | `alt_estimators.pdf` | 19: alternative ATE estimators |
| `feasibility_tolerance.py` | `feasibility_tolerance.pdf` | 25: feasibility tolerance |
| `case_study_german_credit.py` | `case_study_rq1.pdf`, `case_study_selection.pdf`, `case_study_budget_pool_target.pdf` | 26-28: German Credit case study |

`style.py` holds the shared sizes and colours. The figures were drawn with matplotlib 3.10; other versions
can change the spacing slightly.
