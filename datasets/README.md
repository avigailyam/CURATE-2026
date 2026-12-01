# Datasets

Each folder holds the raw file(s), `info.json` (column roles and the causal query: treatment, outcome,
confounders), the processed train and test files written by `python process_dataset.py --dataname <name>`,
and a trained VAE checkpoint (`<name>/vae_ckpt/`).

| Dataset | Source | Terms |
|---|---|---|
| `compas` | ProPublica, "How We Analyzed the COMPAS Recidivism Algorithm", 2016 | no licence stated by the source |
| `twins` | National Center for Health Statistics (NCHS), linked birth and infant death records, as prepared by Louizos et al., "Causal Effect Inference with Deep Latent-Variable Models", NeurIPS 2017 | NCHS data use rules |
| `adult` | Becker and Kohavi, "Adult", UCI Machine Learning Repository, 1996, doi:10.24432/C5XW20 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `stackoverflow` | Stack Overflow Developer Survey 2018 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| `acs` | American Community Survey, U.S. Census Bureau | terms of the source |
| `german_credit` | Hofmann, "Statlog (German Credit Data)", UCI Machine Learning Repository, 1994, doi:10.24432/C5NC77 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Changes to the source files: `german_credit`, `twins`, `stackoverflow` and `acs` are the preprocessed,
numerically coded files of the SubCure benchmark ("Stress-Testing Causal Claims via Cardinality Repairs");
`compas_clean.csv` is derived from the raw `compas.csv` by `process_dataset.py`; the processed Adult files
(`train.csv`, `test.csv`) add a header to the UCI files and label the missing occupation of respondents who
never worked as `Not-working`.

The `stackoverflow` files contain information from the Stack Overflow Developer Survey 2018, which is made
available here under the Open Database License (ODbL); any rights in individual contents of the database
are licensed under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/).

`acs/vae_ckpt/train_z.npy` is not included because of its size. Create it with
`python -m tabsyn.vae.regenerate_train_z --dataname acs`, run inside `ATE-Guided-Tabsyn/`.
