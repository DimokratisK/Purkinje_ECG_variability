# Labels

The short labels that the paper, the scripts and their reports use. Paths are relative to the repository's root.

| Label | Plain name | What it is | Files |
|---|---|---|---|
| R28 | reference beat | case 01 with a fast endocardial layer and the five fascicular sites, no Purkinje network; the surrogate re-times its saved potentials | `healthy_01_5pt/run_sept2/` |
| the surrogate | activation-shift surrogate | a graph eikonal model on R28's mesh gives a network's activation; R28's potentials are shifted node by node by the change of activation and the leads re-summed (the paper's Section II-D; scripts call it the virtual test) | `Purkinje/scripts/virtual_test.py`, `Purkinje/scripts/search_network.py` |
| seed-1 search | one-seed search | 512 setups, each grown from seed 1 and scored by the surrogate (the scripts' part b) | `Purkinje/search_b/` |
| run_b's setup | one-seed setup | the seed-1 search's best setup, tuned on seed 1 | `Purkinje/search_b/search_b.json` |
| run_b | the seed-1 network and its beat | run_b's setup grown from seed 1, and its full beat | `Purkinje/case01_b/`, `Purkinje/run_b/` |
| seed-robust search | ten-seed search | 512 setups, each grown from seeds 1-10, ranked by the median over the seeds (the scripts' part robust) | `Purkinje/robust/` |
| case 413 | ten-seed setup | the seed-robust search's best setup (its case number in that search) | `Purkinje/robust/robust.json`, `Purkinje/robust/networks/` |
| E1 | one-seed ensemble | full beats of run_b's setup on seeds 1-10 (its seed 1 is run_b) | `Purkinje/ensemble_E1/` |
| E2 | ten-seed ensemble | full beats of case 413 on seeds 1-10 | `Purkinje/ensemble_E2/` |
| check E | ECG agreement test | the same pass and fail on the seven criteria, QRS durations within 5 ms, and a median 12-lead correlation of at least 0.95 over 0-130 ms | `Purkinje/scripts/search_network.py`, `Purkinje/scripts/ensemble.py` |
| the seed's share | variance split | the share of each measure's variance that the seed decides (law of total variance, one-way variance components) over the seed-robust search's first stage (239 setups with ten scored networks) | `Purkinje/robust/robust_split.csv` |
| near the optimum | the search's last stage | the seed-robust search's 128 setups in its narrowest boxes (109 with ten scored networks) | `Purkinje/robust/robust_cases.csv` |
| 200 seeds | seed ensembles (surrogate) | run_b's setup and case 413 on seeds 1-200, scored by the surrogate (the scripts' part seeds) | `Purkinje/seed_ensembles/` |

The paper's Table I lists the seven normality criteria; `Purkinje/scripts/virtual_test.py` (`score`) implements them.
