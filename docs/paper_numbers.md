# Where the paper's numbers come from

Each number of the paper (draft of 22 Dec 2026), with the script that computes it and the file it is written to.
Steps (A1, B6, ...) are those of `run_order.md`; paths are relative to the repository's root. A script's report
(`*_report.txt`) holds the numbers it prints; "printed" means that the script writes the number to the terminal
only. Post hoc analyses are marked as in the paper.

## Methods

| In the paper | Script (step) | Written to |
|---|---|---|
| 355,095 nodes, 1,849,092 tetrahedra, mean edge 1.06 mm | `heart_model/build_ventricles.py` (A1); checked by `verify_case.py` and `count_elements.py` | `healthy_01_5pt/ventricles_report.txt`, `healthy_01_5pt/verify_report.txt` |
| `G_Ks` in 7.5 ms bands | `heart_model/make_apd_gradient.py` (A4), calibrated by `make_apd_slab.py`, `measure_apd_slab.py` | `healthy_01_5pt/run_apd1/apd_gradient_report.txt`, `healthy_01_5pt/slab_apd/apd_calibration_report.txt` |
| 0.6 and 0.3 m/s along and across the fibres, on slabs at the 0.1 ms step | `heart_model/make_slab.py`, `measure_slab_cv.py` (A2) | `healthy_01_5pt/slab2/slab_cv_report.txt` |
| 0.22 ms per branch point at 2 m/s | `Purkinje/scripts/calibrate_cable.py` (B3) | `Purkinje/cable_calibration/calibration_report.txt` |
| 3.661371 mm²/ms gives run_b's network 3.077 m/s (target 3.07) | `calibrate_cable.py measure` (B7); checked by `checks/cable_calibration/verify_cab.py` | `Purkinje/cable_calibration_b/calibration_report.txt`, `calibration.json` |
| every other network within 2% of its target speed | `calibrate_cable.py check` (B11, B12); checked by `checks/ensemble/veq_check.py` | `Purkinje/ensemble_E1/calibration/check_report.txt`, `Purkinje/ensemble_E2/calibration/check_report.txt` |
| ±0.15 rad, 20 generations, ℓ = max(0.8, x) mm with x ~ N(8, 3.58²), 0.5 mm elements | `Purkinje/scripts/make_purkinje.py` (its defaults; SD √0.2 × 8 mm and minimum 8/10 mm as in the plugin's code) | each network's `parameters.json` and `make_purkinje_report.txt` |
| 16 parameters and their ranges | `Purkinje/scripts/search_network.py` (`BOX`, `BOX_B`; B6, B10) | `Purkinje/search_b/search_b.json`, `Purkinje/robust/robust.json` (settings) |
| seven criteria (Table I), distance to normal, check E's limits | `Purkinje/scripts/virtual_test.py` (`score`), `search_network.py` (`distance`, `CHECK_E`); used by `make_purkinje_run.py beat` and `ensemble.py` | the settings in `Purkinje/ensemble_E1/ensemble.json` |
| 2.3 million edges, RMS error 1.0 ms; the reference beat meets 6 of 7 | `Purkinje/scripts/virtual_test.py` (B2) | `Purkinje/virtual_test/virtual_test_report.txt` |
| 5.0 ms delay at each junction | `make_purkinje_run.py measure` of the first simulation (B4), read by `search_network.py` | `Purkinje/run_seed01_test/coupling.json` |
| 512 setups (256, then twice 128) | `search_network.py --part b` (B6) | `Purkinje/search_b/search_b_report.txt`, `search_b_cases.csv` |
| 5,120 networks; a tree under 100 mm scores zero | `search_network.py --part robust` (B10) | `Purkinje/robust/robust_report.txt`, `robust_cases.csv` |
| 200 placements per beat, d ~ N(25, 20²) mm truncated to [0, 60] | `Purkinje/scripts/ensemble.py` (B11, B12) | `Purkinje/ensemble_E1/ensemble_placements.csv`, `Purkinje/ensemble_E2/ensemble_placements.csv` |
| all 22 kinds of planted error caught | `Purkinje/scripts/plant_test.py` (B1) | printed |
| unshifted, the surrogate reproduces the reference leads (r ≥ 0.99985) | `virtual_test.py` (B2), check A | `Purkinje/virtual_test/virtual_test_report.txt` |
| both growth orders: the same median, 5 of 7 | `search_network.py --part order` (B9); checked by `checks/order_test/verify_order_run.py` | `Purkinje/order_test/order_test_report.txt` |
| 1,000 beats at 1,000 ms | `Purkinje/scripts/limit_cycle.py pace` (B14); checked by `checks/limit_cycle/periodic_check.py` | `Purkinje/limit_cycle/limit_cycle_report.txt` |

## Results

| In the paper | Script (step) | Written to |
|---|---|---|
| Table II, beats and predictions, check E passed (6 and 3 of 10) | `ensemble.py`, `ensemble.py --ensemble E2` (B11, B12); checked by `verify_ensemble.py` | `Purkinje/ensemble_E1/ensemble_report.txt`, `Purkinje/ensemble_E2/ensemble_report.txt`, `ensemble_members.csv` in each |
| 512 setups: 497 valid, 5 met 6 of 7, none a normal transition; 15.2 min on 16 workers | `search_network.py --part b` (B6); checked by `checks/search_b/verify_search_b.py` | `Purkinje/search_b/search_b_report.txt` |
| 3.3 h for one beat on 8 processes | the solver, run_b's full beat (B8) | `Purkinje/run_b/solver.log` (11,740 s by the solver's clock) |
| run_b: 15,773 nodes, 720 junctions, 7.87 m of cable | `make_purkinje.py` (B7) | `Purkinje/case01_b/make_purkinje_report.txt` |
| run_b met 6 of 7, transition at V6; QRS 74.1 ms (predicted 72.7) | `make_purkinje_run.py beat` (B8); checked by `checks/run_b/verify_beat_b.py` | `Purkinje/run_b/beat_report.txt`; the prediction in `Purkinje/search_b/search_b_report.txt` |
| leads correlated at 0.957-0.987 over 0-130 ms | `checks/run_b/compare_beat_b.py` | printed, and its `out.json` |
| 213 of 215 junctions captured; median delay 5.3 ms (5-95%: −0.1 to 9.7) | `make_purkinje_run.py measure` (B8); checked by `checks/run_b/verify_measure_b.py` | `Purkinje/run_b_test/coupling_report.txt`, `coupling.json` |
| Fig. 2: median 3.4, 95th percentile 14.0, maximum 43.6 ms (the text's "up to 44 ms") | `Purkinje/figures/paper_figures.py` | printed |
| 239 first-stage setups; the seed's share 45% (axis) to 69% (transition) | `search_network.py --part robust` (B10); recomputed by `verify_robust.py` and `checks/robust/reml_check.py` | `Purkinje/robust/robust_split.csv` |
| near the optimum (109 setups, post hoc): 65-86% for seven measures; axis 44%, q/R in V6 40% | `checks/checks_2026-12-14/seed_checks.py`, item 3 | printed |
| case 413: the left trees 2,790-3,401 mm of cable, the left posterior tree 56-2,050 mm | `search_network.py --part robust` (B10) | `Purkinje/robust/robust_cases.csv` (case 413's rows) |
| without networks with a tree under 100 mm (post hoc): 24-73% | `checks/robust/reml_check.py`, part (2) | printed |
| case 413: 3.36 m/s, predicted median 6 against 5; the case of record by the rule fixed beforehand | `search_network.py --part robust` (B10); checked by `verify_robust.py` | `Purkinje/robust/robust_report.txt`, `robust.json` |
| 200 seeds (post hoc): both medians 5; SD ratios 1.25-1.67, transition 0.86 | `search_network.py --part seeds` (B13); recounted by `checks/checks_2026-12-14/seeds_recount.py` | `Purkinje/seed_ensembles/seeds_report.txt`, `seeds.json` |
| both held on seeds 11-200 (the abstract's 190 seeds) | `checks/checks_2026-12-14/seeds_recount.py`, item 3 | printed |
| junction delays: medians 4.95-5.50 ms | `make_purkinje_run.py measure --member` (B11, B12) | `Purkinje/ensemble_E1/seedNN_test/coupling_report.txt`, `Purkinje/ensemble_E2/seedNN_test/coupling_report.txt` |
| E1: predicted in 9 of 10, check E 6, QRS longer in 9 (median 2.0 ms); E2: predicted in 3, check E 3, T waves failed in 6, QRS onset in 6 (five in V1-V2), against 2 each predicted | `ensemble.py` (B11, B12) | `Purkinje/ensemble_E1/ensemble_report.txt`, `Purkinje/ensemble_E2/ensemble_report.txt`, `ensemble_members.csv` |
| the beats spread as the predictions did for seven measures; less in q/R in V6, in E1 more in R/S in V1 (post hoc) | `checks/checks_2026-12-14/seed_checks.py`, item 1 | printed |
| E1: SD over the networks 1.3-3.2 times that over placements (QRS 6.78 against 2.50 ms); axis 49 times; the abstract's 1.7-2.7 (q/R in V6, R/S in V1, QRS) | `ensemble.py` (B11) | `Purkinje/ensemble_E1/ensemble.json`, `ensemble_report.txt` |
| bootstrap intervals (percentile and BCa): above 1 for the QRS, R/S in V1, q/R in V6 and the axis; for E2 the QT and the axis (post hoc) | `checks/checks_2026-12-11/ratio_ci.py` | printed |
| 90 pairs, 3 passed check E; activation differences median 3.4-3.8 ms, 95th percentile 14.0-15.9 ms; beats activating in 95-112 ms (post hoc) | `checks/checks_2026-12-10/at_pairs.py` | printed, and `at_pairs.json` in the working folder |
| beat from paced states: the same criteria, QRS 2.4 ms shorter, leads 0.984-0.997 over the QRS, QT 22.2 ms longer | `limit_cycle.py compare` (B14) | `Purkinje/limit_cycle/compare_report.txt`, `compare.json` |
| two hours for the seed-robust search with the surrogate | `search_network.py --part robust` (B10) | `Purkinje/robust/robust_report.txt` |

## Figures

| Figure | Script | Reads |
|---|---|---|
| Fig. 1, run_b's network | `Purkinje/figures/paper_figures.py` | `Purkinje/run_b/purkinje.vtu`, `network.json`, `beat_activation.vtu` (the heart's surface) |
| Fig. 2, activation of run_b and E1's seed 4, and their difference | `paper_figures.py` | `Purkinje/run_b/beat_activation.vtu`, `Purkinje/ensemble_E1/seed04/beat_activation.vtu` |
| Fig. 3, the seed's share and the networks-to-placements ratio | `Purkinje/figures/paper_fig_spread.py` | `Purkinje/robust/robust_split.csv`, `robust_cases.csv`, both `ensemble.json` |
| Fig. 4, the ECG bands of E1 and E2 with run_b and its prediction | `paper_figures.py` | the beats of `Purkinje/run_b/`, `Purkinje/ensemble_E1/seed02`-`seed10`, `Purkinje/ensemble_E2/seed01`-`seed10`; the prediction from `Purkinje/robust/robust_ecg.npz` (key `reference_seed01`) |
