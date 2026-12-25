# Run order

Every command runs from the repository's root. Steps marked **solver** run svMultiPhysics (`mpiexec`); the scripts
write the run folders and a `run*.sh` that holds the solver command. Each script ends with its own checks and writes a
report; a script whose checks fail stops before writing what the next step would use. Add `--solver <path>` (and
`--plugin <path>` for the network scripts) where the defaults in `README.md` do not fit.

## A. The reference heart model R28 (from `zenodo_4590294/01.vtk`)

The commands that built case 01's reference beat, in order. Each step calibrates on small slabs and writes the run
folder of a heart run (R18-R22 of the project's run log); the next step reads that folder's solver file and mesh, not
its results. `reference_inputs/healthy_01_5pt/` holds the text files of these folders as they were, to compare with a
rebuild. `heart_model/build_r24_case.py` runs the same chain on another case of the cohort with case 01's calibrated
values.

**A1. Mesh, cell layers, electrodes and the five sites** (no solver; about 6 min):

```
python3 heart_model/build_ventricles.py --in zenodo_4590294/01.vtk --outdir healthy_01_5pt
python3 heart_model/make_cell_layers.py --in healthy_01_5pt/ventricles.vtu --outdir healthy_01_5pt
python3 heart_model/make_standard_electrodes.py --mesh healthy_01_5pt/ventricles_layers.vtu --outdir healthy_01_5pt/electrodes_standard
python3 heart_model/place_stimuli_5pt.py --in healthy_01_5pt/ventricles_layers.vtu --out healthy01_5pt.vtu --outdir healthy_01_5pt
python3 heart_model/render_5pt.py healthy_01_5pt/healthy01_5pt_diag.vtu healthy_01_5pt/healthy01_5pt_sites.csv healthy_01_5pt/healthy01_5pt_views.png --electrodes healthy_01_5pt/electrodes_standard/x_coords.dat healthy_01_5pt/electrodes_standard/y_coords.dat healthy_01_5pt/electrodes_standard/z_coords.dat
python3 heart_model/verify_case.py --source zenodo_4590294/01.vtk --ventricles healthy_01_5pt/ventricles.vtu --layers healthy_01_5pt/ventricles_layers.vtu --solver-mesh healthy_01_5pt/healthy01_5pt.vtu --sites healthy_01_5pt/healthy01_5pt_sites.csv --electrodes healthy_01_5pt/electrodes_standard --report healthy_01_5pt/verify_report.txt
```

`place_stimuli_5pt.py` writes a solver file only when given `--d-iso`, `--d-aniso` and `--template`. The first one,
`healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml` (in `reference_inputs/`; 100 ms at 0.012571 and 0.082715
mm²/ms), took its run settings from the solver file of an earlier mesh (`solver_ventricles_coarse_v2_B_layers.xml`,
not part of this repository). The heart run folders up to `run_fast2` also need, copied in: the mesh their solver
file names, the three TP06 files (`reference_inputs/healthy_01_5pt/run_full1/ttp_*.xml`) and the electrodes
(`x/y/z_coords.dat`). From `run_apd1` on, the scripts copy them.

**A2. Myocardial conductivity on slabs** (**solver**: 24 slab runs, about 25 min with `mpiexec -n 4`; 0.6 and 0.3
m/s along and across the fibres, at the heart's node density and its 0.1 ms time step):

```
python3 heart_model/make_slab.py --like healthy_01_5pt/healthy01_5pt.vtu --template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml --outdir healthy_01_5pt/slab2 --grid-iso 0.022 0.026 0.030 --grid-aniso 0.100 0.112 0.124
bash healthy_01_5pt/slab2/run_all.sh
python3 heart_model/measure_slab_cv.py healthy_01_5pt/slab2 --cell-from healthy_01_5pt/slab --heart-template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml
bash healthy_01_5pt/slab2/run_check.sh
python3 heart_model/measure_slab_cv.py healthy_01_5pt/slab2 --cell-from healthy_01_5pt/slab --heart-template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml --heart-xml healthy_01_5pt/run_full1/solver_healthy01_5pt.xml
```

`healthy_01_5pt/slab` was a first round (`make_slab.py`'s sweep mode, `--d-along` and `--d-across`); its check runs
gave the cell models' speed ratios, which `--cell-from` uses until the grid folder has check runs of its own. Result:
0.020127 and 0.116178 mm²/ms.

**A3. Fast endocardial layer** (**solver**: 7 slab runs, about 10 min with `mpiexec -n 4`; 2.0 m/s at the 0.1 ms
step):

```
python3 heart_model/make_fast_layer.py --mesh healthy_01_5pt/healthy01_5pt.vtu --diag healthy_01_5pt/healthy01_5pt_diag.vtu --out healthy_01_5pt/healthy01_5pt_fast.vtu
python3 heart_model/make_layer_slab.py --like healthy_01_5pt/healthy01_5pt_fast.vtu --template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml --outdir healthy_01_5pt/slab_layer
bash healthy_01_5pt/slab_layer/run_all.sh
python3 heart_model/measure_layer_cv.py healthy_01_5pt/slab_layer --heart-template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml
bash healthy_01_5pt/slab_layer/run_check.sh
python3 heart_model/measure_layer_cv.py healthy_01_5pt/slab_layer --heart-template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml --heart-xml healthy_01_5pt/run_fast1/solver_healthy01_5pt_fast.xml --t-end 200 --accept-dt-sensitivity
```

`run_fast2` (the next step's template) has `run_fast1`'s solver file for the full 500 ms: the two differ only in the
number of time steps (5000 against 2000), as `--t-end 500` gives.

**A4. APD bands** (**solver**: 10 slab runs, about 15 min with `mpiexec -n 4`; `G_Ks` set in 7.5 ms bands so that
the T waves are upright):

```
python3 heart_model/make_apd_slab.py --like healthy_01_5pt/run_fast2/healthy01_5pt_fast.vtu --template healthy_01_5pt/run_fast2/solver_healthy01_5pt_fast.xml --outdir healthy_01_5pt/slab_apd
bash healthy_01_5pt/slab_apd/run_all.sh
python3 heart_model/measure_apd_slab.py healthy_01_5pt/slab_apd
python3 heart_model/make_apd_gradient.py --mesh healthy_01_5pt/run_fast2/healthy01_5pt_fast.vtu --diag healthy_01_5pt/healthy01_5pt_fast_diag.vtu --layers healthy_01_5pt/ventricles_layers.vtu --template healthy_01_5pt/run_fast2/solver_healthy01_5pt_fast.xml --calibration healthy_01_5pt/slab_apd/apd_calibration.json --outdir healthy_01_5pt/run_apd1
```

**A5. R28's run folder** (**solver**: a slab check of the new layer conductivity and a 20 ms capture check of the
five stimulus blocks). The fast layer on the LV side of the septum at 1.25 m/s, the LV septal and anterior sites at
6 ms, and the pulse doubled:

```
python3 heart_model/make_septal_layer.py --from healthy_01_5pt/run_apd1 --to healthy_01_5pt/run_sept2 --speed 1.25 --start LV_sept=6 LV_ant=6 --amp -142.856 --name healthy01_5pt_sept --calibration healthy_01_5pt/slab_layer/layer_cv_report.txt --slab healthy_01_5pt/slab_layer/check_x
bash healthy_01_5pt/run_sept2/run_checks.sh
python3 heart_model/make_septal_layer.py --measure healthy_01_5pt/run_sept2
```

**A6. R28** (**solver**: 500 ms, about 2.9 h on 8 processes), once `--measure` says PASS:

```
cd healthy_01_5pt/run_sept2 && mpiexec -n 8 /opt/svmultiphysics/2026-10-20/bin/svmultiphysics solver_healthy01_5pt_sept.xml
```

`heart_model/check_activation.py` and `heart_model/measure_cv.py` check a finished heart run (activation order,
speeds by depth in the wall, capture of each site).

## B. The Purkinje pipeline

**B1. Networks of the first setup, and their checks** (seeds 1-10):

```
python3 Purkinje/scripts/make_purkinje.py --seeds 1-10
python3 Purkinje/scripts/check_purkinje.py --seeds 1-10
python3 Purkinje/scripts/plant_test.py --seed 1
```

`plant_test.py` plants each of 22 kinds of error in a copy of the output and confirms that `check_purkinje.py`
catches it.

**B2. The surrogate on R28** (about 16 min and 1.6 GB of memory; reads R28's frames):

```
python3 Purkinje/scripts/virtual_test.py
```

**B3. Network conductivity of the first setup** (**solver**: cable runs, check runs, seed 1's network alone; each
`measure` says what to run next):

```
python3 Purkinje/scripts/calibrate_cable.py make
bash Purkinje/cable_calibration/run_all.sh
python3 Purkinje/scripts/calibrate_cable.py measure
bash Purkinje/cable_calibration/run_checks.sh
python3 Purkinje/scripts/calibrate_cable.py measure
bash Purkinje/cable_calibration/run_network.sh
python3 Purkinje/scripts/calibrate_cable.py measure
```

**B4. First simulation** (**solver**): the first setup's seed-1 network on R28's start times at 2 m/s. Its
coupling test gives the surrogate the junction delay (5.0 ms) and each tree's launch, and its full beat is the first
test of check E; the searches read both (`search_network.py --coupling`, `--beat`):

```
python3 Purkinje/scripts/make_purkinje_run.py make
bash Purkinje/run_seed01_test/run.sh
python3 Purkinje/scripts/make_purkinje_run.py measure
bash Purkinje/run_seed01/run.sh
python3 Purkinje/scripts/make_purkinje_run.py beat
```

**B5. Search part (a)**: the network speed and the five start times for seed 1's network (part (b) starts from its
best case; 4 worker processes unless `--workers` says otherwise):

```
python3 Purkinje/scripts/search_network.py
```

**B6. Seed-1 search** (512 setups; about 15 min on 16 workers):

```
python3 Purkinje/scripts/search_network.py --part b --workers 16
```

**B7. run_b's network and its conductivity** (**solver**; target 3.07 m/s):

```
python3 Purkinje/scripts/make_purkinje.py --seeds 1 --out Purkinje/case01_b --first-length LV_sept=43.6 LV_ant=48.7 LV_post=26.2 RV_sept=20.0 RV_mod=7.0 --first-angle LV_sept=-64.5 LV_ant=-17.7 LV_post=51.5 RV_sept=-87.5 RV_mod=79.6
python3 Purkinje/scripts/calibrate_cable.py make --out Purkinje/cable_calibration_b
bash Purkinje/cable_calibration_b/run_all.sh
python3 Purkinje/scripts/calibrate_cable.py measure --out Purkinje/cable_calibration_b --network Purkinje/case01_b/seed01 --network-target 3.07 --targets 3.07 --virtual-test ""
bash Purkinje/cable_calibration_b/run_checks.sh
python3 Purkinje/scripts/calibrate_cable.py measure --out Purkinje/cable_calibration_b --network Purkinje/case01_b/seed01 --network-target 3.07 --targets 3.07 --virtual-test ""
bash Purkinje/cable_calibration_b/run_network.sh
python3 Purkinje/scripts/calibrate_cable.py measure --out Purkinje/cable_calibration_b --network Purkinje/case01_b/seed01 --network-target 3.07 --targets 3.07 --virtual-test ""
```

**B8. run_b: the 40 ms coupling test, then the full beat** (**solver**; the full beat only when `measure` ends
with PROCEED):

```
python3 Purkinje/scripts/make_purkinje_run.py make --search Purkinje/search_b/search_b.json --network Purkinje/case01_b/seed01 --face Purkinje/case01_b/endo_face.vtp --calibration Purkinje/cable_calibration_b/calibration.json --out-test Purkinje/run_b_test --out Purkinje/run_b
bash Purkinje/run_b_test/run.sh
python3 Purkinje/scripts/make_purkinje_run.py measure --out-test Purkinje/run_b_test --out Purkinje/run_b
bash Purkinje/run_b/run.sh
python3 Purkinje/scripts/make_purkinje_run.py beat --out Purkinje/run_b
```

**B9. Growth order** (run_b's setup on seeds 1-10, in the plugin's order and in the shuffled order of the original
implementation, `make_purkinje.py --shuffle`):

```
python3 Purkinje/scripts/search_network.py --part order --workers 16
```

**B10. Seed-robust search and the seed's share** (5,120 networks; about 2 h on 16 workers):

```
python3 Purkinje/scripts/search_network.py --part robust --workers 16
python3 Purkinje/scripts/verify_robust.py
```

**B11. Ensemble E1** (**solver**; about 115 GB of frames). Seed 2 first, each step checked before the next; E1's
networks are the growth-order test's (`Purkinje/order_test/networks/fixed/seedNN`), each checked at run_b's
conductivity:

```
python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/order_test/networks/fixed/seed02
bash Purkinje/ensemble_E1/calibration/run_network.sh
python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/order_test/networks/fixed/seed02
python3 Purkinje/scripts/make_purkinje_run.py make --member E1:2
bash Purkinje/ensemble_E1/seed02_test/run.sh
python3 Purkinje/scripts/make_purkinje_run.py measure --member E1:2
bash Purkinje/ensemble_E1/seed02/run.sh
python3 Purkinje/scripts/make_purkinje_run.py beat --member E1:2
```

Then seeds 3-10: the same two `check` calls and `run_network.sh` with `--networks
Purkinje/order_test/networks/fixed/seed{03..10}`, `make_purkinje_run.py make --member E1:3-10`, and `bash
Purkinje/ensemble_E1/run_members.sh` (written by `make`; four members at a time). Then:

```
python3 Purkinje/scripts/ensemble.py
python3 Purkinje/scripts/verify_ensemble.py
```

`ensemble.py` scores each beat, applies check E against its prediction, draws the ECG bands and moves the chest
electrodes 200 times per beat; `--prune` then deletes the frames it no longer needs in `ensemble_E1/` (about 4.3 GB
a beat stay).

**B12. Ensemble E2** (**solver**): case 413's networks (`Purkinje/robust/networks/seed01-10`) at its 3.36 m/s:

```
python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/robust/networks/seed{01..10} --out Purkinje/ensemble_E2/calibration --target 3.36
bash Purkinje/ensemble_E2/calibration/run_network.sh
python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/robust/networks/seed{01..10} --out Purkinje/ensemble_E2/calibration --target 3.36
python3 Purkinje/scripts/make_purkinje_run.py make --member E2:1-10
bash Purkinje/ensemble_E2/run_members.sh
python3 Purkinje/scripts/ensemble.py --ensemble E2
python3 Purkinje/scripts/verify_ensemble.py --out Purkinje/ensemble_E2
```

**B13. 200 seeds with the surrogate** (400 networks; about 15 min on 16 workers):

```
python3 Purkinje/scripts/search_network.py --part seeds --workers 16
```

**B14. Initial state: a beat from paced cells** (`pace`: 1,000 beats at 1,000 ms, about 1.7 h on one core;
**solver**):

```
python3 Purkinje/scripts/limit_cycle.py pace
```

then the `make_purkinje_run.py make ... --initial-states Purkinje/limit_cycle/limit_cycle.json` line that it prints,
`bash Purkinje/run_b_lc_test/run.sh`, `python3 Purkinje/scripts/make_purkinje_run.py measure --out-test
Purkinje/run_b_lc_test --out Purkinje/run_b_lc`, `bash Purkinje/run_b_lc/run.sh`, `python3
Purkinje/scripts/make_purkinje_run.py beat --out Purkinje/run_b_lc`, and

```
python3 Purkinje/scripts/limit_cycle.py compare
```

**B15. A finished run's pseudo-ECG from its frames, at its own and at moved chest electrodes:**

```
python3 Purkinje/scripts/chest_electrodes.py --run Purkinje/run_b --out Purkinje/chest_test/run_b
python3 Purkinje/scripts/chest_electrodes.py --run healthy_01_5pt/run_sept2 --out Purkinje/chest_test/R28 --t0 1
```

## C. Figures

```
python3 Purkinje/figures/paper_figures.py           # Figs. 1, 2 and 4
python3 Purkinje/figures/paper_fig_spread.py        # Fig. 3
```

Both read the outputs above under `Purkinje/` (`--purkinje` to change), check their inputs before drawing and write
the PDFs into `Purkinje/figures/` (`--out` to change; `--png` adds PNG copies). `paper_figures.py` prints the
statistics that the paper quotes from Figs. 1 and 2.

## D. Checks and post hoc analyses (`Purkinje/checks/`)

Separate code from the pipeline's, run after the step they check; "post hoc" marks analyses that the paper reports
as post hoc. The scripts' own usage lines give their original folder, `Purkinje/dev_test/`; here it is
`Purkinje/checks/`.

| Step | Script | Checks or computes | Command |
|---|---|---|---|
| B3, B7 | `cable_calibration/verify_cab.py` | `calibrate_cable.py`'s cable and network speeds, by other timing methods | `python3 Purkinje/checks/cable_calibration/verify_cab.py Purkinje/cable_calibration_b` |
| B4 | `full_beat/verify_beat.py` | the first beat's ECG, scored with separate code | `python3 Purkinje/checks/full_beat/verify_beat.py Purkinje/run_seed01/8-procs Purkinje/virtual_test/virtual_ecg.npz` |
| B4 | `full_beat/compare_beat.py` | the first beat's leads against the surrogate's prediction | `python3 Purkinje/checks/full_beat/compare_beat.py Purkinje/run_seed01/8-procs Purkinje/virtual_test/virtual_ecg.npz [out.json]` |
| B4 | `full_beat/verify_activation.py` | a beat's activation map against its frames | `python3 Purkinje/checks/full_beat/verify_activation.py Purkinje/run_seed01/beat_activation.vtu Purkinje/run_seed01/8-procs/result_640.vtu [more frames]` |
| B5 | `search_a/verify_search.py` | part (a): the best case re-scored, every case's distance and the ranking, the start times | `python3 Purkinje/checks/search_a/verify_search.py Purkinje/search_a healthy_01_5pt/healthy01_5pt_sites.csv` |
| B6 | `search_b/verify_search_b.py` | the seed-1 search: the best case re-scored, every case's box and distance, the networks regrown, the start times | `python3 Purkinje/checks/search_b/verify_search_b.py Purkinje/search_b healthy_01_5pt/healthy01_5pt_sites.csv` |
| B8 | `run_b/verify_measure_b.py` | `measure` for run_b: activation, trees, launch, the heart against the search's best case | `python3 Purkinje/checks/run_b/verify_measure_b.py <run folder> <search activation .vtu> <array> <calibration folder> <coupling.json> <margin ms>` |
| B8 | `run_b/verify_beat_b.py` | run_b's ECG, scored with separate code | `python3 Purkinje/checks/run_b/verify_beat_b.py Purkinje/run_b/8-procs Purkinje/search_b/search_b_best_ecg.npz Purkinje/virtual_test/virtual_ecg.npz <first stimulus, ms>` |
| B8 | `run_b/compare_beat_b.py` | run_b's leads against the prediction | `python3 Purkinje/checks/run_b/compare_beat_b.py Purkinje/run_b/8-procs Purkinje/virtual_test/virtual_ecg.npz Purkinje/search_b/search_b_best_ecg.npz [out.json]` |
| B8 | `run_b/stream_activation.py` | a run's activation map from its frames, a batch at a time | `python3 Purkinje/checks/run_b/stream_activation.py state.npz <dt ms> <frames...>` |
| B9 | `order_test/verify_order_run.py` | the growth-order test | `python3 Purkinje/checks/order_test/verify_order_run.py Purkinje` |
| B10 | `robust/reml_check.py` | the seed's shares by a REML mixed model, and without networks with a tree under 100 mm | `python3 Purkinje/checks/robust/reml_check.py Purkinje/robust` |
| B10 | `checks_2026-12-10/seed_effect.py` | whether a seed number carries the same effect across setups | `python3 Purkinje/checks/checks_2026-12-10/seed_effect.py Purkinje/robust/robust_cases.csv` |
| B11, B12 | `ensemble/veq_check.py` | a network's speed from a network-alone run | `python3 Purkinje/checks/ensemble/veq_check.py <network-alone run folder>` |
| B11 | `ensemble/test_b.py` | the electrode-placement code on R28 | `python3 Purkinje/checks/ensemble/test_b.py Purkinje/scripts` |
| B11 | `ensemble/test_check.py` | `calibrate_cable.py check` without the solver | `python3 Purkinje/checks/ensemble/test_check.py Purkinje/scripts <out>` |
| B13 | `checks_2026-12-14/seeds_recount.py` | the 200-seed results recounted, and seeds 11-200 alone | `python3 Purkinje/checks/checks_2026-12-14/seeds_recount.py` |
| B14 | `limit_cycle/periodic_check.py` | the paced states form a limit cycle | `python3 Purkinje/checks/limit_cycle/periodic_check.py Purkinje/limit_cycle/limit_cycle.json healthy_01_5pt/run_sept2` |
| post hoc | `checks_2026-12-10/at_pairs.py` | activation of network pairs whose ECGs match | `python3 Purkinje/checks/checks_2026-12-10/at_pairs.py Purkinje` |
| post hoc | `checks_2026-12-11/ratio_ci.py` | percentile and BCa intervals of the networks-to-placements SD ratio | `python3 Purkinje/checks/checks_2026-12-11/ratio_ci.py Purkinje` |
| post hoc | `checks_2026-12-14/seed_checks.py` | the beats' spread against the predictions', E2's against E1's, the seed's share near the optimum | `python3 Purkinje/checks/checks_2026-12-14/seed_checks.py Purkinje` |
