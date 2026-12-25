# reference_inputs

The text inputs of the reference beat R28 (case 01) as they were used for the paper, copied unchanged from the
project's `healthy_01_5pt/`. A rebuild by `../docs/run_order.md`, part A, should give the same files. The meshes are not
included (they are large, and the scripts rebuild them from `01.vtk`).

| File | What it is |
|---|---|
| `healthy_01_5pt/healthy01_5pt_sites.csv` | the five fascicular sites (`place_stimuli_5pt.py`); the Purkinje scripts read it for the trees' roots |
| `healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml` | the first heart solver file (100 ms, benchmark conductivities), the template of the slab runs |
| `healthy_01_5pt/run_full1/ttp_*.xml` | the three TP06 files (endocardial, mid-myocardial, epicardial) |
| `healthy_01_5pt/run_sept2/solver_healthy01_5pt_sept.xml` | R28's solver file |
| `healthy_01_5pt/run_sept2/ttp_apd_b01.xml` to `ttp_apd_b12.xml` | R28's twelve TP06 files, one per APD band |
| `healthy_01_5pt/run_sept2/septal_layer.json` | `make_septal_layer.py`'s record of R28's folder |
| `healthy_01_5pt/run_sept2/x_coords.dat`, `y_coords.dat`, `z_coords.dat` | the ten electrodes |
