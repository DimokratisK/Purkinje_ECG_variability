# heart_model

The scripts that build the reference heart model R28 from case 01 of Rodero et al. (2021), in the order of
`../docs/run_order.md`, part A. They are the project's `output/pipeline` scripts, unchanged; their usage lines name
that folder. Each imports its siblings from its own folder.

| Script | What it does | Step |
|---|---|---|
| `build_ventricles.py` | cuts the ventricles out of the four-chamber mesh, keeping the dataset's fibres, sheets and coordinates | A1 |
| `make_cell_layers.py` | endocardial, mid-myocardial and epicardial cells by the local wall depth | A1 |
| `make_standard_electrodes.py` | the ten electrodes of a clinical 12-lead ECG around the heart in its CT frame | A1 |
| `place_stimuli_5pt.py` | the five fascicular sites as small stimulus blocks, the solver mesh, and a solver file once conductivities are given | A1 |
| `render_5pt.py` | pictures of the five blocks, to check them by eye | A1 |
| `verify_case.py` | independent check of A1's files against the dataset | A1 |
| `count_elements.py` | independent element count of the dataset's mesh and its ventricles | A1 |
| `make_slab.py`, `measure_slab_cv.py` | myocardial conductivities calibrated on a slab, check runs, the heart's solver file | A2 |
| `make_fast_layer.py`, `make_layer_slab.py`, `measure_layer_cv.py` | the fast endocardial layer and its conductivity, calibrated on a slab | A3 |
| `make_apd_slab.py`, `measure_apd_slab.py`, `make_apd_gradient.py` | APD against `G_Ks` on a slab, and the run folder with APD bands | A4 |
| `retime_sites.py` | a run folder that differs from another only in the start times of named sites (imported by `make_septal_layer.py`) | - |
| `make_septal_layer.py` | a run folder with another speed of the fast layer on the LV side of the septum, new start times and pulse, and its slab and capture checks | A5 |
| `measure_cv.py`, `check_activation.py` | checks of a finished heart run: speeds by depth in the wall, activation order, capture of each site | A6 |
| `build_r24_case.py` | the same chain on another case of the cohort with case 01's calibrated values | - |
| `electrodes_to_vtu.py`, `vtu_base64.py` | electrodes as VTU files, and VTU files with inline data, for ParaView | - |
