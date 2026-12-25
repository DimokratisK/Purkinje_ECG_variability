# Stochastic Purkinje network growth and 12-lead ECG variability in cardiac digital twins

Code for the paper of the same title by D. Kiziridis, P. Linardopoulos, Z. Anyfanti, M. Papaioannou,
V. D. Tsakanikas and D. I. Fotiadis, prepared for EMBC 2027.

Cardiac digital twins tune a Purkinje network to the patient's 12-lead ECG, but the network grows by rules with random
choices. This code measures how much of the full-beat ECG those random choices decide. It grows fractal Purkinje
networks on a biventricular heart from computed tomography, couples each network to the myocardium in full-beat
simulations (monodomain myocardium and cable networks solved as one system in svMultiPhysics, ten Tusscher-Panfilov
2006 cells), scores the torso-free 12-lead pseudo-ECG against seven normality criteria, predicts it in seconds with an
activation-shift surrogate, and splits each ECG measure's variance into the part that the network's parameters decide
and the part that its random seed decides.

## Contents

| Folder | What it holds |
|---|---|
| `heart_model/` | Builds the reference heart model R28 from case 01 of the cohort of Rodero et al. (2021): ventricles, cell layers, electrodes, the five fascicular sites, conductivities calibrated on slabs, the fast endocardial layer, the APD bands and the septal layer. |
| `Purkinje/scripts/` | The Purkinje pipeline: network growth and its checks, the surrogate, the network conductivity, the full-beat run folders, the searches, the ensembles, electrode placement and the paced initial states. |
| `Purkinje/figures/` | The paper's four figures. |
| `Purkinje/checks/` | Independent checks of the pipeline's outputs, and the post hoc analyses whose numbers the paper reports. |
| `reference_inputs/` | The text inputs of R28 as they were used (solver files, TP06 files, electrodes, sites), to compare with a rebuild. |
| `docs/` | `run_order.md`: every step with its commands; `paper_numbers.md`: each number and figure of the paper with the script and file it comes from; `labels.md`: the labels used (R28, run_b, case 413, E1, E2, check E); `provenance.md`: each file's origin and checksum. |

## Requirements

- Python 3.10 with the packages in `requirements.txt` (the paper's results: Python 3.10.12, numpy 1.23.5, scipy 1.10.1,
  VTK 9.3.1, matplotlib 3.7.1).
- [svMultiPhysics](https://github.com/SimVascular/svMultiPhysics) built from commit `e1adbfb` (20 Oct 2026), with
  MPI. Later versions renamed two keywords that these solver files use: `Fiber_direction_file_path` (now
  `Fiber_direction_from_file_cells`) and `Anisotropic_conductivity` (now `Fiber_conductivity`), in pull request #725.
- The SimVascular Purkinje plugin, release 2022-07-20 (SimTK), which is not part of this repository.
  `make_purkinje.py` imports its `Branch3D.py` and `Mesh.py` and runs the generation loop of its `FractalTree.py`
  line for line, with one first branch per root. Give its `python/fractal-tree` folder with `--plugin`.
- The heart: case 01 (`01.vtk`) of Rodero et al. (2021), Zenodo record
  [4590294](https://doi.org/10.5281/zenodo.4590294), CC BY 4.0, saved as `zenodo_4590294/01.vtk`.
- For `limit_cycle.py pace`'s check of its TP06 port: svMultiPhysics' reference trajectory
  `tests/unitTests/reference_data/ionic_ttp_endo_trajectory.csv`, given with `--reference-csv`.

## Running

Every command runs from this folder, which takes the place of the original project folder: the heart model is written
to `healthy_01_5pt/`, the Purkinje work to run folders under `Purkinje/`. `docs/run_order.md` gives the steps in
order. The scripts look for the solver at `/opt/svmultiphysics/2026-10-20/bin/svmultiphysics` and for the plugin at
`/opt/simvascular-purkinje/legacy-plugin/usr/local/sv/svplugins/2022-07-20/Purkinje-Plugin/2022-07-20/python/fractal-tree`;
give other paths with `--solver` and `--plugin`.

The pipeline scripts end with checks of their own output and stop when one fails. On the machines used for the paper, a
full beat (500 ms) took about 3.3 h on 8 processes and wrote about 11 GB of frames; the ten beats of an ensemble need
about 115 GB (`ensemble.py --prune` afterwards keeps about 4.3 GB a beat); the seed-robust search grew and scored
5,120 networks in about 2 h on 16 workers.

## The paper's results

`docs/paper_numbers.md` maps every number, table and figure of the paper to the script and the output file it comes
from.

## About the code

- Each script is the version that produced the paper's results, copied unchanged, with one exception:
  `Purkinje/checks/checks_2026-12-10/at_pairs.py` now writes its table to the working folder instead of a fixed path
  of the machine where it first ran (checksums in `docs/provenance.md`).
- The scripts' own usage lines name their folders as they were in the project: `output/pipeline` (here
  `heart_model/`), `Purkinje/dev_test` (here `Purkinje/checks/`) and `Purkinje/draft_files/v7` (here
  `Purkinje/figures/`).
- As the paper's acknowledgment states, Claude (Anthropic) wrote this code under the authors' direction; the authors
  ran all simulations and reviewed every result.

## Licence

The code in this repository is under the MIT licence (`LICENSE`). The heart meshes (CC BY 4.0), svMultiPhysics and the
SimVascular Purkinje plugin keep their own licences.

## Citation

If you use this code, please cite it (`CITATION.cff`), and the paper once it is published.
