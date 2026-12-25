# Purkinje/checks

Independent checks of the pipeline's outputs, and the paper's post hoc analyses. Most use code of their own and read
only the written files. Three import pipeline code on purpose: `ensemble/test_b.py` and `ensemble/test_check.py` test
that code (`ensemble.py`'s electrode placement, `calibrate_cable.py check`), and `limit_cycle/periodic_check.py` runs
the TP06 port (`tp06_cell.py`), which it finds in `Purkinje/scripts/` two folders up; so keep the layout. The
subfolders are those of the project's `Purkinje/dev_test/`, which the scripts' usage lines name. Part D of
`../../docs/run_order.md` gives each script's command and the step it checks.

Left out: the project's development-test reports and logs, two first looks whose results the paper does not report
(`branch_degree.py`, `peak_voltage.py`), and a check of a correction made to the project's own run logs
(`axis_correction/verify_axis.py`).
