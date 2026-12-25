#!/usr/bin/env python3
"""
make_layer_slab.py -- run folders for calibrating the conductivity of the fast endocardial layer on a slab: ordinary
                      myocardium with the heart's calibrated conductivity, and on its bottom face a layer one element
                      deep built the way make_fast_layer.py builds it in the heart (every tetrahedron touching the
                      surface). A front started at one end runs along the layer; its speed on the bottom face
                      (measure_layer_cv.py) is the layer speed.

Why a slab and not the bulk calibration
  The layer is one element thick and the slower muscle under it draws current from it, so the layer runs slower
  than the same conductivity would in bulk tissue. The slab reproduces that coupling: same element size and
  shapes as the heart mesh, a layer of the same depth (the report compares it with the heart's layer), and the
  heart's bulk conductivity under it.

The slab (default 40 x 12 x 8 mm)
  Mesh as in make_slab.py: random points at the heart mesh's node density, optimal-Delaunay smoothing, no dihedral
  angle below 12 degrees. The interior points keep a gap from the bottom face that makes the layer as thick as the
  heart's (layer volume per unit of surface; chosen among 0.3-1.0 element lengths, see the report). DOMAIN_ID 1 = myocardium (fibres along x), 2 = the end layer (centroid x < 1.2 mm,
  stimulated over the whole end face, myocardial conductivity), 3 = the fast layer (tetrahedra with a node on the
  bottom face z = 0, outside the end layer; isotropic conductivity). One TP06 file in all three (--cell, default the
  endocardial one: the layer and the muscle under it are endocardium).
The runs
  layer_D<value>/ for each --grid-layer conductivity (mm2/ms): solver_slab.xml, slab.vtu, the TP06 file. Every other
  setting is copied from the heart XML (--template, run_full1's): generalized-alpha, coupling, TTP model, ODE
  solver, linear solver block, the stimulus pulse, the myocardial conductivity of its domain 1, and the time step
  unless --dt is given (measure_layer_cv.py asks for half the time step when the layer speed depends on it; the heart
  run then uses the time step of the calibration). 50 ms per run, a frame every 0.5 ms, so the fast front is
  resolved.

Writes, in --outdir: the run folders, run_all.sh (--solver, --np), layer_slab_report.txt.

Usage (from SimVascular_project_files)
  python output/pipeline/make_layer_slab.py --like healthy_01_5pt/healthy01_5pt_fast.vtu \\
         --template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml --outdir healthy_01_5pt/slab_layer
  bash healthy_01_5pt/slab_layer/run_all.sh
"""
import argparse
import os
import shutil
import sys

import numpy as np
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_slab import mesh_stats, read_vtu, slab_mesh, template_settings, tet_vol, write_vtu  # noqa: E402

LINES = []
LAYER_DOMAIN = 3


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def heart_layer_depth(path):
    """Depth of the heart's fast layer (domains 12/13): the deepest node of each layer cell, measured from the mesh
    surface nodes of the layer (the endocardial surface); and its average thickness, layer volume / surface area."""
    g = read_vtu(path)
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    T = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    lay = np.isin(dom, (12, 13))
    if not lay.any():
        return None, None, P, T
    cf = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    owner = np.tile(np.arange(len(T)), 4)
    _, inv, cnt = np.unique(np.sort(cf, axis=1), axis=0, return_inverse=True, return_counts=True)
    bface = cnt[inv.ravel()] == 1
    bnd = np.zeros(len(P), bool)
    bnd[cf[bface].ravel()] = True
    surf = np.zeros(len(P), bool)
    surf[T[lay].ravel()] = True
    surf &= bnd
    d = cKDTree(P[surf]).query(P, workers=-1)[0]
    tri = P[cf[bface & lay[owner]]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    thick = np.abs(tet_vol(P, T[lay])).sum() / area
    return d[T[lay]].max(1), thick, P, T


def layer_of(P, T):
    """Slab domains: 3 = cells with a node on the bottom face, 2 = end layer (centroid x < 1.2 mm), 1 = the rest;
    the layer's depth per cell and its average thickness (volume / area of its bottom-face triangles)."""
    cen = P[T].mean(1)
    bottom = np.isclose(P[:, 2], 0.0)
    dom = np.ones(len(T), np.int32)
    dom[bottom[T].any(1)] = LAYER_DOMAIN
    dom[cen[:, 0] < 1.2] = 2
    lay = dom == LAYER_DOMAIN
    cf = np.concatenate([T[lay][:, [0, 1, 2]], T[lay][:, [0, 1, 3]], T[lay][:, [0, 2, 3]], T[lay][:, [1, 2, 3]]])
    on = bottom[cf].all(1)
    tri = P[cf[on]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    return dom, P[T[lay]][:, :, 2].max(1), np.abs(tet_vol(P, T[lay])).sum() / area


def layer_slab_xml(s, cell, bulk_iso, bulk_aniso, layer_iso, steps, save, dt, label, fibres):
    def dom(i, iso, aniso, what, stim=False):
        st = (f"""
    <Stimulus type="Istim">
      <Amplitude> {s['amp']} </Amplitude> <Start_time> {s['start']} </Start_time>
      <Duration> {s['dur']} </Duration> <Cycle_length> {s['cyc']} </Cycle_length>
    </Stimulus>""" if stim else "")
        return f"""  <Domain id="{i}">   <!-- {what} -->
    <Electrophysiology_model> {s['model']} </Electrophysiology_model>
    <Isotropic_conductivity> {iso:.6f} </Isotropic_conductivity>
    <Anisotropic_conductivity> {aniso:.6f} </Anisotropic_conductivity>
    <Include_xml> {cell} </Include_xml>{st}
    <ODE_solver> {s['ode']} </ODE_solver>
  </Domain>"""
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- =====================================================================
     Layer slab run ({label}), written by make_layer_slab.py.
     Mesh slab.vtu: DOMAIN_ID 1 = myocardium (fibres {fibres}), 2 = end layer x < 1.2 mm (stimulated),
     3 = fast layer on the bottom face z = 0 (isotropic {layer_iso:.6f} mm2/ms).
     Myocardium: isotropic {bulk_iso:.6f}, anisotropic {bulk_aniso:.6f} mm2/ms; cell model {cell}.
     Solver settings copied from the heart XML. Time_step_size {dt:g} ms x Number_of_time_steps {steps}.
     ===================================================================== -->
<svMultiPhysicsFile version="0.1">

<GeneralSimulationParameters>
  <Continue_previous_simulation> false </Continue_previous_simulation>
  <Number_of_spatial_dimensions> 3 </Number_of_spatial_dimensions>
  <Number_of_time_steps> {steps} </Number_of_time_steps>
  <Time_step_size> {dt:g} </Time_step_size>
  <Spectral_radius_of_infinite_time_step> {s['rho']} </Spectral_radius_of_infinite_time_step>
  <Searched_file_name_to_trigger_stop> STOP_SIM </Searched_file_name_to_trigger_stop>
  <Save_results_to_VTK_format> true </Save_results_to_VTK_format>
  <Name_prefix_of_saved_VTK_files> result </Name_prefix_of_saved_VTK_files>
  <Increment_in_saving_VTK_files> {save} </Increment_in_saving_VTK_files>
  <Start_saving_after_time_step> 1 </Start_saving_after_time_step>
  <Increment_in_saving_restart_files> {10 * steps} </Increment_in_saving_restart_files>
  <Convert_BIN_to_VTK_format> 0 </Convert_BIN_to_VTK_format>
  <Verbose> 1 </Verbose>
  <Warning> 1 </Warning>
  <Debug> 0 </Debug>
</GeneralSimulationParameters>

<Add_mesh name="msh">
  <Mesh_file_path> slab.vtu </Mesh_file_path>
  <Fiber_direction_file_path> slab.vtu </Fiber_direction_file_path>
  <Domain_file_path> slab.vtu </Domain_file_path>
</Add_mesh>

<Add_equation type="CEP">
  <Coupled> {s['coupled']} </Coupled>
  <Min_iterations> {s['min_it']} </Min_iterations>
  <Max_iterations> {s['max_it']} </Max_iterations>
  <Tolerance> {s['tol']} </Tolerance>

{dom(1, bulk_iso, bulk_aniso, 'myocardium')}
{dom(2, bulk_iso, bulk_aniso, 'end layer, stimulated', stim=True)}
{dom(LAYER_DOMAIN, layer_iso, 0.0, 'fast layer, isotropic')}

  <Output type="Spatial">
    <Membrane_potential> true </Membrane_potential>
    <Ionic_state_variables> false </Ionic_state_variables>
  </Output>

  {s['ls']}

</Add_equation>

</svMultiPhysicsFile>
"""


def run_script(path, names, solver, nproc, title):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_layer_slab.py / measure_layer_cv.py: " + title + "\n")
        fh.write('cd "$(dirname "$0")" || exit 1\n')
        fh.write("for d in " + " ".join(names) + "; do\n  echo \"== $d\"\n")
        fh.write(f'  (cd "$d" && mpiexec -n {nproc} {solver} solver_slab.xml > solver.log 2>&1) || '
                 '{ echo "   failed: see $d/solver.log"; exit 1; }\ndone\necho "all runs done"\n')
    os.chmod(path, 0o755)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--like", required=True, help="the heart mesh with the layer (healthy01_5pt_fast.vtu)")
    ap.add_argument("--template", required=True, help="the heart solver XML (run_full1's): settings and the "
                                                      "myocardial conductivity of its domain 1")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--grid-layer", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0],
                    help="isotropic conductivities of the layer to run, mm2/ms (default 0.5 1 2 4)")
    ap.add_argument("--length", type=float, default=40.0)
    ap.add_argument("--width", type=float, default=12.0)
    ap.add_argument("--height", type=float, default=8.0)
    ap.add_argument("--cell", default="ttp_endocardium_parameters.xml")
    ap.add_argument("--dt", type=float, default=None, help="time step, ms (default: the template's)")
    ap.add_argument("--t-end", type=float, default=50.0, help="simulated time per run, ms (default 50)")
    ap.add_argument("--frame-ms", type=float, default=0.5, help="frame interval, ms (default 0.5)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics")
    ap.add_argument("--np", type=int, default=4, help="MPI processes per run (default 4)")
    a = ap.parse_args()

    s = template_settings(a.template)
    dt = a.dt if a.dt else float(s["dt"])
    steps, save = int(round(a.t_end / dt)), int(round(a.frame_ms / dt))
    tdir = os.path.dirname(os.path.abspath(a.template))
    cell_src = os.path.join(tdir, a.cell)
    if not os.path.isfile(cell_src):
        sys.exit(f"{cell_src} not found: the TP06 file must sit next to the template XML")
    os.makedirs(a.outdir, exist_ok=True)

    say("make_layer_slab.py: fast-layer conductivity on a slab")
    hdepth, hthick, HP, HT = heart_layer_depth(a.like)
    if hdepth is None:
        sys.exit(f"{a.like} has no layer domains 12 / 13: run make_fast_layer.py first")
    hs = mesh_stats(HP, HT)
    box = np.array([a.length, a.width, a.height])
    h = hs["edge"]
    say(f"  heart layer: average thickness {hthick:.3f} mm; choosing the slab's bottom gap to match it")
    best = None
    for gap in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        dens = hs["dens"]
        for _ in range(3):
            P_, T_, nbad_ = slab_mesh(box, h, dens, np.random.default_rng(a.seed), bottom_gap=gap)
            st_ = mesh_stats(P_, T_)
            if abs(st_["dens"] / hs["dens"] - 1) < 0.005:
                break
            dens *= hs["dens"] / st_["dens"]
        dom_, sdepth_, sthick_ = layer_of(P_, T_)
        say(f"    gap {gap:.1f} element lengths: slab layer average thickness {sthick_:.3f} mm")
        if best is None or abs(sthick_ - hthick) < abs(best[0] - hthick):
            best = (sthick_, gap, P_, T_, nbad_, st_, dom_, sdepth_)
    sthick, gap, P, T, nbad, st, dom, sdepth = best
    if abs(st["total"] - box.prod()) > 1e-6 * box.prod():
        sys.exit(f"slab volume {st['total']:.4f} mm3 is not the box volume {box.prod():.4f}: mesh error")
    face0 = np.where(np.isclose(P[:, 0], 0.0))[0]
    if not np.isin(face0, T[dom == 2]).all():
        sys.exit("the stimulated end layer does not cover the whole end face: mesh error")
    vol = np.abs(tet_vol(P, T))

    say(f"\nSlab {a.length:g} x {a.width:g} x {a.height:g} mm, seed {a.seed}, bottom gap {gap:.1f} element lengths; "
        f"compared with the heart mesh {a.like}:")
    say(f"  {'':34s} {'heart':>12s} {'slab':>12s}")
    for lab, k, f in (("nodes", "nodes", "{:,}"), ("tetrahedra", "tets", "{:,}"), ("nodes per mm3", "dens", "{:.3f}"),
                      ("mean edge, mm", "edge", "{:.3f}"), ("edge sd, mm", "edge_sd", "{:.3f}"),
                      ("dihedral 1st pct, deg", "d1", "{:.1f}"), ("dihedral median, deg", "d50", "{:.1f}")):
        say(f"  {lab:34s} {f.format(hs[k]):>12s} {f.format(st[k]):>12s}")
    say(f"  {'layer average thickness (mm)':34s} {hthick:12.3f} {sthick:12.3f}")
    say(f"  {'layer depth, median (mm)':34s} {np.median(hdepth):12.2f} {np.median(sdepth):12.2f}")
    say(f"  {'layer depth, 5-95% (mm)':34s} {np.percentile(hdepth, 5):5.2f}-{np.percentile(hdepth, 95):.2f}"
        f"{'':2s} {np.percentile(sdepth, 5):6.2f}-{np.percentile(sdepth, 95):.2f}")
    say("  (average thickness = layer volume / its surface area; depth = deepest node of each layer cell)")
    say("  (the slab's first row of nodes sits at the bottom gap, so its depth median is lower; the volume per area,"
        "\n   which sets the layer's in-plane conductance, is what is matched)")
    say(f"  layer: {int((dom == LAYER_DOMAIN).sum()):,} tetrahedra, {vol[dom == LAYER_DOMAIN].sum():.0f} mm3; end layer "
        f"{int((dom == 2).sum()):,} tetrahedra")
    if nbad:
        say(f"  note: {nbad} tetrahedra keep a dihedral angle below 12 degrees")
    if abs(sthick / hthick - 1) > 0.05:
        say("  NOTE: the slab's layer is more than 5% thinner or thicker than the heart's; the calibration would not "
            "transfer exactly")

    fx = np.tile([1.0, 0.0, 0.0], (len(T), 1))
    runs = []
    say(f"\nMyocardium from {a.template}: isotropic {s['iso']:.6f}, anisotropic {s['aniso']:.6f} mm2/ms; "
        f"cell model {a.cell}; {steps} steps of {dt:g} ms, a frame every {save} steps")
    say(f"Runs ({len(a.grid_layer)}):")
    for D in a.grid_layer:
        name = f"layer_D{D:.3f}"
        d = os.path.join(a.outdir, name)
        os.makedirs(d, exist_ok=True)
        write_vtu(P, T, dom, fx, os.path.join(d, "slab.vtu"))
        shutil.copy(cell_src, os.path.join(d, a.cell))
        with open(os.path.join(d, "solver_slab.xml"), "w", encoding="utf-8") as fh:
            fh.write(layer_slab_xml(s, a.cell, s["iso"], s["aniso"], D, steps, save, dt,
                                    f"layer {D:g} mm2/ms, fibres along x", "along x"))
        runs.append(name)
        say(f"  {name:18s} layer isotropic {D:g} mm2/ms")
    run_script(os.path.join(a.outdir, "run_all.sh"), runs, a.solver, a.np, "the layer slab runs")
    say(f"\nWrote {len(runs)} run folders and {os.path.join(a.outdir, 'run_all.sh')} ({a.np} processes per run).")
    say("Then: python output/pipeline/measure_layer_cv.py " + a.outdir + " --heart-template " + a.template)
    with open(os.path.join(a.outdir, "layer_slab_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.outdir, 'layer_slab_report.txt')}")


if __name__ == "__main__":
    main()
