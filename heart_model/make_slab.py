#!/usr/bin/env python3
"""
make_slab.py -- run folders for calibrating the conductivity on a slab: a box of tissue meshed like the heart mesh,
                with straight fibres and a flat wavefront started at one end. The speed is then distance over time
                (measure_slab_cv.py), the standard definition behind the 0.6 / 0.3 m/s targets.

The slab
  Unstructured tetrahedra at the node density of the heart mesh (--like): random points, Delaunay-meshed and
  smoothed (optimal Delaunay smoothing), with no tetrahedron flatter than a 12 degree dihedral angle. The report
  compares edge lengths and angles with the heart mesh.
  DOMAIN_ID 1 = tissue, 2 = the end layer (tetrahedra with centroid x < 1.2 mm), stimulated over the whole end face.
  FIB_DIR along x ("along" runs: the front travels along the fibres) or along y ("across" runs).
The runs
  Every solver setting is copied from the heart XML (--template): time step, generalized-alpha, coupling and
  iterations, TTP model, ODE solver, the linear solver block, the stimulus pulse (amplitude, duration, start).
  Cell model: the epicardial TP06 file (--cell); measure_slab_cv.py corrects for the endocardial and mid-myocardial
  files from its check runs. No ECG, no restart files.
  Grid mode (--grid-iso, --grid-aniso; what measure_slab_cv.py needs): an along and an across run for every pair of
  Isotropic and Anisotropic conductivity. On this 1 mm mesh the speed across the fibres depends on the Anisotropic
  conductivity as well (a numerical effect of coarse elements with strong anisotropy, run of 30 October 2026), so
  both conductivities must vary together. Defaults in grid mode: 40 x 12 x 12 mm, 900 / 1800 steps, a frame every
  20 steps.
  Sweep mode (--d-along, --d-across; the first version): along runs at D_along = Isotropic + Anisotropic with
  Isotropic fixed, across runs at D_across = Isotropic with Anisotropic fixed. Defaults: 25 x 10 x 10 mm,
  800 / 1500 steps, a frame every 10 steps.

Writes, in --outdir
  grid_along_I<iso>_A<aniso>/, grid_across_I<iso>_A<aniso>/ (grid mode) or along_D<value>/, across_D<value>/ (sweep
                     mode): solver_slab.xml, slab.vtu, the TP06 file
  ttp/               copies of the template's TP06 files (for the check runs)
  run_all.sh         runs every slab simulation in turn (--solver, --np)
  slab_report.txt    the slab mesh against the heart mesh, the runs and the settings

Usage (from SimVascular_project_files)
  python output/pipeline/make_slab.py --like healthy_01_5pt/healthy01_5pt.vtu \\
         --template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml --outdir healthy_01_5pt/slab2 \\
         --grid-iso 0.022 0.026 0.030 --grid-aniso 0.100 0.112 0.124
  bash healthy_01_5pt/slab2/run_all.sh
"""
import argparse
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from scipy.spatial import Delaunay, cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


# ------------------------------------------------------------------ mesh
def tet_vol(P, T):
    X = P[T]
    return np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])) / 6.0


def dihedrals(P, T):
    """All six dihedral angles of every tetrahedron, degrees, shape (n, 6)."""
    X = P[T]
    n = []
    for f in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        a, b, c = X[:, f[0]], X[:, f[1]], X[:, f[2]]
        nn = np.cross(b - a, c - a)
        nn /= np.linalg.norm(nn, axis=1)[:, None]
        opp = X[:, [k for k in range(4) if k not in f][0]]
        nn *= -np.sign(np.einsum("ij,ij->i", nn, opp - a))[:, None]          # outward normals
        n.append(nn)
    return np.degrees(np.stack([np.pi - np.arccos(np.clip(np.einsum("ij,ij->i", n[i], n[j]), -1, 1))
                                for i in range(4) for j in range(i + 1, 4)], 1))


def edge_lengths(P, T):
    E = np.unique(np.sort(np.vstack([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)]), 1), axis=0)
    return np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)


def delaunay(P):
    T = Delaunay(P).simplices.astype(np.int64)
    v = tet_vol(P, T)
    T[v < 0] = T[v < 0][:, [0, 2, 1, 3]]
    v = np.abs(v)
    return T[v > 1e-6 * np.median(v)]                    # drops flat tetrahedra lying in a box face


def face_points(box, h, rng):
    """Points on the box surface: corners, edges at spacing h, and a jittered hexagonal lattice on every face."""
    L = [np.array([[x, y, z] for x in (0, box[0]) for y in (0, box[1]) for z in (0, box[2])], float)]
    for ax in range(3):
        s = np.linspace(0, box[ax], max(int(round(box[ax] / h)), 1) + 1)[1:-1]
        o = [k for k in range(3) if k != ax]
        for c0 in (0, box[o[0]]):
            for c1 in (0, box[o[1]]):
                q = np.zeros((len(s), 3))
                q[:, ax], q[:, o[0]], q[:, o[1]] = s, c0, c1
                L.append(q)
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        U, V = box[o[0]], box[o[1]]
        th = rng.uniform(0, np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        nmax = int(np.ceil(1.5 * max(U, V) / h)) + 2
        i, j = np.meshgrid(np.arange(-nmax, nmax + 1), np.arange(-nmax, nmax + 1), indexing="ij")
        uv = np.stack([(i + 0.5 * j) * h, j * h * np.sqrt(3) / 2], -1).reshape(-1, 2) @ R.T
        uv += rng.uniform(0, h, 2) + np.array([U / 2, V / 2]) + rng.normal(0, 0.05 * h, (uv.size // 2, 2))
        uv = uv[(uv[:, 0] > 0.5 * h) & (uv[:, 0] < U - 0.5 * h) & (uv[:, 1] > 0.5 * h) & (uv[:, 1] < V - 0.5 * h)]
        for c in (0, box[ax]):
            q = np.zeros((len(uv), 3))
            q[:, ax], q[:, o[0]], q[:, o[1]] = c, uv[:, 0], uv[:, 1]
            L.append(q)
    return np.vstack(L)


def slab_mesh(box, h, density, rng, n_smooth=30, bottom_gap=None):
    """Box mesh: surface points at spacing h; interior points placed at random so that the whole mesh has the given
    node density, then 30 rounds of optimal-Delaunay smoothing (Chen & Xu 2004) and removal of slivers by small random
    moves. This gives the edge-length spread and dihedral-angle distribution of the heart mesh (see the report).
    bottom_gap (fraction of h, default none = 0.3 like the other faces): the smallest distance of interior points from
    the bottom face z = 0, used by make_layer_slab.py to match the depth of the heart's first element layer."""
    lo_gap = np.array([0.3, 0.3, 0.3 if bottom_gap is None else bottom_gap]) * h
    F = face_points(box, h, rng)
    n_int = int(round(density * box.prod())) - len(F)
    I = rng.uniform(np.maximum(0.5 * h, lo_gap), box - 0.5 * h, (n_int, 3))
    I = I[cKDTree(F).query(I)[0] > 0.45 * h]
    P = np.vstack([F, I])
    nb = len(F)
    for _ in range(n_smooth):                            # optimal Delaunay triangulation smoothing
        T = delaunay(P)
        v = tet_vol(P, T)
        X = P[T]
        A = 2 * np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
        b = np.stack([np.einsum("ij,ij->i", X[:, k], X[:, k]) - np.einsum("ij,ij->i", X[:, 0], X[:, 0])
                      for k in (1, 2, 3)], axis=1)
        cc = np.linalg.solve(A, b[..., None])[..., 0]
        cen = X.mean(1)
        far = np.linalg.norm(cc - cen, axis=1) > h
        cc[far] = cen[far]
        num = np.zeros((len(P), 3))
        den = np.zeros(len(P))
        for k in range(4):
            np.add.at(num, T[:, k], v[:, None] * cc)
            np.add.at(den, T[:, k], v)
        P = np.vstack([P[:nb], np.clip(num[nb:] / den[nb:, None], lo_gap, box - 0.3 * h)])
    on_face = np.isclose(P, 0.0, atol=1e-9) | np.isclose(P, box, atol=1e-9)
    movable = on_face.sum(1) <= 1
    T = delaunay(P)
    md = dihedrals(P, T).min(1)
    nbad = int((md < 12).sum())
    for _ in range(60):
        if nbad == 0:
            break
        nodes = np.unique(T[md < 12])
        nodes = nodes[movable[nodes]]
        Q = P.copy()
        step = rng.normal(0, 0.12 * h, (len(nodes), 3))
        step[on_face[nodes]] = 0.0                       # a face node moves only within its face
        Q[nodes] += step
        inner = ~on_face[nodes].any(1)
        Q[nodes[inner]] = np.clip(Q[nodes[inner]], lo_gap, box - 0.3 * h)
        Q[nodes[~inner]] = np.clip(Q[nodes[~inner]], 0.0, box)
        T2 = delaunay(Q)
        md2 = dihedrals(Q, T2).min(1)
        if (md2 < 12).sum() < nbad:
            P, T, md, nbad = Q, T2, md2, int((md2 < 12).sum())
    used = np.unique(T)
    if len(used) != len(P):                              # renumber if a point ended up in no tetrahedron
        mp = -np.ones(len(P), np.int64)
        mp[used] = np.arange(len(used))
        P, T = P[used], mp[T]
    return P, T, nbad


def read_vtu(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"could not read {path}")
    return g


def write_vtu(P, T, dom, fib, path):
    g = vtk.vtkUnstructuredGrid()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P, dtype=np.float64), deep=True))
    g.SetPoints(pts)
    ca = vtk.vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 4 * len(T) + 1, 4, dtype=np.int64), deep=True),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(T.ravel(), dtype=np.int64), deep=True))
    g.SetCells(vtk.VTK_TETRA, ca)
    for name, arr in (("DOMAIN_ID", np.ascontiguousarray(dom, dtype=np.int32)),
                      ("FIB_DIR", np.ascontiguousarray(fib, dtype=np.float64))):
        va = numpy_to_vtk(arr, deep=True)
        va.SetName(name)
        g.GetCellData().AddArray(va)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()                              # data inline: every ParaView opens it
    if not w.Write():
        sys.exit(f"could not write {path}")


# ------------------------------------------------------------------ XML
def template_settings(path):
    raw = open(path, encoding="utf-8").read()
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", raw, flags=re.S).encode("utf-8"))
    gsp = root.find("GeneralSimulationParameters")
    eq = root.find("Add_equation")
    doms = eq.findall("Domain")
    d1 = doms[0]
    stim = next((d.find("Stimulus") for d in doms if d.find("Stimulus") is not None), None)
    if stim is None:
        sys.exit(f"{path}: no stimulus domain to copy the pulse from")
    ls = re.search(r"<LS\b.*?</LS>", re.sub(r"<!--.*?-->", "", raw, flags=re.S), re.S)
    if ls is None:
        sys.exit(f"{path}: no <LS> block")
    txt = lambda e, k: e.findtext(k).strip()
    return dict(
        dt=txt(gsp, "Time_step_size"), rho=txt(gsp, "Spectral_radius_of_infinite_time_step"),
        coupled=txt(eq, "Coupled"), min_it=txt(eq, "Min_iterations"), max_it=txt(eq, "Max_iterations"),
        tol=txt(eq, "Tolerance"), model=txt(d1, "Electrophysiology_model"), ode=txt(d1, "ODE_solver"),
        iso=float(txt(d1, "Isotropic_conductivity")), aniso=float(txt(d1, "Anisotropic_conductivity")),
        amp=txt(stim, "Amplitude"), start=txt(stim, "Start_time"), dur=txt(stim, "Duration"),
        cyc=txt(stim, "Cycle_length"), ls=ls.group(0))


def slab_xml(s, cell, iso, aniso, steps, save, label, fibres):
    def dom(i, stim):
        st = (f"""
    <Stimulus type="Istim">
      <Amplitude> {s['amp']} </Amplitude> <Start_time> {s['start']} </Start_time>
      <Duration> {s['dur']} </Duration> <Cycle_length> {s['cyc']} </Cycle_length>
    </Stimulus>""" if stim else "")
        return f"""  <Domain id="{i}">   <!-- {'end layer, stimulated' if stim else 'tissue'} -->
    <Electrophysiology_model> {s['model']} </Electrophysiology_model>
    <Isotropic_conductivity> {iso:.6f} </Isotropic_conductivity>
    <Anisotropic_conductivity> {aniso:.6f} </Anisotropic_conductivity>
    <Include_xml> {cell} </Include_xml>{st}
    <ODE_solver> {s['ode']} </ODE_solver>
  </Domain>"""
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- =====================================================================
     Slab run for conductivity calibration ({label}), written by make_slab.py.
     Mesh slab.vtu: DOMAIN_ID 1 = tissue, 2 = end layer x < 1.2 mm (stimulated); fibres {fibres}.
     Conductivity: isotropic {iso:.6f}, anisotropic {aniso:.6f} mm2/ms; cell model {cell}.
     Solver settings copied from the heart XML. Time_step_size {s['dt']} ms x Number_of_time_steps {steps}.
     ===================================================================== -->
<svMultiPhysicsFile version="0.1">

<GeneralSimulationParameters>
  <Continue_previous_simulation> false </Continue_previous_simulation>
  <Number_of_spatial_dimensions> 3 </Number_of_spatial_dimensions>
  <Number_of_time_steps> {steps} </Number_of_time_steps>
  <Time_step_size> {s['dt']} </Time_step_size>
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

{dom(1, False)}
{dom(2, True)}

  <Output type="Spatial">
    <Membrane_potential> true </Membrane_potential>
    <Ionic_state_variables> false </Ionic_state_variables>
  </Output>

  {s['ls']}

</Add_equation>

</svMultiPhysicsFile>
"""


def mesh_stats(P, T):
    L = edge_lengths(P, T)
    d = dihedrals(P, T)
    v = np.abs(tet_vol(P, T))
    return dict(nodes=len(P), tets=len(T), edge=L.mean(), edge_sd=L.std(), e1=np.percentile(L, 1),
                e99=np.percentile(L, 99), vol=v.mean(), dens=len(P) / v.sum(), dmin=d.min(), d1=np.percentile(d, 1),
                d50=np.percentile(d, 50), d99=np.percentile(d, 99), dmax=d.max(), total=v.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--like", required=True, help="the heart solver mesh, whose element size the slab copies")
    ap.add_argument("--template", required=True, help="the heart solver XML, whose settings the slab runs copy")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--grid-iso", type=float, nargs="+", default=None,
                    help="grid mode: Isotropic conductivities, mm2/ms (with --grid-aniso)")
    ap.add_argument("--grid-aniso", type=float, nargs="+", default=None,
                    help="grid mode: Anisotropic conductivities, mm2/ms (with --grid-iso)")
    ap.add_argument("--length", type=float, default=None, help="slab length along x, mm (grid 40, sweep 25)")
    ap.add_argument("--width", type=float, default=None, help="slab width and height, mm (grid 12, sweep 10)")
    ap.add_argument("--cell", default="ttp_epicardium_parameters.xml",
                    help="TP06 file for the slab (default the epicardial one; it must sit next to the template)")
    ap.add_argument("--d-along", type=float, nargs="+", default=None,
                    help="sweep mode: D_along values, mm2/ms (default: the template's, 0.14, 0.18, 0.22, 0.26)")
    ap.add_argument("--d-iso-along", type=float, default=0.025, help="sweep mode: Isotropic in the along runs")
    ap.add_argument("--d-across", type=float, nargs="+", default=None,
                    help="sweep mode: D_across values, mm2/ms (default: the template's, 0.020, 0.028, 0.036, 0.044)")
    ap.add_argument("--d-aniso-across", type=float, default=0.15, help="sweep mode: Anisotropic in the across runs")
    ap.add_argument("--steps-along", type=int, default=None, help="time steps of an along run (grid 900, sweep 800)")
    ap.add_argument("--steps-across", type=int, default=None, help="time steps of an across run (grid 1800, sweep 1500)")
    ap.add_argument("--save-every", type=int, default=None, help="frame interval in time steps (grid 20, sweep 10)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics",
                    help="solver executable, for run_all.sh")
    ap.add_argument("--np", type=int, default=4, help="MPI processes per slab run, for run_all.sh (default 4)")
    a = ap.parse_args()
    grid = a.grid_iso is not None or a.grid_aniso is not None
    if grid and (a.grid_iso is None or a.grid_aniso is None):
        sys.exit("grid mode needs both --grid-iso and --grid-aniso")
    for k, g_val, s_val in (("length", 40.0, 25.0), ("width", 12.0, 10.0), ("steps_along", 900, 800),
                            ("steps_across", 1800, 1500), ("save_every", 20, 10)):
        if getattr(a, k) is None:
            setattr(a, k, g_val if grid else s_val)

    s = template_settings(a.template)
    tdir = os.path.dirname(os.path.abspath(a.template))
    cell_src = os.path.join(tdir, a.cell)
    if not os.path.isfile(cell_src):
        sys.exit(f"{cell_src} not found: the TP06 file must sit next to the template XML")
    if not grid:
        d_along = a.d_along or [s["iso"] + s["aniso"], 0.14, 0.18, 0.22, 0.26]
        d_across = a.d_across or [s["iso"], 0.020, 0.028, 0.036, 0.044]
        if a.d_iso_along >= min(d_along):
            sys.exit("--d-iso-along must be below every D_along")
    os.makedirs(os.path.join(a.outdir, "ttp"), exist_ok=True)
    cells = sorted(f for f in os.listdir(tdir) if f.startswith("ttp_") and f.endswith(".xml"))
    for f in cells:                                       # all TP06 files, for measure_slab_cv.py's check runs
        shutil.copy(os.path.join(tdir, f), os.path.join(a.outdir, "ttp", f))

    # ---- the heart mesh
    say("make_slab.py: conductivity calibration on a slab")
    hm = read_vtu(a.like)
    HP = vtk_to_numpy(hm.GetPoints().GetData()).astype(float)
    HT = vtk_to_numpy(hm.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    hs = mesh_stats(HP, HT)

    # ---- the slab mesh, at the heart's node density
    box = np.array([a.length, a.width, a.width])
    h = hs["edge"]
    dens = hs["dens"]
    for it in range(3):
        P, T, nbad = slab_mesh(box, h, dens, np.random.default_rng(a.seed))
        st = mesh_stats(P, T)
        if abs(st["dens"] / hs["dens"] - 1) < 0.005:
            break
        dens *= hs["dens"] / st["dens"]
    if nbad:
        say(f"  note: {nbad} tetrahedra keep a dihedral angle below 12 degrees")
    if abs(st["total"] - box.prod()) > 1e-6 * box.prod():
        sys.exit(f"slab volume {st['total']:.4f} mm3 is not the box volume {box.prod():.4f}: mesh error")
    cen = P[T].mean(1)
    dom = np.where(cen[:, 0] < 1.2, 2, 1).astype(np.int32)
    face0 = np.where(np.isclose(P[:, 0], 0.0))[0]
    if not np.isin(face0, T[dom == 2]).all():
        sys.exit("the stimulated layer does not cover the whole end face: mesh error")
    say(f"\nSlab {a.length:g} x {a.width:g} x {a.width:g} mm, seed {a.seed}; compared with the heart mesh {a.like}:")
    say(f"  {'':22s} {'heart':>12s} {'slab':>12s}")
    for lab, k, f in (("nodes", "nodes", "{:,}"), ("tetrahedra", "tets", "{:,}"), ("nodes per mm3", "dens", "{:.3f}"),
                      ("mean edge, mm", "edge", "{:.3f}"), ("edge sd, mm", "edge_sd", "{:.3f}"),
                      ("edge 1st pct, mm", "e1", "{:.3f}"), ("edge 99th pct, mm", "e99", "{:.3f}"),
                      ("mean tet volume, mm3", "vol", "{:.4f}"), ("smallest dihedral, deg", "dmin", "{:.1f}"),
                      ("dihedral 1st pct, deg", "d1", "{:.1f}"), ("dihedral median, deg", "d50", "{:.1f}"),
                      ("dihedral 99th pct, deg", "d99", "{:.1f}"), ("largest dihedral, deg", "dmax", "{:.1f}")):
        say(f"  {lab:22s} {f.format(hs[k]):>12s} {f.format(st[k]):>12s}")
    say(f"  stimulated end layer: {int((dom == 2).sum()):,} tetrahedra (centroid x < 1.2 mm), "
        f"{np.abs(tet_vol(P, T[dom == 2])).sum():.0f} mm3")

    # ---- run folders
    runs = []
    if grid:
        for kind, steps in (("along", a.steps_along), ("across", a.steps_across)):
            for iso in a.grid_iso:
                for an in a.grid_aniso:
                    runs.append((kind, f"grid_{kind}_I{iso:.4f}_A{an:.4f}", iso, an, steps))
    else:
        for D in d_along:
            runs.append(("along", f"along_D{D:.4f}", a.d_iso_along, D - a.d_iso_along, a.steps_along))
        for D in d_across:
            runs.append(("across", f"across_D{D:.4f}", D, a.d_aniso_across, a.steps_across))
    fx = np.tile([1.0, 0.0, 0.0], (len(T), 1))
    fy = np.tile([0.0, 1.0, 0.0], (len(T), 1))
    say(f"\nRuns ({len(runs)}), cell model {a.cell}, frames every {a.save_every} steps:")
    for kind, name, iso, aniso, steps in runs:
        d = os.path.join(a.outdir, name)
        os.makedirs(d, exist_ok=True)
        write_vtu(P, T, dom, fx if kind == "along" else fy, os.path.join(d, "slab.vtu"))
        shutil.copy(cell_src, os.path.join(d, a.cell))
        lab = (f"{kind} the fibres, Isotropic {iso:.4f}, Anisotropic {aniso:.4f}" if grid else
               f"along the fibres, D_along {iso + aniso:.4f}" if kind == "along" else
               f"across the fibres, D_across {iso:.4f}")
        xml = slab_xml(s, a.cell, iso, aniso, steps, a.save_every, lab, "along x" if kind == "along" else "along y")
        if "--" in re.sub(r"<!--|-->", "", xml):
            sys.exit("internal error: '--' inside an XML comment")
        ET.fromstring(xml.encode("utf-8"))                  # well-formed
        with open(os.path.join(d, "solver_slab.xml"), "w", encoding="utf-8") as fh:
            fh.write(xml)
        say(f"  {name:30s} Isotropic {iso:.6f}, Anisotropic {aniso:.6f} mm2/ms, {steps} steps "
            f"({steps * float(s['dt']):g} ms)")
    sh = os.path.join(a.outdir, "run_all.sh")
    with open(sh, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_slab.py: runs every slab simulation in this folder, one after the other\n"
                 "cd \"$(dirname \"$0\")\" || exit 1\n"
                 f"for d in {' '.join(r[1] for r in runs)}; do\n"
                 f"  echo \"== $d\"\n"
                 f"  (cd \"$d\" && mpiexec -n {a.np} {a.solver} solver_slab.xml > solver.log 2>&1) || "
                 "{ echo \"   failed: see $d/solver.log\"; exit 1; }\n"
                 "done\necho \"all slab runs done\"\n")
    os.chmod(sh, 0o755)
    say(f"\nSettings copied from {a.template}: Time_step_size {s['dt']}, spectral radius {s['rho']}, Coupled "
        f"{s['coupled']}, iterations {s['min_it']}-{s['max_it']}, {s['model']} with ODE solver {s['ode']}, the <LS> "
        f"block, stimulus {s['amp']} for {s['dur']} ms from {s['start']} ms.")
    say(f"Wrote {len(runs)} run folders and {sh} ({a.np} processes per run).")
    with open(os.path.join(a.outdir, "slab_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.outdir, 'slab_report.txt')}")


if __name__ == "__main__":
    main()
