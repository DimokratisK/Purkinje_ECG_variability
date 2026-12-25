#!/usr/bin/env python3
"""
calibrate_cable.py -- Isotropic_conductivity of the Purkinje network for a target conduction speed, measured with
                      svMultiPhysics itself: 1D cables discretised as the networks of make_purkinje.py (0.5 mm line
                      elements, the root's two stimulus elements) with R28's time step, solver settings and stimulus
                      pulse; then the whole network of seed 1 on its own at the value found.

Why
  In a simulation the speed of a front depends on the conductivity and also on the element size and the time step
  (Niederer et al. 2011), so the conductivity for a target speed is found by running the solver on the discretisation
  that will be used and reading the speed off, as openCARP's tuneCV does (Costa et al. 2013) and as this project's
  slab and layer calibrations did (Runs_Log.xlsx, Methods). The network's speed sets when each junction fires; the
  virtual test assumed 2, 3 or 4 m/s along the network (Purkinje/log.md section 12; Alvarez-Barrientos et al. 2025).
  A network differs from a straight cable in two ways, which the last two checks measure: its element lengths vary
  (seed 1: 0.33-0.73 mm, median 0.50 mm), and at every branch point one fibre drives two. svMultiPhysics' fibres have
  no diameter, so each branch point has a geometric ratio of 2 and slows the front as a step increase of diameter
  would (Goldstein & Rall 1974).

Model (svMultiPhysics source, physics/electrophysiology/src/cep.cpp, cep_1d)
  A mesh read with <Set_mesh_as_fibers> true is a set of 2-node line elements; the monodomain equation along them
  uses one conductivity, Isotropic_conductivity (plus Anisotropic_conductivity if one is given; none is given here).
  svMultiPhysics has no Purkinje cell model (AP, BO, FN, TTP), so the network uses the endocardial TP06 file, as the
  solver's own Purkinje test cases do. A node shared by a stimulus element and an ordinary element is integrated with
  both domains and the two results averaged (cep_ion.cpp), in the cables exactly as at each network root.

Step 1 -- make
  cable_D<D>/ for each --grid conductivity (default 0.5 1 2 4 8 mm2/ms): a straight cable of --length mm (default 80)
  in --element mm line elements (default 0.5, the networks' median); its first --stim-elements elements (default 2,
  as each network root) in domain 2 with the template's pulse (amplitude, duration) from its earliest start time
  (R28: 1.0 ms), the rest in domain 1, every element at D. Copied from --template (R28's XML): Time_step_size,
  Spectral_radius_of_infinite_time_step, Coupled, Min/Max_iterations, Tolerance, the model, ODE_solver, the <LS>
  block, the pulse. --t-end ms (default 120) of simulated time, a frame every time step. Each folder: cable.vtu,
  cable_domain.dat, the TP06 file, solver.xml, run.json. run_all.sh runs the folders that have no results yet
  (mpiexec -n --np, default 1; --solver). Folders with results are kept unless --force.
Step 2 -- measure, first call: fit and check runs
  Each cable: activation time of every node, the first up-crossing of -20 mV, linear between frames (the run log's
  rule); speed = 1 / slope of a straight line of activation time against distance along the cable, from --window START
  mm after the stimulus elements to END mm before the far end (default 10 10); also each half of that window, the
  scatter about the line, and the launch latency (stimulus start to activation at the end of the stimulus elements).
  Fit: log speed against log conductivity, quadratic with 4 or more runs (as the layer calibration); the conductivity
  for each --targets speed (default 2 3 4 m/s) is read off inside the range of the runs only, never extrapolated.
  Writes, with run_checks.sh:
    check_v<T>/          a cable at the solution for T                    -> speed within --tolerance (2%) of T
    check_v<T>_halfdt/   the same at half the time step, same frame times -> speed change within --dt-tolerance (3%);
                                                                             more: the value holds at the template's
                                                                             time step only (as R28's layer)
    check_path_v<N>/     a cable with the element lengths of the longest root-to-tip path of --network, at the
                         solution for the network target N (--network-target, default 2.0 m/s)
    network_D<D>/        the whole network of --network (default seed 1) on its own at the solution for N: domain 1 =
                         network, 2 and 3 = the roots' stimulus elements with their sites' start times (network.json)
Step 3 -- measure, second call: verdicts
  Cables: each check within tolerance -> VERIFIED, and the checks join the fit (refined value). Half step: converged
  or "holds at <dt> ms only". Path cable: its speed against the straight cable's at the same value.
  Network (no muscle: the junctions are sealed ends): every node must activate. Per tree, from the end of its stimulus
  elements: launch latency; least squares of activation time T on path length p and branch points passed b,
  T = c + p / v_s + delta b (v_s: speed between branch points; delta: delay per branch point); and the
  eikonal-equivalent speed v_eq = sum(p^2) / sum(p T) over the junctions, the speed an eikonal model such as the
  virtual test's would need to give the same junction times. v_eq within the tolerance of N -> network VERIFIED.
  Otherwise the script proposes the value that should give N (from the branch-point fit with one network run; by
  interpolation between network runs once there are two), writes network_D<new>/ and run_network.sh, and the next
  call checks it. Both values are reported: the cable value (the speed of an unbranched fibre) and the network value
  (the junction times the virtual test assumed); the report recommends the network value for the first coupled run,
  which tests the virtual test's prediction. The junction times are also compared with the virtual test's own
  assumption, which adds the launch delays it fitted to R28's stimulus blocks (--virtual-test, optional).
  Each network folder gets network_activation.vtu (per node: activation, path length, eikonal time at N, difference,
  branch points; open in ParaView, colour by activation_ms) and network_activation.png. A network run writes about
  110 MB of frames (one every --network-frame-ms, default 0.5 ms).
  Another --network-target later: its network run is written (run_network.sh). --rewrite-checks deletes the check,
  path and network runs and writes new ones at the current fit.

Step 4 -- check: a network alone at a given conductivity (log.md section 23, A3: the members of an ensemble)
  For each --networks folder, --out/<folder name>/network_D<D>/: the network alone as in step 2 (its files copied
  unchanged, the roots' stimulus elements at their start times), at --D (default: --calibration's network value,
  run_b's 3.661371 mm2/ms), with the settings, cell file, cable fit, threshold and frame interval of --calibration
  (default Purkinje/cable_calibration_b/calibration.json); run_network.sh in --out runs the folders without results.
  The same command again: each run measured as in step 3 (every node must activate; v_eq over the junctions); v_eq
  within the tolerance (2%) of the target (default: --calibration's, 3.07 m/s) -> VERIFIED at that value.
  Otherwise step 3's rule proposes this network's own value (its branch-point fit with one run, interpolation with
  two or more, inside the cable runs' range); it is written, run and checked by the next call. Each network's
  --out/<name>/calibration.json has measure's form (state final, result.network), so make_purkinje_run.py make
  --calibration reads it as it reads the calibration of step 3; its cable value is --calibration's.

Writes, in --out (default Purkinje/cable_calibration)
  make_report.txt / calibration_report.txt   everything printed by make / by the last measure call
  calibration.json         every setting, input md5, run result, fit, check and verdict, software versions
  calibration_fit.png      speed against conductivity: runs, fit, targets, network runs (v_eq)

Usage (from SimVascular_project_files; needs numpy, scipy, vtk >= 9, matplotlib)
  python3 Purkinje/scripts/calibrate_cable.py make
  bash Purkinje/cable_calibration/run_all.sh
  python3 Purkinje/scripts/calibrate_cable.py measure
  bash Purkinje/cable_calibration/run_checks.sh
  python3 Purkinje/scripts/calibrate_cable.py measure
  (if that call writes run_network.sh: bash Purkinje/cable_calibration/run_network.sh, then measure again)
  python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/order_test/networks/fixed/seed02
  bash Purkinje/ensemble_E1/calibration/run_network.sh
  python3 Purkinje/scripts/calibrate_cable.py check --networks Purkinje/order_test/networks/fixed/seed02
  (writes check_report.txt in --out and calibration.json per network)

Sources
  Costa CM, Hoetzl E, Rocha BM, Prassl AJ, Plank G. Automatic parameterization strategy for cardiac
    electrophysiology simulations. Comput Cardiol 2013;40:373-376 (openCARP tuneCV).
  Niederer SA, Kerfoot E, Benson AP, et al. Verification of cardiac tissue electrophysiology simulators using an
    N-version benchmark. Phil Trans R Soc A 2011;369:4331-4351.
  Goldstein SS, Rall W. Changes of action potential shape and velocity for changing core conductor geometry. Biophys J
    1974;14:731-757.
  Alvarez-Barrientos F, Salinas-Camus M, Pezzuto S, Sahli Costabal F. Probabilistic learning of the Purkinje network
    from the electrocardiogram. Med Image Anal 2025;101:103460.
  ten Tusscher KHWJ, Panfilov AV. Alternans and spiral breakup in a human ventricular tissue model. Am J Physiol Heart
    Circ Physiol 2006;291:H1088-H1100.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np
import scipy
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

VERSION = "2026-12-04"
SOLVER = "/opt/svmultiphysics/2026-10-20/bin/svmultiphysics"
CABLE_DOMAIN, STIM_DOMAIN = 1, 2
NET_DOMAIN = 1                       # make_purkinje.py: network 1; stimulus 2 (start 1 ms), 3 (start 6 ms)
MIN_JUNCTION_PATH_MM = 20.0          # junctions closer than this to their root's stimulus elements: not in v_eq
FIT_FROM_MM = 5.0                    # nodes closer than this to the stimulus elements: not in the branch-point fit
CHECK_OUT = "Purkinje/ensemble_E1/calibration"   # check: default --out
COORD_TOL_MM = 1e-3                  # result frames must sit on the mesh nodes to this distance
SOURCES = {
    "procedure": "Costa CM, Hoetzl E, Rocha BM, Prassl AJ, Plank G. Automatic parameterization strategy for cardiac "
                 "electrophysiology simulations. Comput Cardiol 2013;40:373-376 (openCARP tuneCV); this project's "
                 "slab and layer calibrations (Runs_Log.xlsx, Methods): grid of runs, log-log fit, check run, half "
                 "time step",
    "discretisation": "Niederer SA et al. Verification of cardiac tissue electrophysiology simulators using an N-version "
                      "benchmark. Phil Trans R Soc A 2011;369:4331-4351: the speed depends on element size and time "
                      "step",
    "branch_points": "Goldstein SS, Rall W. Changes of action potential shape and velocity for changing core conductor "
                     "geometry. Biophys J 1974;14:731-757",
    "network_speed": "Alvarez-Barrientos F, Salinas-Camus M, Pezzuto S, Sahli Costabal F. Probabilistic learning of "
                     "the Purkinje network from the electrocardiogram. Med Image Anal 2025;101:103460: 2-4 m/s",
    "solver": "svMultiPhysics (github.com/SimVascular/svMultiPhysics): cep.cpp cep_1d (fibre meshes: conductivity "
              "Isotropic + Anisotropic), cep_ion.cpp (node in two domains: both integrated, averaged), CepMod.cpp "
              "(stimulus pulse)",
    "cell_model": "ten Tusscher KHWJ, Panfilov AV. Am J Physiol Heart Circ Physiol 2006;291:H1088-H1100 (TP06), "
                  "endocardial parameter file",
}

LINES = []
FAILED = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)
    return bool(ok)


def stop(msg):
    say("\n" + msg)
    raise SystemExit(1)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def software():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                vtk=vtk.vtkVersion.GetVTKVersion())


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


# ------------------------------------------------------------------------------------------------------------- VTK
def read_vtu(path):
    if not os.path.isfile(path):
        stop(f"{path} not found")
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        stop(f"could not read {path}")
    return g


def lines_of(g, path):
    """Points and 2-node line elements of a fibre mesh; stops on any other cell type."""
    X = vtk_to_numpy(g.GetPoints().GetData()).astype(np.float64)
    types = np.array([g.GetCellType(i) for i in range(g.GetNumberOfCells())])
    if len(types) == 0 or not np.all(types == vtk.VTK_LINE):
        stop(f"{path}: every cell must be a 2-node line (VTK_LINE)")
    E = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 2)
    return X, E


def write_line_vtu(path, X, E, point_arrays=None, cell_arrays=None):
    """Line mesh written as make_purkinje.py writes the networks: float64 points, GlobalNodeID (1-based), zlib, binary."""
    g = vtk.vtkUnstructuredGrid()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(X, dtype=np.float64), deep=True))
    g.SetPoints(pts)
    ca = vtk.vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 2 * len(E) + 1, 2, dtype=np.int64), deep=True),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(E.ravel(), dtype=np.int64), deep=True))
    g.SetCells(vtk.VTK_LINE, ca)
    arrays = [("GlobalNodeID", np.arange(1, len(X) + 1, dtype=np.int32), g.GetPointData())]
    arrays += [(k, v, g.GetPointData()) for k, v in (point_arrays or {}).items()]
    arrays += [(k, v, g.GetCellData()) for k, v in (cell_arrays or {}).items()]
    for name, arr, where in arrays:
        va = numpy_to_vtk(np.ascontiguousarray(arr), deep=True)
        va.SetName(name)
        where.AddArray(va)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.SetIdTypeToInt32()
    w.SetHeaderTypeToUInt32()
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    if not w.Write():
        stop(f"could not write {path}")


# ------------------------------------------------------------------------------------------------------- template
def template_settings(path):
    """R28's solver settings: everything a cable run copies."""
    raw = open(path, encoding="utf-8").read()
    clean = strip_comments(raw)
    root = ET.fromstring(clean.encode("utf-8"))
    gsp, eq = root.find("GeneralSimulationParameters"), root.find("Add_equation")
    if gsp is None or eq is None or eq.get("type") != "CEP":
        stop(f"{path}: not a CEP solver XML")
    txt = lambda e, k: (e.findtext(k) or "").strip()
    doms = eq.findall("Domain")
    models = {txt(d, "Electrophysiology_model") for d in doms}
    odes = {txt(d, "ODE_solver") for d in doms}
    if len(models) != 1 or len(odes) != 1:
        stop(f"{path}: its domains differ in Electrophysiology_model or ODE_solver ({models}, {odes})")
    stims = [d.find("Stimulus") for d in doms if d.find("Stimulus") is not None]
    if not stims:
        stop(f"{path}: no stimulus to copy the pulse from")
    pulses = {(txt(s, "Amplitude"), txt(s, "Duration"), txt(s, "Cycle_length")) for s in stims}
    if len(pulses) != 1:
        stop(f"{path}: its stimulus pulses differ ({sorted(pulses)})")
    amp, dur, cyc = pulses.pop()
    ls = re.search(r"<LS\b.*?</LS>", clean, re.S)
    if ls is None:
        stop(f"{path}: no <LS> block")
    return dict(dt=float(txt(gsp, "Time_step_size")), rho=txt(gsp, "Spectral_radius_of_infinite_time_step"),
                coupled=txt(eq, "Coupled"), min_it=txt(eq, "Min_iterations"), max_it=txt(eq, "Max_iterations"),
                tol=txt(eq, "Tolerance"), model=models.pop(), ode=odes.pop(), amp=amp, dur=dur, cyc=cyc,
                starts=sorted({float(txt(s, "Start_time")) for s in stims}), ls=ls.group(0))


def run_xml(s, header, mesh, dat, cell, D, dt, steps, save, stims, mesh_name):
    """stims: list of (domain id, start time ms, comment); every domain at conductivity D, domain 1 not stimulated."""
    def dom(i, what, start=None):
        st = ("" if start is None else f"""
    <Stimulus type="Istim">
      <Amplitude> {s['amp']} </Amplitude> <Start_time> {float(start)!r} </Start_time>
      <Duration> {s['dur']} </Duration> <Cycle_length> {s['cyc']} </Cycle_length>
    </Stimulus>""")
        return f"""  <Domain id="{i}">   <!-- {what} -->
    <Electrophysiology_model> {s['model']} </Electrophysiology_model>
    <Isotropic_conductivity> {D:.6f} </Isotropic_conductivity>
    <Include_xml> {cell} </Include_xml>{st}
    <ODE_solver> {s['ode']} </ODE_solver>
  </Domain>"""
    blocks = [dom(1, "network" if mesh_name == "purkinje" else "cable")]
    blocks += [dom(i, what, start) for i, start, what in stims]
    head = "\n".join("     " + h for h in header)
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- =====================================================================
{head}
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

<Add_mesh name="{mesh_name}">
  <Set_mesh_as_fibers> true </Set_mesh_as_fibers>
  <Mesh_file_path> {mesh} </Mesh_file_path>
  <Domain_file_path> {dat} </Domain_file_path>
</Add_mesh>

<Add_equation type="CEP">
  <Coupled> {s['coupled']} </Coupled>
  <Min_iterations> {s['min_it']} </Min_iterations>
  <Max_iterations> {s['max_it']} </Max_iterations>
  <Tolerance> {s['tol']} </Tolerance>

{chr(10).join(blocks)}

  <Output type="Spatial">
    <Membrane_potential> true </Membrane_potential>
    <Ionic_state_variables> false </Ionic_state_variables>
  </Output>

  {s['ls']}

</Add_equation>

</svMultiPhysicsFile>
"""


def parse_run_xml(path):
    root = ET.fromstring(strip_comments(open(path, encoding="utf-8").read()).encode("utf-8"))
    g = root.find("GeneralSimulationParameters")
    doms = {int(d.get("id")): d for d in root.find("Add_equation").findall("Domain")}
    starts = {i: float(d.find("Stimulus").findtext("Start_time")) for i, d in doms.items()
              if d.find("Stimulus") is not None}
    Ds = {float(d.findtext("Isotropic_conductivity")) for d in doms.values()}
    if len(Ds) != 1:
        stop(f"{path}: the domains differ in Isotropic_conductivity")
    return dict(dt=float(g.findtext("Time_step_size")), steps=int(g.findtext("Number_of_time_steps")),
                save=int(g.findtext("Increment_in_saving_VTK_files")), D=Ds.pop(), starts=starts,
                mesh=root.find("Add_mesh").findtext("Mesh_file_path").strip(),
                dat=root.find("Add_mesh").findtext("Domain_file_path").strip())


# --------------------------------------------------------------------------------------------------------- geometry
def chain_cable(lengths):
    """A straight cable along x whose elements have the given lengths, in order from x = 0."""
    x = np.r_[0.0, np.cumsum(lengths)]
    X = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    E = np.c_[np.arange(len(lengths)), np.arange(1, len(lengths) + 1)]
    return X, E


def load_network(folder):
    """A network of make_purkinje.py: points, elements, domains, the trees (one per root), each tree's root, stimulus
    elements, end of the stimulus elements, site name and start time; per node the path length from its root, the
    branch points passed and its tree; the tips (junctions)."""
    X, E = lines_of(read_vtu(os.path.join(folder, "purkinje.vtu")), os.path.join(folder, "purkinje.vtu"))
    dom = np.loadtxt(os.path.join(folder, "purkinje_domain.dat"), dtype=np.int64).ravel()
    if len(dom) != len(E):
        stop(f"{folder}: {len(dom)} domains for {len(E)} elements")
    info = json.load(open(os.path.join(folder, "network.json"), encoding="utf-8"))
    n = len(X)
    deg = np.bincount(E.ravel(), minlength=n)
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    ncomp, comp = connected_components(A, directed=False)
    if ncomp != n - len(E):
        stop(f"{folder}: the network has loops ({ncomp} pieces, {n} nodes, {len(E)} elements)")
    elen = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
    # site of each set of stimulus elements, and the start time of each stimulus domain (network.json)
    site_of, start_of = {}, {}
    for site, rec in info["per_site"].items():
        fe = tuple(sorted(int(e) for e in rec["first_elements"]))
        site_of[fe] = site
        for e in fe:
            d = int(dom[e])
            if d == NET_DOMAIN:
                stop(f"{folder}: {site}'s first element {e} is in the network domain")
            if d in start_of and abs(start_of[d] - float(rec["start_ms"])) > 1e-9:
                stop(f"{folder}: domain {d} has two start times in network.json")
            start_of[d] = float(rec["start_ms"])
    trees = []
    stim_el = np.flatnonzero(dom != NET_DOMAIN)
    for c in range(ncomp):
        se = stim_el[comp[E[stim_el, 0]] == c]
        if len(se) == 0:
            stop(f"{folder}: a tree of {int((comp == c).sum())} nodes has no stimulus elements")
        nodes = np.unique(E[se].ravel())
        roots = nodes[deg[nodes] == 1]
        if len(roots) != 1:
            stop(f"{folder}: a tree's stimulus elements hold {len(roots)} end nodes, not one root")
        site = site_of.get(tuple(sorted(int(e) for e in se)))
        if site is None:
            stop(f"{folder}: stimulus elements {sorted(se.tolist())} are not any site's first_elements in network.json")
        doms_ = {int(d) for d in dom[se]}
        if len(doms_) != 1:
            stop(f"{folder}: {site}'s stimulus elements are in more than one domain")
        trees.append(dict(site=site, root=int(roots[0]), stim=se, domain=doms_.pop(), comp=c))
    trees.sort(key=lambda t: list(info["per_site"]).index(t["site"]))
    adj = [[] for _ in range(n)]
    for e, (p, q) in enumerate(E):
        adj[p].append((q, e))
        adj[q].append((p, e))
    path = np.full(n, np.nan)
    nbif = np.full(n, -1, dtype=np.int64)
    tree_of = np.full(n, -1, dtype=np.int64)
    for k, t in enumerate(trees):
        r = t["root"]
        path[r], nbif[r], tree_of[r] = 0.0, 0, k
        stack = [r]
        while stack:
            u = stack.pop()
            for v, e in adj[u]:
                if tree_of[v] == -1:
                    tree_of[v] = k
                    path[v] = path[u] + elen[e]
                    nbif[v] = nbif[u] + (1 if (deg[u] >= 3) else 0)
                    stack.append(v)
        snodes = np.unique(E[t["stim"]].ravel())
        t["piece_end"] = int(snodes[np.argmax(path[snodes])])
        t["start"] = start_of[t["domain"]]
        t["nodes"] = np.flatnonzero(tree_of == k)
    if (tree_of < 0).any():
        stop(f"{folder}: {int((tree_of < 0).sum())} nodes belong to no tree")
    roots = {t["root"] for t in trees}
    tips = np.array([i for i in np.flatnonzero(deg == 1) if i not in roots], dtype=np.int64)
    ends_file = os.path.join(folder, "purkinje_endnodes.txt")
    if os.path.isfile(ends_file):
        ends = set((np.loadtxt(ends_file, dtype=np.int64).ravel() - 1).tolist())
        if ends != set(tips.tolist()) | roots:
            stop(f"{folder}: purkinje_endnodes.txt is not the network's tips and roots")
    return dict(X=X, E=E, dom=dom, elen=elen, deg=deg, trees=trees, path=path, nbif=nbif, tree_of=tree_of,
                tips=tips, info=info, start_of=start_of)


def longest_path_lengths(net):
    """Element lengths, in order from the root, of the longest root-to-tip path (the cable for check_path)."""
    tip = int(net["tips"][np.argmax(net["path"][net["tips"]])])
    E, path = net["E"], net["path"]
    adj = {}
    for e, (p, q) in enumerate(E):
        adj.setdefault(p, []).append((q, e))
        adj.setdefault(q, []).append((p, e))
    seq, u = [], tip
    while path[u] > 0:
        v, e = min(((v, e) for v, e in adj[u] if path[v] < path[u]), key=lambda z: path[z[0]])
        seq.append(e)
        u = v
    seq = seq[::-1]
    t = net["trees"][net["tree_of"][tip]]
    if set(seq[:len(t["stim"])]) != set(t["stim"].tolist()):
        stop("the longest path does not begin with its tree's stimulus elements")
    return net["elen"][seq], t["site"], len(t["stim"])


# ------------------------------------------------------------------------------------------------------- run folders
def write_run(folder, role, X, E, dom, D, dt, steps, save, stims, header, s, cell_src, extra, mesh_name="cable",
              copy_from=None):
    """A run folder: mesh and domain file (written, or copied byte for byte from copy_from), the TP06 file,
    solver.xml, run.json; everything read back."""
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    mesh, dat = ("purkinje.vtu", "purkinje_domain.dat") if mesh_name == "purkinje" else ("cable.vtu", "cable_domain.dat")
    if copy_from:
        shutil.copy(os.path.join(copy_from, mesh), os.path.join(folder, mesh))
        shutil.copy(os.path.join(copy_from, dat), os.path.join(folder, dat))
    else:
        write_line_vtu(os.path.join(folder, mesh), X, E)
        np.savetxt(os.path.join(folder, dat), dom.astype(np.int64), fmt="%d")
    cell = os.path.basename(cell_src)
    shutil.copy(cell_src, os.path.join(folder, cell))
    with open(os.path.join(folder, "solver.xml"), "w", encoding="utf-8") as fh:
        fh.write(run_xml(s, header, mesh, dat, cell, D, dt, steps, save, stims, mesh_name))
    rec = dict(role=role, D=D, dt=dt, steps=steps, save=save, mesh=mesh, domain_file=dat, cell=cell,
               elements=int(len(E)), nodes=int(len(X)), written=time.strftime("%Y-%m-%d %H:%M:%S"),
               script=f"calibrate_cable.py {VERSION}", **extra)
    with open(os.path.join(folder, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(jsonable(rec), fh, indent=1)
    # read back
    x = parse_run_xml(os.path.join(folder, "solver.xml"))
    g = read_vtu(os.path.join(folder, mesh))
    X2, E2 = lines_of(g, mesh)
    d2 = np.loadtxt(os.path.join(folder, dat), dtype=np.int64).ravel()
    if not (abs(x["D"] - D) < 5e-7 and abs(x["dt"] - dt) < 1e-12 and x["steps"] == steps and x["save"] == save and
            np.array_equal(E2, E) and np.abs(X2 - X).max() < 1e-12 and np.array_equal(d2, dom) and
            sorted(x["starts"]) == sorted(i for i, _, _ in stims)):
        stop(f"{folder}: did not read back as written")
    return rec


def run_script(path, names, solver, nproc, title):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by calibrate_cable.py: " + title + "\n")
        fh.write('cd "$(dirname "$0")" || exit 1\n')
        fh.write("for d in " + " ".join(names) + "; do\n  echo \"== $d\"\n")
        fh.write(f'  (cd "$d" && mpiexec -n {nproc} {solver} solver.xml > solver.log 2>&1) || '
                 '{ echo "   failed: see $d/solver.log"; exit 1; }\ndone\necho "all runs done"\n')
    os.chmod(path, 0o755)


def frames_of(run):
    """Result frames of the newest <n>-procs folder, by time step."""
    best = None
    for d in glob.glob(os.path.join(run, "*-procs")):
        fr = glob.glob(os.path.join(d, "result_*.vtu"))
        if fr:
            newest = max(os.path.getmtime(f) for f in fr)
            if best is None or newest > best[0]:
                best = (newest, d, fr)
    if best is None:
        return None, []
    fr = sorted(best[2], key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))
    return best[1], fr


def activation(frames, X, dt, thr):
    """First up-crossing of thr (mV) at every mesh node, linear between frames; frame times from TimeValue (else
    step x dt). Frame points are matched to the mesh nodes."""
    g = read_vtu(frames[0])
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(np.float64)
    if len(P) != len(X):
        stop(f"{frames[0]}: {len(P)} points, the mesh has {len(X)}")
    if np.abs(P - X).max() < COORD_TOL_MM:
        idx, dist = np.arange(len(X)), float(np.abs(P - X).max())
    else:
        d, idx = cKDTree(P).query(X)
        dist = float(d.max())
        if dist > COORD_TOL_MM or len(np.unique(idx)) != len(X):
            stop(f"{frames[0]}: its points are not the mesh nodes (largest distance {dist:.2g} mm)")
    t_act = np.full(len(X), np.nan)
    v_prev = t_prev = None
    times = []
    for f in frames:
        g = read_vtu(f)
        tv = g.GetFieldData().GetArray("TimeValue")
        t = float(vtk_to_numpy(tv).ravel()[0]) if tv is not None else \
            int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt
        arr = g.GetPointData().GetArray("Membrane_potential")
        if arr is None:
            stop(f"{f}: no Membrane_potential")
        v = vtk_to_numpy(arr).astype(np.float64)[idx]
        if v_prev is None:
            t_act[v >= thr] = t
        else:
            up = np.isnan(t_act) & (v_prev < thr) & (v >= thr)
            t_act[up] = t_prev + (thr - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
        v_prev, t_prev = v, t
        times.append(t)
    return t_act, np.array(times), dist


def frames_complete(times, x):
    """The frames cover the run at its frame interval with no gap."""
    if len(times) < 2:
        return False, "fewer than two frames"
    step = x["save"] * x["dt"]
    gaps = np.diff(times)
    if gaps.max() > 1.5 * step:
        return False, f"a gap of {gaps.max():g} ms between frames (interval {step:g} ms)"
    if times[-1] < x["steps"] * x["dt"] - 1.5 * step:
        return False, f"frames end at {times[-1]:g} ms of {x['steps'] * x['dt']:g} ms: the run stopped early"
    return True, ""


# ------------------------------------------------------------------------------------------------------ measurement
def fit_line(x, t):
    A = np.c_[np.ones(len(x)), x]
    c, *_ = np.linalg.lstsq(A, t, rcond=None)
    return c, t - A @ c


def measure_cable(run, a):
    rj = json.load(open(os.path.join(run, "run.json"), encoding="utf-8"))
    x = parse_run_xml(os.path.join(run, "solver.xml"))
    name = os.path.basename(os.path.normpath(run))
    r = dict(name=name, role=rj["role"], D=x["D"], dt=x["dt"], target=rj.get("target"), ok=False, v=np.nan, note="",
             status="pending")
    X, E = lines_of(read_vtu(os.path.join(run, x["mesh"])), x["mesh"])
    if not (np.array_equal(E[:, 0], np.arange(len(E))) and np.array_equal(E[:, 1], np.arange(1, len(E) + 1))):
        stop(f"{run}: the cable's elements are not in order")
    dom = np.loadtxt(os.path.join(run, x["dat"]), dtype=np.int64).ravel()
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    se = np.flatnonzero(dom != CABLE_DOMAIN)
    k_end = int(E[se].max())
    s_end = s[k_end]
    start = x["starts"][int(dom[se[0]])]
    r.update(length=float(s[-1]), elements=len(E), h_median=float(np.median(np.diff(s))),
             h_min=float(np.diff(s).min()), h_max=float(np.diff(s).max()), stim_start=start)
    pdir, fr = frames_of(run)
    if not fr:
        r["note"] = "not run yet (no result frames)"
        return r
    t, times, dist = activation(fr, X, x["dt"], a.threshold)
    okf, why = frames_complete(times, x)
    if not okf:
        r["note"] = why + ": run it again"
        return r
    r.update(frames=len(fr), procs=os.path.basename(pdir), t_end=float(times[-1]), status="problem")
    win = (s >= s_end + a.window[0]) & (s <= s[-1] - a.window[1])
    if win.sum() < 10:
        stop(f"{run}: fewer than 10 nodes in the speed window: make the cable longer")
    if np.isnan(t[k_end]):
        r["note"] = f"no activation at the end of the stimulus elements by {times[-1]:g} ms: the stimulus did not capture"
        return r
    if np.isnan(t[win]).any():
        r["note"] = (f"the front did not reach the end of the window by {times[-1]:g} ms "
                     f"({int(np.isnan(t[win]).sum())} nodes not activated): run longer (--t-end)")
        return r
    c, res = fit_line(s[win], t[win])
    sm = 0.5 * (s[win].min() + s[win].max())
    halves = []
    for q in (win & (s < sm), win & (s >= sm)):
        cq, _ = fit_line(s[q], t[q])
        halves.append(1.0 / cq[1])
    r.update(v=1.0 / c[1], halves=halves, sd=float(res.std()), n=int(win.sum()), window_mm=[float(s[win].min()),
             float(s[win].max())], launch=float(t[k_end] - start), all_activated=bool(np.isfinite(t).all()),
             ok=True, status="ok")
    notes = []
    if abs(halves[1] / halves[0] - 1) > 0.02:
        notes.append(f"halves differ by {100 * (halves[1] / halves[0] - 1):+.1f}%")
    if not r["all_activated"]:
        notes.append(f"{int(np.isnan(t).sum())} nodes outside the window not activated")
    r["note"] = "; ".join(notes)
    return r


def fit_speed(pts):
    """pts: (D, v). log v quadratic in log D with 4 or more points (else linear). Returns the fit."""
    lx = np.log([p[0] for p in pts])
    ly = np.log([p[1] for p in pts])
    deg = 2 if len(pts) >= 4 else 1
    c = np.polyfit(lx, ly, deg)
    worst = float(np.max(np.abs(np.exp(np.polyval(c, lx) - ly) - 1)))
    lo, hi = float(lx.min()), float(lx.max())

    def speed(D):
        return float(np.exp(np.polyval(c, np.log(D))))

    def solve(target):
        """D with fit speed = target inside the range of the runs, else None."""
        g = np.linspace(lo, hi, 2001)
        val = np.polyval(c, g) - np.log(target)
        k = np.flatnonzero(np.sign(val[:-1]) != np.sign(val[1:]))
        if len(k) == 0:
            return None
        g0, g1 = g[k[0]], g[k[0] + 1]
        f0 = np.polyval(c, g0) - np.log(target)
        for _ in range(80):
            gm = 0.5 * (g0 + g1)
            fm = np.polyval(c, gm) - np.log(target)
            if np.sign(fm) == np.sign(f0):
                g0, f0 = gm, fm
            else:
                g1 = gm
        return float(np.exp(0.5 * (g0 + g1)))

    def exponent(D):
        return float(np.polyval(np.polyder(c), np.log(D)))
    return dict(speed=speed, solve=solve, exponent=exponent, deg=deg, worst=worst, coef=c.tolist(),
                range=(float(np.exp(lo)), float(np.exp(hi))), n=len(pts))


def measure_network(run, a):
    """Activation of the network-alone run, against path length and branch points; eikonal-equivalent speed."""
    rj = json.load(open(os.path.join(run, "run.json"), encoding="utf-8"))
    x = parse_run_xml(os.path.join(run, "solver.xml"))
    name = os.path.basename(os.path.normpath(run))
    r = dict(name=name, role="network", D=x["D"], dt=x["dt"], target=rj.get("target"), ok=False, note="",
             source=rj.get("source"), status="pending")
    net = load_network(run)
    pdir, fr = frames_of(run)
    if not fr:
        r["note"] = "not run yet (no result frames)"
        return r, None
    t, times, dist = activation(fr, net["X"], x["dt"], a.threshold)
    okf, why = frames_complete(times, x)
    if not okf:
        r["note"] = why + ": run it again"
        return r, None
    r.update(frames=len(fr), procs=os.path.basename(pdir), t_end=float(times[-1]))
    nan = np.isnan(t)
    r["not_activated"] = int(nan.sum())
    path, nbif = net["path"], net["nbif"]
    target = rj.get("target")
    per, P_all, T_all, B_all, tree_ix = [], [], [], [], []
    eik = np.full(len(t), np.nan)
    for k, tr in enumerate(net["trees"]):
        pe = tr["piece_end"]
        nodes = tr["nodes"]
        tips = np.intersect1d(net["tips"], nodes)
        p = path - path[pe]
        b = nbif - nbif[pe]
        T = t - t[pe]
        if target:
            eik[nodes] = t[pe] + np.maximum(p[nodes], 0.0) / target
        q = {"site": tr["site"], "start_ms": tr["start"], "domain": tr["domain"], "nodes": int(len(nodes)),
             "tips": int(len(tips)), "not_activated": int(nan[nodes].sum()),
             "launch_ms": float(t[pe] - tr["start"]) if np.isfinite(t[pe]) else np.nan,
             "path_max_mm": float(path[nodes].max()), "branch_points_max": int(nbif[nodes].max())}
        jt = tips[(p[tips] >= MIN_JUNCTION_PATH_MM) & np.isfinite(t[tips])]
        if len(jt) and np.isfinite(t[pe]):
            q["v_eq"] = float(np.sum(p[jt] ** 2) / np.sum(p[jt] * T[jt]))
            ratio = p[jt] / T[jt]
            q["v_junction_median"] = float(np.median(ratio))
            q["v_junction_p5_p95"] = [float(np.percentile(ratio, 5)), float(np.percentile(ratio, 95))]
            last = jt[np.argmax(t[jt])]
            q["last_junction"] = dict(t_ms=float(t[last]), path_mm=float(path[last]), branch_points=int(nbif[last]))
            if target:
                dlt = T[jt] - p[jt] / target
                q["vs_eikonal_ms"] = dict(median=float(np.median(dlt)), p95=float(np.percentile(dlt, 95)),
                                          max=float(dlt.max()))
        fitn = nodes[(p[nodes] >= FIT_FROM_MM) & np.isfinite(t[nodes])]
        if len(fitn) > 10 and np.isfinite(t[pe]):
            A = np.c_[np.ones(len(fitn)), p[fitn], b[fitn]]
            cc, *_ = np.linalg.lstsq(A, T[fitn], rcond=None)
            res = T[fitn] - A @ cc
            q["fit"] = dict(c_ms=float(cc[0]), v_s=float(1.0 / cc[1]) if cc[1] > 0 else np.nan,
                            delta_ms=float(cc[2]), rms_ms=float(np.sqrt(np.mean(res ** 2))), n=int(len(fitn)))
            P_all.append(p[fitn])
            T_all.append(T[fitn])
            B_all.append(b[fitn])
            tree_ix.append(np.full(len(fitn), k))
        per.append(q)
    r["trees"] = per
    # pooled fit: one speed between branch points and one delay per branch point, an intercept per tree
    pooled = None
    if P_all:
        P_, T_, B_, K_ = map(np.concatenate, (P_all, T_all, B_all, tree_ix))
        ks = sorted(set(K_.tolist()))
        A = np.c_[np.stack([(K_ == k).astype(float) for k in ks], 1), P_, B_]
        cc, *_ = np.linalg.lstsq(A, T_, rcond=None)
        res = T_ - A @ cc
        pooled = dict(c_ms={net["trees"][k]["site"]: float(cc[i]) for i, k in enumerate(ks)},
                      v_s=float(1.0 / cc[-2]) if cc[-2] > 0 else np.nan, delta_ms=float(cc[-1]),
                      rms_ms=float(np.sqrt(np.mean(res ** 2))),
                      n=int(len(T_)))
    r["pooled_fit"] = pooled
    # eikonal-equivalent speed over all trees' junctions
    jall, pj, Tj = [], [], []
    for k, tr in enumerate(net["trees"]):
        pe = tr["piece_end"]
        tips = np.intersect1d(net["tips"], tr["nodes"])
        p = path[tips] - path[pe]
        ok = (p >= MIN_JUNCTION_PATH_MM) & np.isfinite(t[tips]) & np.isfinite(t[pe])
        jall.append(tips[ok])
        pj.append(p[ok])
        Tj.append(t[tips[ok]] - t[pe])
    pj, Tj = np.concatenate(pj), np.concatenate(Tj)
    if len(pj):
        r["v_eq"] = float(np.sum(pj ** 2) / np.sum(pj * Tj))
        r["junctions_used"] = int(len(pj))
    else:
        r["v_eq"] = np.nan
    r["ok"] = r["not_activated"] == 0 and np.isfinite(r["v_eq"])
    r["status"] = "ok" if r["ok"] else "problem"
    if r["not_activated"]:
        r["note"] = f"{r['not_activated']} network nodes never activated (conduction block)"
    data = dict(net=net, t=t, eik=eik, jall=np.concatenate(jall) if jall else np.array([], int))
    return r, data


def network_model(r, data, cable_fit):
    """v_eq the network would have at another conductivity: the pooled fit of this run with its speed between branch
    points scaled as the cable speed, its delay per branch point and intercepts kept, applied to the junctions used
    for v_eq; scaled so that it gives this run's measured v_eq at this run's conductivity."""
    pf = r["pooled_fit"]
    if pf is None or not np.isfinite(pf["v_s"]) or pf["v_s"] <= 0:
        return None
    net, t = data["net"], data["t"]
    P, B, C = [], [], []
    for tr in net["trees"]:
        pe = tr["piece_end"]
        tips = np.intersect1d(net["tips"], tr["nodes"])
        p = net["path"][tips] - net["path"][pe]
        ok = (p >= MIN_JUNCTION_PATH_MM) & np.isfinite(t[tips]) & np.isfinite(t[pe])
        P.append(p[ok])
        B.append((net["nbif"][tips] - net["nbif"][pe])[ok])
        C.append(np.full(ok.sum(), pf["c_ms"].get(tr["site"], 0.0)))
    P, B, C = map(np.concatenate, (P, B, C))
    v0 = cable_fit["speed"](r["D"])

    def raw(D_new):
        vs = pf["v_s"] * cable_fit["speed"](D_new) / v0
        T = C + P / vs + pf["delta_ms"] * B
        return float(np.sum(P ** 2) / np.sum(P * T))
    k = r["v_eq"] / raw(r["D"])
    return lambda D_new: k * raw(D_new)


def propose_network_D(nets, target, cable_fit):
    """Next network conductivity: interpolation (log-log) between the two network runs closest to the target, or with
    one run, the branch-point model of that run. None if outside the cable fit's range."""
    done = [r for r in nets if r["ok"]]
    if len(done) >= 2:
        d2 = sorted(done, key=lambda r: abs(np.log(r["v_eq"] / target)))[:2]
        (D1, v1), (D2, v2) = (d2[0]["D"], d2[0]["v_eq"]), (d2[1]["D"], d2[1]["v_eq"])
        if abs(np.log(v2 / v1)) < 1e-9 or D1 == D2:
            return None, "the two network runs give the same speed"
        lD = np.log(D1) + (np.log(target) - np.log(v1)) * (np.log(D2) - np.log(D1)) / (np.log(v2) - np.log(v1))
        D = float(np.exp(lD))
        how = f"log-log interpolation between {d2[0]['name']} and {d2[1]['name']}"
    else:
        r = done[0]
        model = r.get("_veq")
        if model is None:
            return None, "no branch-point fit"
        lo, hi = cable_fit["range"]
        g = np.exp(np.linspace(np.log(lo), np.log(hi), 801))
        val = np.array([model(D) for D in g]) - target
        k = np.flatnonzero(np.sign(val[:-1]) != np.sign(val[1:]))
        if len(k) == 0:
            return None, f"the branch-point model does not reach {target:g} m/s inside the cable runs ({lo:g}-{hi:g})"
        a_, b_ = g[k[0]], g[k[0] + 1]
        for _ in range(60):
            m = np.sqrt(a_ * b_)
            if np.sign(model(m) - target) == np.sign(model(a_) - target):
                a_ = m
            else:
                b_ = m
        D = float(np.sqrt(a_ * b_))
        how = (f"branch-point fit of {r['name']} (its speed between branch points scaled as the cable's, its "
               f"{r['pooled_fit']['delta_ms']:.3f} ms per branch point kept)")
    lo, hi = cable_fit["range"]
    if not (lo <= D <= hi):
        return None, f"{D:.4f} mm2/ms is outside the cable runs ({lo:g}-{hi:g}): add cable runs (make --grid)"
    return D, how


# ------------------------------------------------------------------------------------------------------------ make
def cmd_make(a):
    t0 = time.time()
    say(f"calibrate_cable.py {VERSION} make: cable runs for the Purkinje network's conductivity")
    for p in (a.template, a.cell):
        if not os.path.isfile(p):
            stop(f"{p} not found (run from SimVascular_project_files)")
    s = template_settings(a.template)
    grid = sorted(set(a.grid))
    if min(grid) <= 0:
        stop("--grid values must be positive")
    n_el = int(round(a.length / a.element))
    if abs(n_el * a.element - a.length) > 1e-9:
        stop("--length must be a whole number of --element")
    start = s["starts"][0]
    steps = int(round(a.t_end / s["dt"]))
    os.makedirs(a.out, exist_ok=True)
    say(f"  template {a.template} (md5 {md5(a.template)}): dt {s['dt']:g} ms, {s['model']} with {s['ode']}, "
        f"Coupled {s['coupled']}, iterations {s['min_it']}-{s['max_it']}, generalized-alpha rho {s['rho']}")
    say(f"  pulse {s['amp']} for {s['dur']} ms (cycle {s['cyc']} ms), from {start:g} ms (the template's earliest start)")
    say(f"  cell model {a.cell} (md5 {md5(a.cell)})")
    say(f"  cable {a.length:g} mm, {n_el} line elements of {a.element:g} mm, the first {a.stim_elements} stimulated "
        f"(domain {STIM_DOMAIN}); {steps} steps ({a.t_end:g} ms), a frame every step")
    X, E = chain_cable(np.full(n_el, a.element))
    dom = np.full(n_el, CABLE_DOMAIN, dtype=np.int64)
    dom[:a.stim_elements] = STIM_DOMAIN
    names, kept = [], []
    say(f"\nRuns ({len(grid)}):")
    for D in grid:
        name = f"cable_D{D:.3f}"
        d = os.path.join(a.out, name)
        if os.path.isdir(d) and frames_of(d)[1] and not a.force:
            kept.append(name)
            say(f"  {name:16s} kept (has results; --force rewrites it)")
            continue
        header = [f"calibrate_cable.py {VERSION}: cable run {name} (grid), Isotropic_conductivity {D:g} mm2/ms.",
                  f"Mesh cable.vtu: {a.length:g} mm straight cable along x, {n_el} 2-node line elements of "
                  f"{a.element:g} mm (the networks' median element).",
                  f"cable_domain.dat: domain {STIM_DOMAIN} = the first {a.stim_elements} elements (as each network "
                  f"root), stimulated from {start:g} ms; domain {CABLE_DOMAIN} = the rest.",
                  f"Cell model {os.path.basename(a.cell)} (TP06 endocardial; svMultiPhysics has no Purkinje model).",
                  f"Copied from {a.template}: time step, generalized-alpha, coupling, iterations, model, ODE solver,",
                  "linear solver, stimulus pulse. "
                  f"Time_step_size {s['dt']:g} ms x Number_of_time_steps {steps}, a frame every step."]
        write_run(d, "grid", X, E, dom, D, s["dt"], steps, 1, [(STIM_DOMAIN, start, "stimulus elements")], header, s,
                  a.cell, dict(length_mm=a.length, element_mm=a.element, stim_elements=a.stim_elements,
                               template=a.template, template_md5=md5(a.template)))
        names.append(name)
        say(f"  {name:16s} Isotropic_conductivity {D:g} mm2/ms")
    run_script(os.path.join(a.out, "run_all.sh"), names, a.solver, a.np, "the cable grid runs")
    rec = dict(script="calibrate_cable.py", version=VERSION, date=time.strftime("%Y-%m-%d %H:%M:%S"),
               software=software(), sources=SOURCES,
               make=dict(template=dict(path=a.template, md5=md5(a.template)), cell=dict(path=a.cell, md5=md5(a.cell)),
                         settings={k: v for k, v in s.items() if k != "ls"}, ls_block=s["ls"], grid=grid,
                         length_mm=a.length, element_mm=a.element, stim_elements=a.stim_elements, t_end_ms=a.t_end,
                         stim_start_ms=start, solver=a.solver, np=a.np, written=names, kept=kept))
    path = os.path.join(a.out, "calibration.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    old.update(rec)
    old.pop("measure", None)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(jsonable(old), fh, indent=1)
    nxt = "python3 Purkinje/scripts/calibrate_cable.py measure" + ("" if a.out == "Purkinje/cable_calibration"
                                                                   else f" --out {a.out}")
    if names:
        say(f"\nWrote {len(names)} run folders and {os.path.join(a.out, 'run_all.sh')} ({a.np} process(es) per run).")
        say(f"Next: bash {os.path.join(a.out, 'run_all.sh')}, then {nxt}")
    else:
        say(f"\nNothing new to run (run_all.sh is empty). Next: {nxt}")
    with open(os.path.join(a.out, "make_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.out, 'make_report.txt')} ({time.time() - t0:.1f} s)")


# --------------------------------------------------------------------------------------------------------- measure
def write_checks(a, mk, s, sol, net_D):
    """Cable checks at each solution (and at half the time step), the path cable and the network run."""
    cell = mk["cell"]["path"]
    dt = float(s["dt"])
    start = mk["stim_start_ms"]
    n_el = int(round(mk["length_mm"] / mk["element_mm"]))
    X, E = chain_cable(np.full(n_el, mk["element_mm"]))
    dom = np.full(n_el, CABLE_DOMAIN, dtype=np.int64)
    dom[:mk["stim_elements"]] = STIM_DOMAIN
    names = []
    for T, D in sol.items():
        if D is None:
            continue
        t_end = 10.0 * np.ceil((start + mk["length_mm"] / (0.6 * T) + 10.0) / 10.0)
        for fac, tag in ((1, ""), (2, "_halfdt")):
            name = f"check_v{T:g}{tag}"
            steps = int(round(t_end / (dt / fac)))
            header = [f"calibrate_cable.py {VERSION}: check run {name}: the cable at the conductivity fitted for "
                      f"{T:g} m/s, {D:.6f} mm2/ms" + (", half the time step" if fac == 2 else "") + ".",
                      f"Mesh and stimulus as the grid runs ({mk['length_mm']:g} mm, {mk['element_mm']:g} mm "
                      f"elements, first {mk['stim_elements']} stimulated from {start:g} ms).",
                      f"Time_step_size {dt / fac:g} ms x Number_of_time_steps {steps}, a frame every {fac} step(s) "
                      f"({dt:g} ms, the grid's frame times)."]
            write_run(os.path.join(a.out, name), "check_halfdt" if fac == 2 else "check", X, E, dom, D, dt / fac,
                      steps, fac, [(STIM_DOMAIN, start, "stimulus elements")], header, s, cell,
                      dict(target=T, length_mm=mk["length_mm"], element_mm=mk["element_mm"],
                           stim_elements=mk["stim_elements"]))
            names.append(name)
    if net_D is not None:
        T = a.network_target
        net = load_network(a.network)
        lengths, site, nst = longest_path_lengths(net)
        Xp, Ep = chain_cable(lengths)
        domp = np.full(len(lengths), CABLE_DOMAIN, dtype=np.int64)
        domp[:nst] = STIM_DOMAIN
        L = float(lengths.sum())
        t_end = 10.0 * np.ceil((start + L / (0.6 * T) + 10.0) / 10.0)
        steps = int(round(t_end / dt))
        name = f"check_path_v{T:g}"
        header = [f"calibrate_cable.py {VERSION}: {name}: a straight cable with the element lengths, in order, of the "
                  f"longest root-to-tip path of {a.network} ({site}, {L:.1f} mm, {len(lengths)} elements of "
                  f"{lengths.min():.3f}-{lengths.max():.3f} mm),",
                  f"at the conductivity fitted for {T:g} m/s, {net_D:.6f} mm2/ms; its first {nst} elements (the "
                  f"tree's stimulus elements) stimulated from {start:g} ms.",
                  f"Time_step_size {dt:g} ms x Number_of_time_steps {steps}, a frame every step."]
        write_run(os.path.join(a.out, name), "path", Xp, Ep, domp, net_D, dt, steps, 1,
                  [(STIM_DOMAIN, start, "stimulus elements")], header, s, cell,
                  dict(target=T, source_network=a.network, site=site, path_mm=L))
        names.append(name)
        names.append(write_network_run(a, mk, s, net_D, f"the conductivity fitted for {T:g} m/s on the cable"))
    run_script(os.path.join(a.out, "run_checks.sh"), names, a.solver, a.np, "the check runs")
    say(f"\nWrote the check runs ({', '.join(names)}) and {os.path.join(a.out, 'run_checks.sh')}.")
    say(f"Next: bash {os.path.join(a.out, 'run_checks.sh')}, then this script again (measure).")
    return names


def write_network_run(a, mk, s, D, why):
    T = a.network_target
    src = a.network
    for f in ("purkinje.vtu", "purkinje_domain.dat", "network.json"):
        if not os.path.isfile(os.path.join(src, f)):
            stop(f"{os.path.join(src, f)} not found")
    info = json.load(open(os.path.join(src, "network.json"), encoding="utf-8"))
    sums = info.get("files_md5", {})
    for f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt"):
        if f in sums and os.path.isfile(os.path.join(src, f)) and md5(os.path.join(src, f)) != sums[f]:
            stop(f"{os.path.join(src, f)}: md5 differs from network.json; re-stage or re-make the network")
    net = load_network(src)
    dt = float(s["dt"])
    t_end = 10.0 * np.ceil((max(tr["start"] + net["path"][tr["nodes"]].max() / (0.6 * T) for tr in net["trees"])
                            + 10.0) / 10.0)
    steps = int(round(t_end / dt))
    save = max(1, int(round(a.network_frame_ms / dt)))
    name = f"network_D{D:.4f}"
    d = os.path.join(a.out, name)
    stims = [(dd, st, ", ".join(tr["site"] for tr in net["trees"] if tr["domain"] == dd) + " stimulus elements")
             for dd, st in sorted(net["start_of"].items())]
    header = [f"calibrate_cable.py {VERSION}: {name}: the network of {src} on its own (no muscle) at "
              f"{D:.6f} mm2/ms, {why}.",
              f"Mesh purkinje.vtu and purkinje_domain.dat copied unchanged (md5 {md5(os.path.join(src, 'purkinje.vtu'))}"
              f", {md5(os.path.join(src, 'purkinje_domain.dat'))}): {len(net['X']):,} nodes, {len(net['E']):,} "
              f"elements, {len(net['trees'])} trees, {len(net['tips'])} tips.",
              "Domains: 1 = network; " + "; ".join(f"{dd} = {w}, from {st:g} ms" for dd, st, w in stims) + ".",
              f"Time_step_size {dt:g} ms x Number_of_time_steps {steps}, a frame every {save} steps."]
    write_run(d, "network", net["X"], net["E"], net["dom"], D, dt, steps, save, stims, header, s, mk["cell"]["path"],
              dict(target=T, source=src, why=why, source_md5={f: md5(os.path.join(src, f)) for f in
                                                              ("purkinje.vtu", "purkinje_domain.dat")}),
              mesh_name="purkinje", copy_from=src)
    for f in ("network.json", "purkinje_endnodes.txt"):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(d, f))
    say(f"  {name}: the network of {src} alone at {D:.6f} mm2/ms ({why}); {steps} steps, a frame every {save}")
    return name


def network_outputs(run, r, data):
    """network_activation.vtu and .png in the network run folder."""
    net, t, eik = data["net"], data["t"], data["eik"]
    tree_cell = net["tree_of"][net["E"][:, 0]].astype(np.int32)
    p_from = np.full(len(t), np.nan)
    for tr in net["trees"]:
        p_from[tr["nodes"]] = net["path"][tr["nodes"]] - net["path"][tr["piece_end"]]
    write_line_vtu(os.path.join(run, "network_activation.vtu"), net["X"], net["E"],
                   point_arrays=dict(activation_ms=np.nan_to_num(t, nan=-1.0), path_mm=net["path"],
                                     path_from_stimulus_mm=p_from, eikonal_ms=np.nan_to_num(eik, nan=-1.0),
                                     difference_ms=np.nan_to_num(t - eik, nan=0.0),
                                     branch_points=net["nbif"].astype(np.int32)),
                   cell_arrays=dict(tree=tree_cell, domain=net["dom"].astype(np.int32)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(net["trees"])
    fig, axs = plt.subplots(1, k, figsize=(3.2 * k, 3.6), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, tr, q in zip(axs, net["trees"], r["trees"]):
        nd = tr["nodes"]
        ax.plot(net["path"][nd], t[nd], ".", ms=1.5, color="#888888", label="nodes")
        tp = np.intersect1d(net["tips"], nd)
        ax.plot(net["path"][tp], t[tp], ".", ms=4, color="#1f6fb4", label="junctions")
        if r.get("target"):
            pe = tr["piece_end"]
            xx = np.array([net["path"][pe], net["path"][nd].max()])
            ax.plot(xx, t[pe] + (xx - net["path"][pe]) / r["target"], "-", color="#c0392b", lw=1,
                    label=f"{r['target']:g} m/s from the stimulus elements")
        ax.set_title(f"{tr['site']}  v_eq {q.get('v_eq', np.nan):.2f} m/s", fontsize=9)
        ax.set_xlabel("path length from the root (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("activation (ms)", fontsize=8)
    axs[0].legend(fontsize=6, loc="upper left")
    fig.suptitle(f"{r['name']}: network alone at {r['D']:.4f} mm2/ms", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(run, "network_activation.png"), dpi=130)
    plt.close(fig)


def figure(a, st, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fit = st["fit"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    lo, hi = fit["range"]
    xx = np.exp(np.linspace(np.log(lo), np.log(hi), 200))
    ax.plot(xx, [fit["speed"](v) for v in xx], "-", color="#1f6fb4", lw=1, label="fit (cable)")
    g = [r for r in st["cables"] if r["role"] == "grid" and r["ok"]]
    ax.plot([r["D"] for r in g], [r["v"] for r in g], "o", color="#1f6fb4", label="cable runs")
    for role, mk_, col, lab in (("check", "s", "#2e7d32", "checks"), ("check_halfdt", "^", "#8e44ad", "checks, half dt"),
                                ("path", "D", "#e67e22", "path cable")):
        rr = [r for r in st["cables"] if r["role"] == role and r["ok"]]
        if rr:
            ax.plot([r["D"] for r in rr], [r["v"] for r in rr], mk_, ms=7, mfc="none", mew=1.5, color=col, label=lab)
    nets = [r for r in st.get("networks", []) if r["ok"]]
    if nets:
        ax.plot([r["D"] for r in nets], [r["v_eq"] for r in nets], "*", ms=11, color="#c0392b",
                label="network alone, v_eq")
    for T in a.targets:
        ax.axhline(T, color="#999999", ls="--", lw=0.8)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ticks = sorted({r["D"] for r in g})
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Isotropic_conductivity (mm2/ms)")
    ax.set_ylabel("speed (m/s)")
    ax.set_title("Purkinje cable: speed against conductivity (svMultiPhysics; the network's elements and time step)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_measure(a, st):
    path = os.path.join(a.out, "calibration.json")
    if not os.path.isfile(path):
        stop(f"{path} not found: run 'calibrate_cable.py make' first")
    rec = json.load(open(path, encoding="utf-8"))
    st["rec"] = rec
    mk = rec["make"]
    s = dict(mk["settings"])
    s["ls"] = mk["ls_block"]
    if os.path.isfile(mk["template"]["path"]) and md5(mk["template"]["path"]) != mk["template"]["md5"]:
        say(f"NOTE: {mk['template']['path']} changed since make (md5); new runs copy the settings recorded at make")
    say(f"calibrate_cable.py {VERSION} measure: {a.out}; targets {', '.join(f'{T:g}' for T in a.targets)} m/s, "
        f"network target {a.network_target:g} m/s")
    say(f"Each cable: speed = 1 / slope of activation time (first up-crossing of {a.threshold:g} mV) against distance, "
        f"from {a.window[0]:g} mm after the stimulus elements to {a.window[1]:g} mm before the far end")
    runs = sorted(d for d in glob.glob(os.path.join(a.out, "*")) if os.path.isfile(os.path.join(d, "run.json")))
    roles = {d: json.load(open(os.path.join(d, "run.json"), encoding="utf-8"))["role"] for d in runs}
    cables = [measure_cable(d, a) for d in runs if roles[d] in ("grid", "check", "check_halfdt", "path")]
    st["cables"] = cables
    say(f"\n  {'run':22s} {'D':>9s} {'dt':>5s} {'speed':>7s} {'halves':>15s} {'scatter':>8s} {'launch':>7s}")
    for r in cables:
        if r["ok"]:
            say(f"  {r['name']:22s} {r['D']:9.4f} {r['dt']:5.3f} {r['v']:7.3f} {r['halves'][0]:7.3f} "
                f"{r['halves'][1]:7.3f} {r['sd']:6.3f}ms {r['launch']:5.2f}ms" + (f"  NOTE: {r['note']}" if r["note"]
                                                                                    else ""))
        else:
            say(f"  {r['name']:22s} {r['D']:9.4f} {r['dt']:5.3f}  -- {r['note']}")
    say("  (launch: stimulus start to activation at the end of the stimulus elements)")
    grid = [r for r in cables if r["role"] == "grid" and r["ok"]]
    if len(grid) < 3:
        stop("fewer than three cable_D* runs with results: run run_all.sh first")
    if len({r["dt"] for r in grid}) != 1:
        stop("the cable_D* runs differ in time step")
    dt0 = grid[0]["dt"]
    checks = [r for r in cables if r["role"] == "check" and r["ok"] and abs(r["dt"] - dt0) < 1e-12]
    fit = fit_speed([(r["D"], r["v"]) for r in grid + checks])
    st["fit"] = fit
    say(f"\nFit: log speed {'quadratic' if fit['deg'] == 2 else 'linear'} in log conductivity over {fit['n']} runs "
        f"({len(grid)} grid" + (f" + {len(checks)} checks" if checks else "") + f"); largest misfit "
        f"{100 * fit['worst']:.2f}%; runs span {fit['range'][0]:g}-{fit['range'][1]:g} mm2/ms")
    sol = {}
    for T in a.targets:
        D = fit["solve"](T)
        sol[T] = D
        if D is None:
            say(f"  {T:g} m/s: outside the runs ({fit['speed'](fit['range'][0]):.2f}-"
                f"{fit['speed'](fit['range'][1]):.2f} m/s); add cable runs (make --grid ...): not extrapolated")
        else:
            say(f"  {T:g} m/s: Isotropic_conductivity {D:.4f} mm2/ms (local exponent {fit['exponent'](D):.3f})")
    st["solutions"] = sol
    sol_n = sol.get(a.network_target)
    have = [d for d in runs if roles[d] in ("check", "check_halfdt", "path", "network")]
    if not have or a.rewrite_checks:
        for d in have:
            shutil.rmtree(d)
        for f in ("run_checks.sh", "run_network.sh"):
            if os.path.isfile(os.path.join(a.out, f)):
                os.remove(os.path.join(a.out, f))
        if all(v is None for v in sol.values()):
            stop("no target inside the runs: nothing to check")
        if sol_n is None:
            say(f"  network target {a.network_target:g} m/s outside the runs: no path cable and no network run")
        st["state"] = "checks written"
        st["check_names"] = write_checks(a, mk, s, sol, sol_n)
        return

    # ---- results of the check runs
    nets, ndata = [], {}
    for d in runs:
        if roles[d] == "network":
            r, data = measure_network(d, a)
            nets.append(r)
            ndata[r["name"]] = (d, data)
    nets_t = [r for r in nets if r.get("target") is not None and abs(r["target"] - a.network_target) < 1e-9]
    other = [r["name"] for r in nets if r not in nets_t]
    st["networks"] = nets_t
    pending = [r["name"] for r in cables if r["role"] != "grid" and r["status"] == "pending"]
    pending += [r["name"] for r in nets_t if r["status"] == "pending"]
    if pending:
        st["state"] = "waiting for runs"
        stop(f"runs without complete results: {', '.join(pending)}. Run run_checks.sh (or run_network.sh) first.")
    say("\nChecks")
    verdict = {}
    for T in a.targets:
        c = [r for r in cables if r["role"] == "check" and r.get("target") == T]
        h = [r for r in cables if r["role"] == "check_halfdt" and r.get("target") == T]
        if not c:
            if sol.get(T) is not None:
                say(f"  {T:g} m/s: no check run (written before this target was asked for): measure --rewrite-checks")
            continue
        c, h = c[0], (h[0] if h else None)
        if not c["ok"]:
            check(f"cable {T:g} m/s", False, f"{c['name']}: {c['note']}")
            continue
        e_t = c["v"] / T - 1
        D_ref = sol[T]
        move = (D_ref / c["D"] - 1) if D_ref else np.nan
        ok_t = check(f"cable {T:g} m/s", abs(e_t) <= a.tolerance and abs(move) <= a.tolerance,
                     f"{c['name']} at {c['D']:.4f} mm2/ms: {c['v']:.3f} m/s ({100 * e_t:+.1f}%, tolerance "
                     f"{100 * a.tolerance:g}%); refined value {D_ref:.4f} ({100 * move:+.1f}%)")
        v = dict(D=D_ref if ok_t else c["D"], D_checked=c["D"], v_check=c["v"], error=e_t, verified=ok_t)
        if h is not None and h["ok"]:
            e_dt = h["v"] / c["v"] - 1
            conv = abs(e_dt) <= a.dt_tolerance
            v.update(v_halfdt=h["v"], dt_change=e_dt, dt_converged=conv)
            say(f"         half the time step ({h['dt']:g} ms): {h['v']:.3f} m/s ({100 * e_dt:+.1f}%; tolerance "
                f"{100 * a.dt_tolerance:g}%): " + ("converged in the time step" if conv else
                                                    f"holds at {c['dt']:g} ms only, the time step of the heart runs"))
        elif h is not None:
            check(f"cable {T:g} m/s, half step", False, f"{h['name']}: {h['note']}")
        verdict[T] = v
    st["verdict"] = verdict
    pc = [r for r in cables if r["role"] == "path" and r.get("target") == a.network_target]
    if pc and pc[0]["ok"]:
        p = pc[0]
        same = [r for r in checks if abs(r["D"] - p["D"]) < 1e-9]
        ref = same[0]["v"] if same else fit["speed"](p["D"])
        st["path"] = dict(v=p["v"], v_uniform=ref, change=p["v"] / ref - 1, h=[p["h_min"], p["h_median"], p["h_max"]])
        say(f"  path cable ({p['name']}: elements {p['h_min']:.3f}-{p['h_max']:.3f} mm, median {p['h_median']:.3f}): "
            f"{p['v']:.3f} m/s, against {ref:.3f} m/s on the uniform cable ({100 * (p['v'] / ref - 1):+.1f}%)")
    elif pc:
        check("path cable", False, f"{pc[0]['name']}: {pc[0]['note']}")

    # ---- the network
    st["state"] = "final"
    if other:
        say(f"\n  (network runs for another target, not used now: {', '.join(other)})")
    if not nets_t:
        if sol_n is None:
            say(f"\nNo network run: {a.network_target:g} m/s is outside the cable runs")
        else:
            say(f"\nNo network run for {a.network_target:g} m/s yet:")
            name = write_network_run(a, mk, s, sol_n, f"the conductivity fitted for {a.network_target:g} m/s on the "
                                                      f"cable")
            run_script(os.path.join(a.out, "run_network.sh"), [name], a.solver, a.np, "the network run")
            say(f"Next: bash {os.path.join(a.out, 'run_network.sh')}, then this script again (measure).")
            st["state"] = "network run written"
            return
    vt = None
    if a.virtual_test and os.path.isfile(a.virtual_test):
        vt = json.load(open(a.virtual_test, encoding="utf-8")).get("fit", {}).get("delays_ms")
    T = a.network_target
    if nets_t:
        say(f"\nNetwork alone, target {T:g} m/s (times from the end of each root's stimulus elements; junctions at "
            f"least {MIN_JUNCTION_PATH_MM:g} mm beyond them)")
    for r in nets_t:
        d, data = ndata[r["name"]]
        if not r["ok"]:
            check(f"network {r['name']}", False, r["note"] or "no result")
            continue
        r["_veq"] = network_model(r, data, fit)
        network_outputs(d, r, data)
        say(f"  {r['name']} ({r['frames']} frames to {r['t_end']:g} ms): every node activated; v_eq {r['v_eq']:.3f} m/s "
            f"over {r['junctions_used']} junctions; an unbranched cable at this value: {fit['speed'](r['D']):.3f} m/s")
        pf = r["pooled_fit"]
        if pf:
            say(f"     all trees, T = c + p / v_s + delta b: v_s {pf['v_s']:.3f} m/s between branch points, delta "
                f"{pf['delta_ms']:.3f} ms per branch point (rms {pf['rms_ms']:.2f} ms over {pf['n']:,} nodes)")
        say(f"     {'tree':8s} {'start':>5s} {'launch':>7s} {'v_eq':>6s} {'v_s':>6s} {'delta':>6s} {'b max':>5s} "
            f"{'path max':>9s} {'last junction':>13s}   {'vs ' + format(T, 'g') + ' m/s: median   p95    max':>30s}"
            + ("   vs virtual test" if vt else ""))
        for q in r["trees"]:
            f_ = q.get("fit", {})
            ve = q.get("vs_eikonal_ms", {})
            lj = q.get("last_junction", {})
            vtx = ""
            if vt and q["site"] in vt and ve:
                q["vs_virtual_test_ms"] = q["launch_ms"] - vt[q["site"]] + ve["median"]
                vtx = f"   {q['vs_virtual_test_ms']:+6.2f} ms"
            say(f"     {q['site']:8s} {q['start_ms']:5.1f} {q['launch_ms']:5.2f}ms {q.get('v_eq', np.nan):6.3f} "
                f"{f_.get('v_s', np.nan):6.3f} {f_.get('delta_ms', np.nan):6.3f} {q['branch_points_max']:5d} "
                f"{q['path_max_mm']:6.1f} mm {lj.get('t_ms', np.nan):8.1f} ms   {'':9s}{ve.get('median', np.nan):+6.2f} "
                f"{ve.get('p95', np.nan):+6.2f} {ve.get('max', np.nan):+6.2f} ms" + vtx)
        say(f"     wrote {os.path.join(d, 'network_activation.vtu')} and network_activation.png")
    if nets_t:
        say(f"     launch: stimulus start to activation at the end of the root's stimulus elements; v_eq, v_s, delta: "
            f"as above, per tree;\n     b max: most branch points on one root-to-tip path; vs {T:g} m/s: junction "
            f"activation minus (end of the stimulus elements + path / {T:g} m/s)"
            + (f";\n     vs virtual test: median over the tree's junctions of activation minus the virtual test's "
               f"(start + its launch delay fitted to R28's blocks,\n     {', '.join(f'{k} {v:.2f}' for k, v in vt.items())}"
               f" ms, + path / {T:g} m/s); the launch will change when the root is coupled to the muscle" if vt else ""))
    ok_nets = [r for r in nets_t if r["ok"]]
    best = min(ok_nets, key=lambda r: abs(r["v_eq"] / T - 1)) if ok_nets else None
    st["network_best"] = best
    if best is not None:
        e_n = best["v_eq"] / T - 1
        if abs(e_n) <= a.tolerance:
            check(f"network {T:g} m/s", True, f"{best['name']}: v_eq {best['v_eq']:.3f} m/s ({100 * e_n:+.1f}%, "
                                              f"tolerance {100 * a.tolerance:g}%)")
        else:
            say(f"  [next] network {T:g} m/s: closest run {best['name']}, v_eq {best['v_eq']:.3f} m/s ({100 * e_n:+.1f}%, "
                f"tolerance {100 * a.tolerance:g}%)")
            D_new, how = propose_network_D(ok_nets, T, fit)
            if D_new is None:
                check(f"network {T:g} m/s", False, f"no proposal: {how}")
                st["state"] = "network not calibrated"
            elif any(abs(r["D"] - D_new) / D_new < 1e-4 for r in nets_t):
                check(f"network {T:g} m/s", False, f"the proposed value {D_new:.4f} has been run already; the "
                                                   f"network does not reach {T:g} m/s within tolerance this way")
                st["state"] = "network not calibrated"
            else:
                say(f"  proposal for v_eq = {T:g} m/s: {D_new:.4f} mm2/ms, from the {how}; an unbranched cable at "
                    f"this value: {fit['speed'](D_new):.3f} m/s")
                name = write_network_run(a, mk, s, D_new, f"proposed for v_eq {T:g} m/s from the {how}")
                run_script(os.path.join(a.out, "run_network.sh"), [name], a.solver, a.np, "the network run")
                say(f"Next: bash {os.path.join(a.out, 'run_network.sh')}, then this script again (measure).")
                st["state"] = "network run written"
                return
    elif nets_t:
        st["state"] = "network problem"

    # ---- result
    say("\nResult")
    for T_, v in verdict.items():
        dtx = "" if "dt_converged" not in v else ("; converged in the time step" if v["dt_converged"] else
                                                   f"; holds at {dt0:g} ms only (half the step: "
                                                   f"{100 * v['dt_change']:+.1f}%)")
        say(f"  cable {T_:g} m/s: Isotropic_conductivity {v['D']:.4f} mm2/ms "
            + ("VERIFIED" if v["verified"] else "NOT verified (measure --rewrite-checks: new checks at the refined "
                                                "value)") + dtx)
    if best is not None and abs(best["v_eq"] / T - 1) <= a.tolerance:
        pf = best["pooled_fit"] or {}
        say(f"  network {T:g} m/s: Isotropic_conductivity {best['D']:.4f} mm2/ms VERIFIED (v_eq {best['v_eq']:.3f} m/s, "
            f"{best['name']}); an unbranched cable at this value: {fit['speed'](best['D']):.3f} m/s")
        if T in verdict:
            dd = best["D"] / verdict[T]["D"] - 1
            say(f"  The network value is {100 * dd:+.1f}% from the cable value"
                + (f": each branch point delays the front by about {pf.get('delta_ms', np.nan):.2f} ms, up to "
                   f"{max(q['branch_points_max'] for q in best['trees'])} on one path." if abs(dd) > a.tolerance
                   else "."))
        say("  For the first coupled run, which tests the virtual test's prediction: the network value, because it "
            "gives the junction\n  times that prediction assumed (path / " + f"{T:g}" + " m/s). The cable value is "
            "the speed of an unbranched fibre.")
    elif best is not None or nets_t:
        say(f"  network {T:g} m/s: not calibrated (see above)")
    say("\nSources")
    for k, v in SOURCES.items():
        say(f"  {k}: {v}")


# ----------------------------------------------------------------------------------------------------------- check
def fit_from_record(f):
    """The cable fit as measure recorded it (log speed, a polynomial in log conductivity, coefficients and range),
    with fit_speed's functions; its solve is fit_speed's."""
    c = np.asarray(f["coef"], dtype=np.float64)
    lo, hi = np.log(float(f["range"][0])), np.log(float(f["range"][1]))

    def speed(D):
        return float(np.exp(np.polyval(c, np.log(D))))

    def solve(target):
        g = np.linspace(lo, hi, 2001)
        val = np.polyval(c, g) - np.log(target)
        k = np.flatnonzero(np.sign(val[:-1]) != np.sign(val[1:]))
        if len(k) == 0:
            return None
        g0, g1 = g[k[0]], g[k[0] + 1]
        f0 = np.polyval(c, g0) - np.log(target)
        for _ in range(80):
            gm = 0.5 * (g0 + g1)
            fm = np.polyval(c, gm) - np.log(target)
            if np.sign(fm) == np.sign(f0):
                g0, f0 = gm, fm
            else:
                g1 = gm
        return float(np.exp(0.5 * (g0 + g1)))

    def exponent(D):
        return float(np.polyval(np.polyder(c), np.log(D)))
    return dict(speed=speed, solve=solve, exponent=exponent, deg=int(f["deg"]), worst=f.get("worst"),
                coef=c.tolist(), range=(float(f["range"][0]), float(f["range"][1])), n=f.get("n"))


def check_network(a, src, out, label, D0, why0, T, tol, fit, src_rec):
    """Step 4 for one network: its runs in out (written, waited for, or measured), the verdict, and out's
    calibration.json in measure's form. Returns a summary row and the runs still to run."""
    m = src_rec["measure"]
    mk = src_rec["make"]
    s = dict(mk["settings"])
    s["ls"] = mk["ls_block"]
    ns = argparse.Namespace(network=src, network_target=T, out=out, network_frame_ms=a.network_frame_ms)
    for f in ("purkinje.vtu", "purkinje_domain.dat", "network.json"):
        if not os.path.isfile(os.path.join(src, f)):
            stop(f"{os.path.join(src, f)} not found")
    net_md5 = {f: md5(os.path.join(src, f)) for f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")
               if os.path.isfile(os.path.join(src, f))}
    row = dict(label=label, network=src, md5=net_md5["purkinje.vtu"], D=None, v_eq=None, error=None, state="",
               runs=[], to_run=[])
    say(f"\n{label}: {src} (purkinje.vtu md5 {net_md5['purkinje.vtu']})")
    runs = sorted(d for d in glob.glob(os.path.join(out, "network_D*")) if os.path.isfile(os.path.join(d, "run.json")))
    for d in runs:                                   # every run in out must be of this network
        sm = json.load(open(os.path.join(d, "run.json"), encoding="utf-8")).get("source_md5", {})
        if sm.get("purkinje.vtu") != net_md5["purkinje.vtu"]:
            stop(f"{d} was made from another network (purkinje.vtu md5 {sm.get('purkinje.vtu')}): use another --out")
    nets, ndata = [], {}
    for d in runs:
        r, data = measure_network(d, a)
        if r.get("target") is None or abs(r["target"] - T) > 1e-9:
            say(f"  {r['name']}: made for {r.get('target')} m/s, not {T:g}: not used")
            continue
        nets.append(r)
        ndata[r["name"]] = (d, data)
    state, best, to_run = "", None, []
    if not nets:
        name = write_network_run(ns, mk, s, D0, why0)
        to_run, state = [name], "network run written"
    elif any(r["status"] == "pending" for r in nets):
        to_run = [r["name"] for r in nets if r["status"] == "pending"]
        state = "waiting for runs"
        say(f"  waiting for: {', '.join(to_run)} (no complete results yet; run_network.sh)")
    else:
        for r in nets:
            d, data = ndata[r["name"]]
            if not r["ok"]:
                say(f"  {r['name']}: {r['note'] or 'no result'}")
                continue
            r["_veq"] = network_model(r, data, fit)
            network_outputs(d, r, data)
            pf = r["pooled_fit"] or {}
            say(f"  {r['name']} ({r['frames']} frames to {r['t_end']:g} ms): every node activated; v_eq {r['v_eq']:.3f} m/s "
                f"over {r['junctions_used']} junctions ({100 * (r['v_eq'] / T - 1):+.1f}% of {T:g}); v_s "
                f"{pf.get('v_s', np.nan):.3f} m/s between branch points, {pf.get('delta_ms', np.nan):.3f} ms per branch "
                f"point; an unbranched cable at this value: {fit['speed'](r['D']):.3f} m/s")
            say("     per tree (launch, v_eq): " + "; ".join(
                f"{q['site']} {q['launch_ms']:.2f} ms, {q.get('v_eq', np.nan):.3f} m/s" for q in r["trees"]))
        ok_nets = [r for r in nets if r["ok"]]
        if not ok_nets:
            check(f"{label}: network", False, "no run with every node activated (see above)")
            state = "network problem"
        else:
            best = min(ok_nets, key=lambda r: abs(r["v_eq"] / T - 1))
            e = best["v_eq"] / T - 1
            if abs(e) <= tol:
                check(f"{label}: network {T:g} m/s", True,
                      f"{best['name']}: v_eq {best['v_eq']:.3f} m/s ({100 * e:+.1f}%, tolerance {100 * tol:g}%): "
                      + ("the member runs at the starting value" if abs(best["D"] - D0) < 5e-7 else
                         f"the member runs at its own value, {best['D']:.6f} mm2/ms"))
                state = "final"
            else:
                D_new, how = propose_network_D(ok_nets, T, fit)
                if D_new is None:
                    check(f"{label}: network {T:g} m/s", False, f"closest {best['name']}, v_eq {best['v_eq']:.3f} m/s "
                                                              f"({100 * e:+.1f}%); no proposal: {how}")
                    state = "network not calibrated"
                elif any(abs(r["D"] - D_new) / D_new < 1e-4 for r in nets):
                    check(f"{label}: network {T:g} m/s", False, f"the proposed value {D_new:.4f} has been run already; "
                                                              f"the network does not reach {T:g} m/s within tolerance "
                                                              "this way")
                    state = "network not calibrated"
                else:
                    say(f"  [next] closest {best['name']}: v_eq {best['v_eq']:.3f} m/s ({100 * e:+.1f}%, tolerance "
                        f"{100 * tol:g}%); proposal {D_new:.4f} mm2/ms from the {how} (section 13's rule)")
                    to_run = [write_network_run(ns, mk, s, D_new, f"proposed for v_eq {T:g} m/s from the {how}")]
                    state = "network run written"
    rec = dict(script="calibrate_cable.py", version=VERSION, date=time.strftime("%Y-%m-%d %H:%M:%S"),
               software=software(), sources=SOURCES, make=mk,
               check=dict(calibration=dict(path=a.calibration, md5=md5(a.calibration)), network=src,
                          network_md5=net_md5, start_D=D0, start_why=why0, target=T, tolerance=tol),
               measure=dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), version=VERSION, software=software(),
                            state=state, settings=dict(targets=[T], network=src, network_target=T,
                                                       network_frame_ms=a.network_frame_ms, tolerance=tol,
                                                       dt_tolerance=m["settings"].get("dt_tolerance"),
                                                       threshold_mV=a.threshold,
                                                       window_mm=m["settings"].get("window_mm"),
                                                       min_junction_path_mm=MIN_JUNCTION_PATH_MM,
                                                       fit_from_mm=FIT_FROM_MM),
                            cables=None, cable_runs=f"not measured here: {a.calibration}",
                            fit={k: m["fit"][k] for k in ("deg", "worst", "coef", "range", "n")},
                            solutions=m.get("solutions"), checks=m.get("checks"), path_cable=m.get("path_cable"),
                            networks=[{k: v for k, v in r.items() if not k.startswith("_")} for r in nets],
                            failed=[f for f in FAILED if f.startswith(label + ":")]))
    if state == "final":
        rec["measure"]["result"] = dict(cable=(m.get("result") or {}).get("cable"),
                                        network=dict(target=T, D=best["D"], v_eq=best["v_eq"], run=best["name"],
                                                     verified=True))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(jsonable(rec), fh, indent=1)
    row.update(state=state, to_run=to_run, runs=[r["name"] for r in nets],
               D=None if best is None else best["D"], v_eq=None if best is None else best["v_eq"],
               error=None if best is None else best["v_eq"] / T - 1)
    return row


def cmd_check(a):
    """Step 4: each network alone at a given conductivity (log.md section 23, A3)."""
    t0 = time.time()
    say(f"calibrate_cable.py {VERSION} check: each network alone at a given conductivity, its eikonal-equivalent "
        "speed and the verdict")
    if not os.path.isfile(a.calibration):
        stop(f"{a.calibration} not found (run from SimVascular_project_files)")
    src_rec = json.load(open(a.calibration, encoding="utf-8"))
    m = src_rec.get("measure") or {}
    n0 = (m.get("result") or {}).get("network") or {}
    if m.get("state") != "final" or not n0.get("verified"):
        stop(f"{a.calibration}: no final calibration with a verified network value")
    ms = m["settings"]
    T = float(n0["target"]) if a.target is None else a.target
    tol = float(ms["tolerance"]) if a.tolerance is None else a.tolerance
    a.threshold = float(ms["threshold_mV"])
    a.network_frame_ms = float(ms["network_frame_ms"])
    fit = fit_from_record(m["fit"])
    if a.D is not None:
        D0, why0 = a.D, "the value given (--D)"
    elif abs(T - float(n0["target"])) < 1e-9:
        D0 = float(n0["D"])
        why0 = (f"the network value of {a.calibration}, v_eq {float(n0['v_eq']):.3f} m/s for {float(n0['target']):g} m/s "
                f"on {ms['network']}")
    else:                                            # another speed: that value scaled as the cable value
        c1, c0 = fit["solve"](T), fit["solve"](float(n0["target"]))
        if c1 is None:
            stop(f"{T:g} m/s is outside the cable runs of {a.calibration}")
        D0 = round(float(n0["D"]) * c1 / c0, 6)
        why0 = (f"the network value of {a.calibration} ({float(n0['D']):.6f} mm2/ms for {float(n0['target']):g} m/s) "
                f"times the cable values' ratio for {T:g} and {float(n0['target']):g} m/s ({c1:.4f} / {c0:.4f})")
    sol = {float(k): v for k, v in (m.get("solutions") or {}).items() if v is not None}
    worst = max((abs(fit["solve"](k) / v - 1) for k, v in sol.items()), default=0.0)
    check("cable fit", bool(sol) and worst < 1e-9,
          f"rebuilt from {a.calibration} ({'quadratic' if fit['deg'] == 2 else 'linear'}, {fit['range'][0]:g}-"
          f"{fit['range'][1]:g} mm2/ms): its solutions " + ", ".join(f"{k:g} m/s {v:.6f}" for k, v in sol.items())
          + f" reproduced to {worst:.1e}")
    mk = src_rec["make"]
    cell = mk["cell"]["path"]
    if not os.path.isfile(cell) or md5(cell) != mk["cell"]["md5"]:
        stop(f"{cell}: not found or changed since the calibration (md5 {mk['cell']['md5']})")
    say(f"  calibration {a.calibration} (md5 {md5(a.calibration)}): settings recorded at make (time step "
        f"{float(mk['settings']['dt']):g} ms, {mk['settings']['model']}, the cell file {cell})")
    say(f"  starting value {D0:.6f} mm2/ms: {why0}\n  target {T:g} m/s within {100 * tol:g}%; v_eq over the junctions "
        f"at least {MIN_JUNCTION_PATH_MM:g} mm beyond each root's stimulus elements; activation at {a.threshold:g} mV; "
        f"a frame every {a.network_frame_ms:g} ms")
    labels = [os.path.basename(os.path.normpath(n)) for n in a.networks]
    if len(set(labels)) != len(labels):
        stop("--networks: two folders with the same name (the name labels each network's folder in --out)")
    rows = [check_network(a, src, os.path.join(a.out, lb), lb, D0, why0, T, tol, fit, src_rec)
            for src, lb in zip(a.networks, labels)]
    pending = [os.path.join(r["label"], n) for r in rows for n in r["to_run"]]
    sh = os.path.join(a.out, "run_network.sh")
    if pending:
        run_script(sh, pending, a.solver, a.np, "the network-alone runs of calibrate_cable.py check")
    elif os.path.isfile(sh):
        os.remove(sh)
    say(f"\nSummary (target {T:g} m/s, tolerance {100 * tol:g}%)")
    say(f"  {'network':10s} {'D (mm2/ms)':>11s} {'v_eq':>7s} {'error':>7s}  state")
    for r in rows:
        say(f"  {r['label']:10s} " + ("           -       -       -" if r["D"] is None else
                                      f"{r['D']:11.6f} {r['v_eq']:7.3f} {100 * r['error']:+6.1f}%")
            + f"  {r['state']}" + (f" ({', '.join(r['to_run'])})" if r["to_run"] else ""))
    done = [r for r in rows if r["state"] == "final"]
    say(f"\n  {len(done)} of {len(rows)} verified; each {os.path.join(a.out, '<network>', 'calibration.json')} is read "
        "by make_purkinje_run.py make --calibration (--value network)")
    if pending:
        cmd = " ".join(["python3 Purkinje/scripts/calibrate_cable.py check", "--networks"] + list(a.networks)
                       + ([] if a.out == CHECK_OUT else ["--out", a.out])
                       + ([] if a.D is None else ["--D", f"{a.D:g}"]) + ([] if a.target is None else
                                                                          ["--target", f"{a.target:g}"]))
        say(f"Next: bash {sh} ({len(pending)} run(s), {a.np} process(es) each), then the same command again:\n  {cmd}")
    if FAILED:
        say(f"\nFAILED: {', '.join(FAILED)}")
    say("\nSources")
    for k, v in SOURCES.items():
        say(f"  {k}: {v}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "check_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.out, 'check_report.txt')} ({time.time() - t0:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write the cable grid runs and run_all.sh")
    m.add_argument("--out", default="Purkinje/cable_calibration")
    m.add_argument("--template", default="healthy_01_5pt/run_sept2/solver_healthy01_5pt_sept.xml",
                   help="the heart XML whose settings the runs copy (default R28's)")
    m.add_argument("--cell", default="healthy_01_5pt/run_full1/ttp_endocardium_parameters.xml",
                   help="TP06 file for the network (default the endocardial one)")
    m.add_argument("--grid", type=lambda s: [float(v) for v in s.replace(",", " ").split()],
                   default=[0.5, 1.0, 2.0, 4.0, 8.0], help="conductivities, mm2/ms (default '0.5,1,2,4,8')")
    m.add_argument("--length", type=float, default=80.0, help="cable length, mm (default 80)")
    m.add_argument("--element", type=float, default=0.5, help="element length, mm (default 0.5)")
    m.add_argument("--stim-elements", type=int, default=2, help="stimulated elements at x = 0 (default 2)")
    m.add_argument("--t-end", type=float, default=120.0, help="simulated time, ms (default 120)")
    m.add_argument("--solver", default=SOLVER)
    m.add_argument("--np", type=int, default=1, help="MPI processes per run (default 1)")
    m.add_argument("--force", action="store_true", help="rewrite run folders that have results")
    q = sub.add_parser("measure", help="speeds, fit, check runs, verdicts")
    q.add_argument("--out", default="Purkinje/cable_calibration")
    q.add_argument("--targets", type=lambda s: [float(v) for v in s.replace(",", " ").split()],
                   default=[2.0, 3.0, 4.0], help="target speeds, m/s (default '2,3,4')")
    q.add_argument("--network", default="Purkinje/case01/seed01", help="the network for check_path and the network "
                                                                      "run (default seed 1)")
    q.add_argument("--network-target", type=float, default=2.0, help="speed for the network checks (default 2.0)")
    q.add_argument("--network-frame-ms", type=float, default=0.5, help="frame interval of network runs (default 0.5)")
    q.add_argument("--virtual-test", default="Purkinje/virtual_test/virtual_test.json",
                   help="for its launch delays (optional)")
    q.add_argument("--tolerance", type=float, default=0.02)
    q.add_argument("--dt-tolerance", type=float, default=0.03)
    q.add_argument("--threshold", type=float, default=-20.0, help="activation threshold, mV (default -20)")
    q.add_argument("--window", type=float, nargs=2, default=(10.0, 10.0), metavar=("START", "END_MARGIN"))
    q.add_argument("--rewrite-checks", action="store_true", help="delete the check and network runs and write new ones")
    q.add_argument("--solver", default=SOLVER)
    q.add_argument("--np", type=int, default=1)
    c = sub.add_parser("check", help="each network alone at a given conductivity (log.md section 23, A3)")
    c.add_argument("--networks", nargs="+", required=True, help="network folders (make_purkinje.py's files)")
    c.add_argument("--calibration", default="Purkinje/cable_calibration_b/calibration.json",
                   help="the calibration whose network value is the starting value and whose settings and cable fit "
                        "the runs use (default run_b's)")
    c.add_argument("--out", default=CHECK_OUT, help=f"one folder per network in it (default {CHECK_OUT})")
    c.add_argument("--D", type=float, default=None, help="starting value, mm2/ms (default: --calibration's network "
                                                         "value)")
    c.add_argument("--target", type=float, default=None, help="m/s (default: --calibration's network target)")
    c.add_argument("--tolerance", type=float, default=None, help="default: --calibration's (0.02)")
    c.add_argument("--solver", default=SOLVER)
    c.add_argument("--np", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "check":
        cmd_check(a)
        return
    if a.cmd == "make":
        cmd_make(a)
        return
    if a.network_target not in a.targets:
        a.targets = sorted(set(a.targets) | {a.network_target})
    st = {"state": "stopped"}
    t0 = time.time()
    try:
        cmd_measure(a, st)
    finally:
        if "fit" in st:
            try:
                figure(a, st, os.path.join(a.out, "calibration_fit.png"))
                say(f"\nwrote {os.path.join(a.out, 'calibration_fit.png')}")
            except Exception as exc:                                  # the figure must not hide the result
                say(f"\nfigure not drawn: {exc}")
        if os.path.isdir(a.out) and "rec" in st:
            rec = st["rec"]
            fit = st.get("fit")
            rec["measure"] = dict(
                date=time.strftime("%Y-%m-%d %H:%M:%S"), version=VERSION, software=software(), state=st["state"],
                settings=dict(targets=a.targets, network=a.network, network_target=a.network_target,
                              network_frame_ms=a.network_frame_ms, tolerance=a.tolerance, dt_tolerance=a.dt_tolerance,
                              threshold_mV=a.threshold, window_mm=list(a.window),
                              min_junction_path_mm=MIN_JUNCTION_PATH_MM, fit_from_mm=FIT_FROM_MM),
                cables=st.get("cables"),
                fit=None if fit is None else {k: fit[k] for k in ("deg", "worst", "coef", "range", "n")},
                solutions=st.get("solutions"), checks=st.get("verdict"), path_cable=st.get("path"),
                networks=[{k: v for k, v in r.items() if not k.startswith("_")} for r in st.get("networks", [])],
                failed=FAILED, seconds=time.time() - t0)
            best = st.get("network_best")
            if st["state"] == "final":
                rec["measure"]["result"] = dict(
                    cable={str(T): v for T, v in (st.get("verdict") or {}).items()},
                    network=None if best is None else dict(target=a.network_target, D=best["D"], v_eq=best["v_eq"],
                                                           run=best["name"],
                                                           verified=bool(abs(best["v_eq"] / a.network_target - 1)
                                                                         <= a.tolerance)))
            with open(os.path.join(a.out, "calibration.json"), "w", encoding="utf-8") as fh:
                json.dump(jsonable(rec), fh, indent=1)
            say(f"wrote {os.path.join(a.out, 'calibration.json')}")
            if FAILED:
                say(f"\nFAILED: {', '.join(FAILED)}")
            with open(os.path.join(a.out, "calibration_report.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(LINES) + "\n")
            print(f"wrote {os.path.join(a.out, 'calibration_report.txt')}")


if __name__ == "__main__":
    main()
