#!/usr/bin/env python3
"""
make_purkinje_run.py -- the run folders of a Purkinje simulation: R28 (healthy case 01, healthy_01_5pt/run_sept2)
                        with its stand-in for the conduction system removed and a network coupled to the endocardium
                        at its calibrated conductivity; then the checks of the coupling test and of the full beat.
                        By default seed 1's network at R28's start times (the first simulation); with --search, the
                        best case of a network search: its network, speed and start times.

What changes from R28 (everything else is R28's: mesh, fibres, the 12 APD-band TP06 files, time step, solver settings,
electrodes and pseudo-ECG)
  Heart: the five stimulus blocks (domains 7-11), the fast endocardial layer (1-6, 24, 25) and its LV-septal part
  (26-29) become ordinary myocardium: each of their tetrahedra joins the myocardium domain of its own APD band, the
  domain with the same TP06 file (R28's domains 12-23), so it keeps its TP06 file and takes the myocardial
  conductivity along its fibres (every tetrahedron of R28's mesh has a unit fibre). The mesh file is R28's, unchanged;
  the new domains are in heart_domain.dat (one ID per tetrahedron, svMultiPhysics' Domain_file_path). No stimulus in
  the heart. This frees domain IDs 1-11 and 24-29.
  Network: purkinje.vtu, purkinje_domain.dat and purkinje_endnodes.txt of --network (seed 1) unchanged, its domains
  1 (network), 2 and 3 (each root's two stimulus elements, from the start times of network.json: LV_post 1 ms, the
  others 6 ms, R28's) at Isotropic_conductivity from --calibration (calibrate_cable.py's result; --value network, the
  default: v_eq 2 m/s, the junction times the virtual test assumed; or cable: 2 m/s along an unbranched fibre),
  the endocardial TP06 file (--cell; svMultiPhysics has no Purkinje cell model), R28's ODE solver and stimulus pulse.
  --search (make; search_network.py's JSON, e.g. Purkinje/search_b/search_b.json): the search's best case. Start
  times: the best case's, one per tree, so each root's two stimulus elements get a domain of their own (2-6, in the
  order of network.json: LV_sept, LV_ant, LV_post, RV_sept, RV_mod) in the run's purkinje_domain.dat; the network
  folder's file (grouped by R28's two start times, as make_purkinje.py writes it) is not changed. Checks: the network
  is the best case's (md5 of purkinje.vtu; part (b): network.json's first branches as the best case's); the
  calibration is final, verified, for the best case's speed, and made on this network (md5 of its network run's
  purkinje.vtu). run.json records the search; measure and beat then compare with the search's prediction (the best
  case's activation and 12 leads, search_*_activation.vtu and search_*_best_ecg.npz) and with R28.
  --member (make, measure, beat; log.md section 23, A3): a member of an ensemble, E1:N (run_b's set-up, seed N's
  network: Purkinje/order_test/networks/fixed/seedNN) or E2:N (the seed-robust best case: Purkinje/robust/networks/
  seedNN), with search_network.py's part robust (--robust, Purkinje/robust/robust.json) as --search: its start times
  and speed, the network checked by md5 as the robust search grew it, network.json's seed and first branches; the
  calibration calibrate_cable.py check wrote for this network (Purkinje/ensemble_E1/calibration/seedNN); the
  prediction the robust search wrote for it (robust_ecg.npz, key reference_seedNN or best_seedNN; robust_activation.vtu,
  array <key>_ms). Folders Purkinje/ensemble_E1/seedNN_test and seedNN; the face Purkinje/case01_b/endo_face.vtp.
  Several seeds (E1:3-10): one make per member, and run_members.sh in the ensemble's folder, which runs each member's
  coupling test, measure, and only on PROCEED its full beat and beat, --parallel members at a time (default 4).
  --initial-states (make; log.md section 23): the 12 APD-band TP06 files written with the Initial_states and
  Initial_gating_variables of their cells paced to a stable rhythm (limit_cycle.py's JSON, checked by each file's
  md5); every other line unchanged, the network's TP06 file unchanged.
  Coupling (log.md section 5; the solver's test cases/cep/cylinder_purkinje_1d3d): the network is declared first with
  its end-node face, then the heart with its endocardial face endo_face.vtp (Purkinje/case01, R28's mesh coordinates);
  Add_projection pairs each end node with the nearest face node (Projection_tolerance -1) and the solver merges each
  pair into one node. The end nodes sit exactly on face nodes (make_purkinje.py step 6); checked again here. The
  pseudo-ECG file holds the last mesh assembled, the heart.

make: two run folders, each complete
  --out-test (default Purkinje/run_seed01_test)  the coupling test: --t-end-test ms (default 40), a frame every
                                                 --frame-test ms (default 1)
  --out (default Purkinje/run_seed01)            the full beat: R28's 500 ms, a frame every 2 ms (R28's)
  Each: solver.xml, R28's mesh, heart_domain.dat, the network files, endo_face.vtp, the 13 TP06 files, x/y/z_coords.dat,
  run.json (settings and md5 of every input), run.sh (mpiexec -n --np, default 8 as R28, --solver).
  Checks (any failure stops the script): inputs' md5 against network.json and parameters.json; calibration final and
  verified; every face point on a mesh node; every end node on a face node, no face node taken twice; each domain of
  R28 mapped to the myocardium domain with its TP06 file; network domains not used by the heart; solver.xml read back.

measure: the coupling test (after run_seed01_test/run.sh), compared with the network alone (calibrate_cable.py's
  network run at the same conductivity, in the calibration's folder; its trees shifted to the run's start times) and
  with the prediction: the virtual test's for seed 1 at 2 m/s (Purkinje/virtual_test/activation.vtu, seed01_cv2), or
  the search's best case for a run made with --search
  Activation: first up-crossing of -20 mV, linear between frames (the run log's rule); the frames hold the network's
  nodes, then the heart's (svMultiPhysics writes all meshes into one file).
  1. Network: launch of each tree (stimulus start to activation at the end of its stimulus elements); junction times
     against the network alone (the load of the muscle on the network).
  2. Junctions: each junction node is the merged network and heart node; the muscle around it must follow. Delay of a
     junction = median activation of its heart neighbours (the nodes sharing a tetrahedron with it) minus its own: the
     junction delay, which here emerges from the source-sink balance at one node (no delay is prescribed), as in the
     monodomain coupling of Vergara et al. 2016. Captured: delay within --capture-ms (default 15 ms, the upper end of
     the physiological orthodromic delay of 5-15 ms that Vergara et al. take from Berenfeld & Jalife 1998 and Huelsing
     et al. 1998); judged over the junctions captured or reached at least that long before the end of the test.
  3. Heart: activation against the prediction over the nodes both activate before the end of the test.
  4. ECG: the 12 leads of the test (the solver's ecglead files, Wilson terminal) against the prediction's and R28's
     (Purkinje/virtual_test/virtual_ecg.npz): correlation per lead over the test window; coupling_ecg.png. For
     information: the test covers the first part of the QRS only.
  Verdict: PROCEED to the full beat when every network node due in the test window is activated and at least 95% of
  the counted junctions capture; otherwise FLAG with the numbers.
  Writes, in the test folder: coupling_report.txt, coupling.json, coupling_activation.vtu (heart and network
  activation, delay at each junction; open in ParaView), coupling_ecg.png.

beat: the full beat (after run_seed01/run.sh)
  ECG: the 12 leads scored by the run log's rules and seven criteria, with virtual_test.py's code (analyse_new.py
  ecg_metrics, qrs_start_scan.py; t0 = the first stimulus), next to the prediction for the same set-up (the virtual
  test's, or the search's best case) and to R28 (Purkinje/virtual_test/virtual_ecg.npz); beat_ecg.png (the leads laid
  out as plot_12lead_2.py).
  Activation: every node of the network and the heart from the frames; first, half, 99% and last heart activation;
  against the virtual prediction. Writes beat_report.txt, beat.json, beat_ecg.png, beat_activation.vtu (ParaView:
  colour by activation_ms; also the prediction and the difference). --no-activation: ECG only.

Usage (from SimVascular_project_files; needs numpy, scipy, vtk >= 9, matplotlib; beat also virtual_test.py)
  python3 Purkinje/scripts/make_purkinje_run.py make
  bash Purkinje/run_seed01_test/run.sh
  python3 Purkinje/scripts/make_purkinje_run.py measure
  bash Purkinje/run_seed01/run.sh                      (once measure says PROCEED)
  python3 Purkinje/scripts/make_purkinje_run.py beat
  A search's best case (log.md section 17, item 8), e.g. part (b)'s: the same with
  make --search Purkinje/search_b/search_b.json --network Purkinje/case01_b/seed01 --face Purkinje/case01_b/endo_face.vtp
       --calibration Purkinje/cable_calibration_b/calibration.json --out-test Purkinje/run_b_test --out Purkinje/run_b
  measure --out-test Purkinje/run_b_test --out Purkinje/run_b
  beat --out Purkinje/run_b
  A member of an ensemble (log.md section 23), e.g. E1's seed 2, after calibrate_cable.py check:
  make --member E1:2;  bash Purkinje/ensemble_E1/seed02_test/run.sh;  measure --member E1:2
  bash Purkinje/ensemble_E1/seed02/run.sh;  beat --member E1:2
  Several: make --member E1:3-10, then bash Purkinje/ensemble_E1/run_members.sh

Sources: log.md sections 5 (coupling, svMultiPhysics source commit fba504e), 12 (virtual test), 13 (calibration) and
15-16 (the network search);
the solver's test cases/cep/cylinder_purkinje_1d3d (coupling syntax).
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import scipy
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk

VERSION = "2026-12-06"
SOLVER = "/opt/svmultiphysics/2026-10-20/bin/svmultiphysics"
R28_XML_MD5 = "d283d620c18e17c0ba956b4325654c00"
NET_DOMAINS = (1, 2, 3)                 # make_purkinje.py: network 1; stimulus 2 (start 1 ms), 3 (start 6 ms)
R28_ECG = "Purkinje/virtual_test/virtual_ecg.npz"   # R28's 12 leads (R28_measured), with the virtual test's cases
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


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def read_ug(path):
    if not os.path.isfile(path):
        stop(f"{path} not found")
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        stop(f"could not read {path}")
    return g


def read_pd(path):
    if not os.path.isfile(path):
        stop(f"{path} not found")
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def points(g):
    return vtk_to_numpy(g.GetPoints().GetData()).astype(np.float64)


def cells(g, k):
    c = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64)
    if len(c) != k * g.GetNumberOfCells():
        stop(f"cells are not all {k}-node cells")
    return c.reshape(-1, k)


# ------------------------------------------------------------------------------------------------------------ make
def r28_domains(xml_path):
    """R28's domains: id -> dict(file, iso, aniso, stim, block text)."""
    raw = open(xml_path, encoding="utf-8").read()
    root = ET.fromstring(strip_comments(raw).encode("utf-8"))
    eq = root.find("Add_equation")
    out = {}
    for d in eq.findall("Domain"):
        i = int(d.get("id"))
        out[i] = dict(file=d.findtext("Include_xml").strip(), iso=float(d.findtext("Isotropic_conductivity")),
                      aniso=float(d.findtext("Anisotropic_conductivity") or 0.0), stim=d.find("Stimulus") is not None,
                      model=d.findtext("Electrophysiology_model").strip(), ode=d.findtext("ODE_solver").strip())
    # the text of each domain block, comments included, to copy the kept ones verbatim
    for m in re.finditer(r'(  <Domain id="(\d+)">.*?</Domain>\n)', raw, re.S):
        out[int(m.group(2))]["text"] = m.group(1)
    return raw, root, out


def domain_map(doms, counts):
    """Each R28 domain with tetrahedra -> the myocardium domain with its TP06 file (myocardium: anisotropic > 0, no
    stimulus); the myocardium domains map to themselves."""
    myo = {i: d for i, d in doms.items() if d["aniso"] > 0 and not d["stim"]}
    by_file = {}
    for i, d in myo.items():
        if d["file"] in by_file:
            stop(f"two myocardium domains use {d['file']}: {by_file[d['file']]} and {i}")
        by_file[d["file"]] = i
    mp = {}
    for i in counts:
        if i not in doms:
            stop(f"domain {i} of the mesh is not in R28's XML")
        f = doms[i]["file"]
        if f not in by_file:
            stop(f"domain {i} ({f}) has no myocardium domain with the same TP06 file")
        mp[i] = by_file[f]
    return mp, myo


def run_header(lines):
    return "<!-- =====================================================================\n" + "\n".join(
        "     " + s for s in lines) + "\n     ===================================================================== -->\n"


def build_xml(raw28, doms, kept, D, cell, starts, steps, save, header):
    """R28's XML with: the network mesh first, the heart's domain file and endocardial face, the projection, the
    network domains, the kept heart domains verbatim, the run length and frame interval."""
    gsp = re.search(r"<GeneralSimulationParameters>.*?</GeneralSimulationParameters>", raw28, re.S).group(0)
    for tag, val in (("Number_of_time_steps", steps), ("Increment_in_saving_VTK_files", save),
                     ("Increment_in_saving_restart_files", max(10 * steps, 10000))):
        gsp, n = re.subn(rf"(<{tag}>)\s*[^<]*?\s*(</{tag}>)", rf"\g<1> {val} \g<2>", gsp, count=1)
        if n != 1:
            stop(f"R28's XML: no {tag}")
    eq = re.search(r"(<Add_equation type=\"CEP\">)(.*?)(</Add_equation>)", raw28, re.S)
    head = re.search(r"<Add_equation type=\"CEP\">(.*?)  <Domain id=", raw28, re.S).group(1)
    tail = raw28[raw28.rindex("</Domain>", eq.start(), eq.end()) + len("</Domain>\n"):eq.end(3) - len("</Add_equation>")]
    d1 = doms[min(kept)]
    pulse = re.search(r"<Stimulus type=\"Istim\">.*?</Stimulus>",
                      next(d["text"] for d in doms.values() if d["stim"]), re.S).group(0)
    amp = re.search(r"<Amplitude>\s*([^<\s]+)", pulse).group(1)
    dur = re.search(r"<Duration>\s*([^<\s]+)", pulse).group(1)
    cyc = re.search(r"<Cycle_length>\s*([^<\s]+)", pulse).group(1)

    def net_dom(i, what, start=None):
        st = ("" if start is None else f"""
    <Stimulus type="Istim">
      <Amplitude> {amp} </Amplitude> <Start_time> {float(start)!r} </Start_time>
      <Duration> {dur} </Duration> <Cycle_length> {cyc} </Cycle_length>
    </Stimulus>""")
        return f"""  <Domain id="{i}">   <!-- {what} -->
    <Electrophysiology_model> {d1['model']} </Electrophysiology_model>
    <Isotropic_conductivity> {D:.6f} </Isotropic_conductivity>
    <Include_xml> {cell} </Include_xml>{st}
    <ODE_solver> {d1['ode']} </ODE_solver>
  </Domain>
"""
    blocks = net_dom(1, "Purkinje network (fibre mesh), calibrated conductivity, no anisotropic part (1D)")
    for i, (st, sites) in sorted(starts.items()):
        blocks += net_dom(i, f"network stimulus elements, {sites}", st)
    for i in sorted(kept):
        blocks += doms[i]["text"]
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
{run_header(header)}<svMultiPhysicsFile version="0.1">

{gsp}

<Add_mesh name="purkinje">
  <Set_mesh_as_fibers> true </Set_mesh_as_fibers>
  <Mesh_file_path> purkinje.vtu </Mesh_file_path>
  <Add_face name="purkinje_ends">
    <End_nodes_face_file_path> purkinje_endnodes.txt </End_nodes_face_file_path>
  </Add_face>
  <Domain_file_path> purkinje_domain.dat </Domain_file_path>
</Add_mesh>

<Add_mesh name="msh">
  <Mesh_file_path> {MESH} </Mesh_file_path>
  <Add_face name="endo">
    <Face_file_path> endo_face.vtp </Face_file_path>
  </Add_face>
  <Fiber_direction_file_path> {MESH} </Fiber_direction_file_path>
  <Domain_file_path> heart_domain.dat </Domain_file_path>
</Add_mesh>

<Add_projection name="purkinje_ends">
  <Project_from_face> endo </Project_from_face>
  <Projection_tolerance> -1.0 </Projection_tolerance>
</Add_projection>

<Add_equation type="CEP">{head}{blocks}{tail}</Add_equation>

</svMultiPhysicsFile>
"""
    return xml


MESH = "healthy01_5pt_sept.vtu"


def set_initial_states(path, cell, src):
    """--initial-states: the values of a TP06 file's Initial_states and Initial_gating_variables replaced by a cell's
    paced, stable states (limit_cycle.py), every other line unchanged; read back."""
    txt = open(path, encoding="utf-8").read()
    for block, vals in (("Initial_states", cell["states"]), ("Initial_gating_variables", cell["gates"])):
        i, j = txt.find(f"<{block}>"), txt.find(f"</{block}>")
        if i < 0 or j < 0:
            stop(f"{path}: no {block} block")
        body = txt[i:j]
        for tag, v in vals.items():
            new, n = re.subn(rf"<{tag}>\s*[^<\s]+\s*</{tag}>", f"<{tag}> {float(v):.12g} </{tag}>", body)
            if n != 1:
                stop(f"{path}: {block}/{tag} found {n} times")
            body = new
        txt = txt[:i] + body + txt[j:]
    k = txt.index("?>") + 2
    txt = (txt[:k] + f"\n<!-- make_purkinje_run.py: Initial_states and Initial_gating_variables from {src} (this file's "
           f"cell paced {cell['beats']} beats at {cell['bcl_ms']:g} ms by limit_cycle.py); every other line unchanged -->"
           + txt[k:])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)
    t = ET.parse(path).getroot().find("TTP")
    for block, vals in (("Initial_states", cell["states"]), ("Initial_gating_variables", cell["gates"])):
        back = {c.tag: float(c.text) for c in t.find(block)}
        if set(back) != set(vals) or any(abs(back[k] - float(vals[k])) > 1e-11 * max(1.0, abs(float(vals[k])))
                                         for k in vals):
            stop(f"{path}: {block} did not read back")


def write_folder(a, out, label, steps, save, ctx):
    if os.path.isdir(out):
        if glob.glob(os.path.join(out, "*-procs")) and not a.force:
            stop(f"{out} has results (a *-procs folder); --force rewrites the folder")
        shutil.rmtree(out)
    os.makedirs(out)
    run = a.run
    for f in [MESH, "x_coords.dat", "y_coords.dat", "z_coords.dat"] + sorted({ctx["doms"][i]["file"] for i in ctx["kept"]}):
        shutil.copy(os.path.join(run, f), os.path.join(out, f))
    for f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt", "network.json"):
        shutil.copy(os.path.join(a.network, f), os.path.join(out, f))
    if ctx["run_ndom"] is not None:                  # --search: one stimulus domain per root
        np.savetxt(os.path.join(out, "purkinje_domain.dat"), ctx["run_ndom"], fmt="%d")
    shutil.copy(a.face, os.path.join(out, "endo_face.vtp"))
    shutil.copy(a.cell, os.path.join(out, os.path.basename(a.cell)))
    for f, cell in (ctx.get("initial_states") or {}).items():          # --initial-states: the bands' files only
        set_initial_states(os.path.join(out, f), cell, a.initial_states)
    np.savetxt(os.path.join(out, "heart_domain.dat"), ctx["new_dom"], fmt="%d")
    dt = ctx["dt"]
    if ctx["search"] is None:
        net_txt = [f"R28 (healthy_01_5pt/run_sept2, XML md5 {ctx['xml_md5']}) with its stand-in removed and seed 1's "
                   "Purkinje",
                   "network coupled to the endocardium. Heart: R28's mesh and fibres unchanged; heart_domain.dat puts the",
                   "stimulus blocks (7-11), the fast layer (1-6, 24, 25) and its LV-septal part (26-29) into the myocardium",
                   "domain of their own APD band (same TP06 file, myocardial conductivity); no stimulus in the heart.",
                   f"Network: {a.network} (purkinje.vtu md5 {ctx['net_md5']}), domains 1 (network), 2 and 3 (stimulus",
                   f"elements from {', '.join(f'{v[0]:g} ms ({v[1]})' for v in ctx['starts'].values())}),"]
    else:
        mb = ctx["search"].get("member")
        net_txt = [f"R28 (healthy_01_5pt/run_sept2, XML md5 {ctx['xml_md5']}) with its stand-in removed and "
                   + (f"member {mb['ensemble']} seed {mb['seed']} ({mb['set']} set-up) of" if mb else "the best case of"),
                   f"{ctx['search']['json']} (md5 {ctx['search']['md5']}) coupled to the endocardium. Heart: R28's mesh",
                   "and fibres unchanged; heart_domain.dat puts the stimulus blocks (7-11), the fast layer (1-6, 24, 25)",
                   "and its LV-septal part (26-29) into the myocardium domain of their own APD band (same TP06 file,",
                   "myocardial conductivity); no stimulus in the heart.",
                   f"Network: {a.network} (purkinje.vtu md5 {ctx['net_md5']}); purkinje_domain.dat rewritten: domain 1",
                   "(network), one domain per root's two stimulus elements, from the search's start times: "
                   + ", ".join(f"{i}: {v[0]:g} ms ({v[1]})" for i, v in ctx["starts"].items()) + ";"]
    header = [f"make_purkinje_run.py {VERSION}: {label}."] + net_txt + [
              f"Isotropic_conductivity {ctx['D']:.6f} mm2/ms ({ctx['D_note']}), {os.path.basename(a.cell)}.",
              "Coupling: network first with its end-node face; heart with endo_face.vtp; Add_projection, tolerance -1",
              "(log.md section 5). The pseudo-ECG file holds the heart (the last mesh).",
              "The comments of domains 12-23 below are R28's; tetrahedra per domain now: " +
              ", ".join(f"{i}: {c:,}" for i, c in ctx["new_counts"].items()) + ".",
              f"Time_step_size {dt:g} ms x Number_of_time_steps {steps} ({steps * dt:g} ms), a frame every {save} steps."]
    if ctx.get("initial_states"):
        header.append(f"Initial states: the {len(ctx['initial_states'])} APD-band TP06 files start from their cells' "
                      f"paced, stable states ({a.initial_states}); the network's file keeps its own.")
    xml = build_xml(ctx["raw"], ctx["doms"], ctx["kept"], ctx["D"], os.path.basename(a.cell),
                    {i: (st, sites) for i, (st, sites) in ctx["starts"].items()}, steps, save, header)
    xml = xml.replace("{MESH}", MESH)
    with open(os.path.join(out, "solver.xml"), "w", encoding="utf-8") as fh:
        fh.write(xml)
    with open(os.path.join(out, "run.sh"), "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_purkinje_run.py: " + label + "\n")
        fh.write('cd "$(dirname "$0")" || exit 1\n')
        fh.write(f"mpiexec -n {a.np} {a.solver} solver.xml > solver.log 2>&1 && echo \"run finished\" || "
                 "{ echo \"failed: see solver.log\"; exit 1; }\n")
    os.chmod(os.path.join(out, "run.sh"), 0o755)
    # read back
    root = ET.fromstring(strip_comments(open(os.path.join(out, "solver.xml"), encoding="utf-8").read()).encode("utf-8"))
    meshes = root.findall("Add_mesh")
    eqd = {int(d.get("id")): d for d in root.find("Add_equation").findall("Domain")}
    g = root.find("GeneralSimulationParameters")
    ok = (len(meshes) == 2 and meshes[0].get("name") == "purkinje" and
          meshes[0].findtext("Set_mesh_as_fibers").strip() == "true" and
          meshes[1].findtext("Domain_file_path").strip() == "heart_domain.dat" and
          root.find("Add_projection").get("name") == meshes[0].find("Add_face").get("name") and
          root.find("Add_projection").findtext("Project_from_face").strip() == meshes[1].find("Add_face").get("name") and
          sorted(eqd) == sorted(list(ctx["net_doms"]) + ctx["kept"]) and
          all(float(eqd[i].findtext("Isotropic_conductivity")) == round(ctx["D"], 6) and
              eqd[i].find("Anisotropic_conductivity") is None for i in ctx["net_doms"]) and
          all(eqd[i].find("Stimulus") is None for i in ctx["kept"]) and
          {i: float(eqd[i].find("Stimulus").findtext("Start_time")) for i in ctx["net_doms"] if i != 1} ==
          {i: v[0] for i, v in ctx["starts"].items()} and
          int(g.findtext("Number_of_time_steps")) == steps and int(g.findtext("Increment_in_saving_VTK_files")) == save
          and root.find("Add_equation").find("ECGLeads") is not None)
    for i in ctx["kept"]:
        a28 = ctx["doms"][i]
        ok &= (eqd[i].findtext("Include_xml").strip() == a28["file"] and
               float(eqd[i].findtext("Isotropic_conductivity")) == a28["iso"] and
               float(eqd[i].findtext("Anisotropic_conductivity")) == a28["aniso"])
    if not ok:
        stop(f"{out}/solver.xml did not read back as intended")
    nd = np.loadtxt(os.path.join(out, "heart_domain.dat"), dtype=np.int64)
    if not np.array_equal(nd, ctx["new_dom"]):
        stop(f"{out}/heart_domain.dat did not read back")
    if ctx["run_ndom"] is not None and not np.array_equal(
            np.loadtxt(os.path.join(out, "purkinje_domain.dat"), dtype=np.int64).ravel(), ctx["run_ndom"]):
        stop(f"{out}/purkinje_domain.dat did not read back")
    rec = dict(script=f"make_purkinje_run.py {VERSION}", written=time.strftime("%Y-%m-%d %H:%M:%S"), label=label,
               steps=steps, save=save, dt=dt, t_end_ms=steps * dt, frame_ms=save * dt, np=a.np, solver=a.solver,
               conductivity=dict(D=ctx["D"], value=a.value, note=ctx["D_note"], calibration=a.calibration),
               starts={str(i): v[0] for i, v in ctx["starts"].items()}, site_starts=ctx["site_starts"],
               search=ctx["search"], domain_map=ctx["map"],
               initial_states=None if not ctx.get("initial_states") else dict(
                   path=a.initial_states, files=sorted(ctx["initial_states"])),
               moved_cells=ctx["moved"], inputs=ctx["inputs"],
               files_md5={f: md5(os.path.join(out, f)) for f in sorted(os.listdir(out))
                          if os.path.isfile(os.path.join(out, f)) and f != "run.json"})
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(jsonable(rec), fh, indent=1)
    say(f"  wrote {out}: {steps} steps of {dt:g} ms ({steps * dt:g} ms), a frame every {save} steps "
        f"({save * dt:g} ms); run.sh: mpiexec -n {a.np}")


ENSEMBLES = {                       # log.md section 23, A3: the members' sets in search_network.py's part robust
    "E1": dict(set="reference", what="run_b's set-up", network="Purkinje/order_test/networks/fixed/seed{s:02d}"),
    "E2": dict(set="best", what="the seed-robust best case", network="{robust}/networks/seed{s:02d}"),
}
ENSEMBLE_DIR = "Purkinje/ensemble_{e}"
MEMBER_FACE = "Purkinje/case01_b/endo_face.vtp"     # R28's endocardial face, as for run_b (the same for every network)
NON_MEMBER = dict(network="Purkinje/case01/seed01", face="Purkinje/case01/endo_face.vtp",
                  calibration="Purkinje/cable_calibration/calibration.json", out_test="Purkinje/run_seed01_test",
                  out="Purkinje/run_seed01")


def parse_member(spec):
    """E1:2, E1:3-10 or E2:1,4,7 -> ("E1", [seeds])."""
    m = re.fullmatch(r"(E[12]):([0-9,\-]+)", spec.strip())
    if not m:
        stop(f"--member {spec}: expected E1:N or E2:N (a seed, a range N-M, or a list N,M)")
    seeds = []
    for part in m.group(2).split(","):
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            seeds += list(range(lo, hi + 1))
        elif part:
            seeds.append(int(part))
    if not seeds or len(set(seeds)) != len(seeds):
        stop(f"--member {spec}: no seed, or a seed twice")
    return m.group(1), seeds


def member_paths(e, seed, robust):
    d = ENSEMBLE_DIR.format(e=e)
    return dict(network=ENSEMBLES[e]["network"].format(s=seed, robust=os.path.dirname(robust)), face=MEMBER_FACE,
                calibration=os.path.join(d, "calibration", f"seed{seed:02d}", "calibration.json"),
                out_test=os.path.join(d, f"seed{seed:02d}_test"), out=os.path.join(d, f"seed{seed:02d}"))


def member_case(a, netj, net_md5):
    """A member of an ensemble (log.md section 23, A3; --member): seed N's network of a set-up of search_network.py's
    part robust (--robust): E1, run_b's set-up (its reference); E2, its seed-robust best case. Checked as --search's
    best case: the network is the member's (purkinje.vtu md5 as the robust search grew it; network.json's seed and
    first branches); the prediction is the robust search's for this network. Returns dict(start, cv, record)."""
    if not os.path.isfile(a.robust):
        stop(f"{a.robust} not found (search_network.py --part robust)")
    J = json.load(open(a.robust, encoding="utf-8"))
    if (J.get("settings") or {}).get("part") != "robust":
        stop(f"{a.robust}: not a part robust result")
    e, seed = a.member_e, a.member_seed
    st = ENSEMBLES[e]["set"]
    nets = ((J.get("result") or {}).get(st) or {}).get("networks") or []
    c = next((n for n in nets if int(n.get("seed", -1)) == seed), None)
    if c is None:
        stop(f"{a.robust}: no {st} network for seed {seed} (its seeds: {[n.get('seed') for n in nets]})")
    if c.get("invalid") or c.get("distance") is None:
        stop(f"{a.robust}: the {st} network of seed {seed} was not scored ({c.get('invalid') or 'no QRS end'})")
    want = c["network"]["md5"]["purkinje.vtu"]
    check("network is the member's", want == net_md5,
          f"purkinje.vtu md5 {net_md5}" + ("" if want == net_md5 else f" ({a.robust}, {st} seed {seed}: {want})"))
    check("seed", int(netj.get("seed", -1)) == seed, f"network.json: seed {netj.get('seed')}")
    fb = netj.get("first_branch") or {}
    x = c["x"]
    sites = list(netj["per_site"])
    same = all(s in fb and abs(fb[s]["length_mm"] - x[6 + i]) < 1e-9 and abs(fb[s]["angle_deg"] - x[11 + i]) < 1e-9
               for i, s in enumerate(sites))
    check("first branches", same, "network.json: " + ", ".join(
        f"{s} {fb[s]['length_mm']:g} mm {fb[s]['angle_deg']:+g} deg" for s in sites if s in fb)
          + ("" if same else "; the member's set-up: " + ", ".join(
              f"{s} {x[6 + i]:g} mm {x[11 + i]:+g} deg" for i, s in enumerate(sites))))
    pred = c.get("prediction") or {}
    record = dict(json=a.robust, md5=md5(a.robust), part="robust", member=dict(ensemble=e, set=st, seed=seed),
                  best_x=x, cv=float(c["cv"]), start={k: float(v) for k, v in c["start"].items()}, met=c.get("met"),
                  distance=c.get("distance"), activation=pred.get("activation"),
                  activation_array=pred.get("activation_array"), ecg=pred.get("ecg"), ecg_key=pred.get("ecg_key"))
    say(f"  member {e}, seed {seed}: {ENSEMBLES[e]['what']} ({a.robust}, {st}); the virtual test predicted "
        f"{c.get('met')} of 7 for this network; {float(c['cv']):.2f} m/s, start "
        + ", ".join(f"{k} {float(v):g} ms" for k, v in c["start"].items()))
    for f in (record["activation"], record["ecg"]):
        if not f or not os.path.isfile(f):
            say(f"  (note: {f} not found: measure and beat will not compare with the prediction)")
    return dict(start=record["start"], cv=record["cv"], record=record)


def write_member_script(a, e, seeds):
    """run_members.sh: each member's coupling test, measure, and, if measure says PROCEED, its full beat and beat;
    --parallel members at a time."""
    d = ENSEMBLE_DIR.format(e=e)
    path = os.path.join(d, "run_members.sh")
    lab = " ".join(f"{s:02d}" for s in seeds)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"""#!/bin/bash
# written by make_purkinje_run.py {VERSION} make --member {e}:{",".join(map(str, seeds))}
# For each member, {a.parallel} at a time (each mpiexec -n {a.np}): the coupling test, measure, and only if measure says
# PROCEED, the full beat and beat. Progress here; each step's output in the member's folders.
cd "$(dirname "$0")/../.." || exit 1
member() {{
  s=$1; d={d}
  echo "== seed $s: coupling test, $(date '+%d %b %H:%M')"
  bash $d/seed${{s}}_test/run.sh > /dev/null || {{ echo "seed $s: the coupling test failed: $d/seed${{s}}_test/solver.log"; return 1; }}
  python3 Purkinje/scripts/make_purkinje_run.py measure --member {e}:$s > $d/seed${{s}}_test/measure.log 2>&1
  v=$(python3 -c "import json; print(json.load(open('$d/seed${{s}}_test/coupling.json'))['result'].get('verdict'))" 2>/dev/null)
  if [ "$v" != "PROCEED" ]; then echo "seed $s: measure says ${{v:-nothing}}: no full beat ($d/seed${{s}}_test/coupling_report.txt)"; return 1; fi
  echo "== seed $s: PROCEED; full beat, $(date '+%d %b %H:%M')"
  bash $d/seed${{s}}/run.sh > /dev/null || {{ echo "seed $s: the full beat failed: $d/seed${{s}}/solver.log"; return 1; }}
  python3 Purkinje/scripts/make_purkinje_run.py beat --member {e}:$s > $d/seed${{s}}/beat.log 2>&1
  echo "== seed $s: done, $(date '+%d %b %H:%M'): $d/seed${{s}}/beat_report.txt"
}}
export -f member
printf "%s\\n" {lab} | xargs -P {a.parallel} -I{{}} bash -c 'member {{}}'
echo "all members finished, $(date '+%d %b %H:%M')"
""")
    os.chmod(path, 0o755)
    say(f"\nwrote {path}: seeds {lab}, {a.parallel} at a time, {a.np} processes each")
    return path


def search_best(a, netj, net_md5):
    """The best case of search_network.py's JSON (--search), checked against the network: its md5 and, for part (b),
    the first branches of network.json. Returns dict(start, cv, record)."""
    if not os.path.isfile(a.search):
        stop(f"{a.search} not found")
    J = json.load(open(a.search, encoding="utf-8"))
    best = (J.get("result") or {}).get("best")
    if not best or "start" not in best or "cv" not in best:
        stop(f"{a.search}: no best case (result.best with start times and speed)")
    part = J.get("settings", {}).get("part") or "a"
    folder = os.path.dirname(a.search)
    pre = os.path.splitext(os.path.basename(a.search))[0]
    if part == "b":
        want = best.get("network", {}).get("md5", {}).get("purkinje.vtu")
        check("network is the search's best", want == net_md5,
              f"purkinje.vtu md5 {net_md5}" + ("" if want == net_md5 else f" (the search's best case: {want})"))
        fb = netj.get("first_branch") or {}
        x = best["x"]
        sites = list(netj["per_site"])
        same = all(s in fb and abs(fb[s]["length_mm"] - x[6 + i]) < 1e-9 and abs(fb[s]["angle_deg"] - x[11 + i]) < 1e-9
                   for i, s in enumerate(sites))
        check("first branches", same, "network.json: " + ", ".join(
            f"{s} {fb[s]['length_mm']:g} mm {fb[s]['angle_deg']:+g} deg" for s in sites if s in fb)
              + ("" if same else "; the search's best case: " + ", ".join(
                  f"{s} {x[6 + i]:g} mm {x[11 + i]:+g} deg" for i, s in enumerate(sites))))
    else:
        want = J.get("inputs", {}).get("network", {}).get("md5", {}).get("purkinje.vtu")
        check("network is the search's", want == net_md5,
              f"purkinje.vtu md5 {net_md5}" + ("" if want == net_md5 else f" (the search's network: {want})"))
    act = os.path.join(folder, f"{pre}_activation.vtu")
    ecg = os.path.join(folder, f"{pre}_best_ecg.npz")
    record = dict(json=a.search, md5=md5(a.search), part=part, best_x=best.get("x"), cv=float(best["cv"]),
                  start={k: float(v) for k, v in best["start"].items()}, met=best.get("met"),
                  distance=best.get("distance"), activation=act, activation_array="best_ms", ecg=ecg, ecg_key="best")
    say(f"  search: {a.search}, part ({part}): best case {best.get('met')} of 7, {float(best['cv']):.2f} m/s, start "
        + ", ".join(f"{k} {float(v):g} ms" for k, v in best["start"].items()))
    for f in (act, ecg):
        if not os.path.isfile(f):
            say(f"  (note: {f} not found: measure and beat will not compare with the prediction)")
    return dict(start=record["start"], cv=record["cv"], record=record)


def cmd_make(a):
    t0 = time.time()
    say(f"make_purkinje_run.py {VERSION} make: R28 with " + (
        f"member {a.member_e} seed {a.member_seed}: {ENSEMBLES[a.member_e]['what']}, seed {a.member_seed}'s network "
        f"({a.robust})" if a.member_seed is not None else "seed 1's network" if not a.search else
        f"the best case of {a.search}"))
    xml_path = os.path.join(a.run, a.xml)
    raw, root28, doms = r28_domains(xml_path)
    inputs = {}
    for k, p in (("xml", xml_path), ("mesh", os.path.join(a.run, MESH)), ("face", a.face), ("cell", a.cell),
                 ("calibration", a.calibration), ("network_vtu", os.path.join(a.network, "purkinje.vtu")),
                 ("network_domain", os.path.join(a.network, "purkinje_domain.dat")),
                 ("network_endnodes", os.path.join(a.network, "purkinje_endnodes.txt"))):
        if not os.path.isfile(p):
            stop(f"{p} not found (run from SimVascular_project_files)")
        inputs[k] = dict(path=p, md5=md5(p))
    say("\nChecks")
    check("R28's XML", inputs["xml"]["md5"] == R28_XML_MD5, f"{xml_path} md5 {inputs['xml']['md5']}"
          + ("" if inputs["xml"]["md5"] == R28_XML_MD5 else f" (R28: {R28_XML_MD5})"))
    prm_path = os.path.join(os.path.dirname(os.path.normpath(a.network)), "parameters.json")
    if os.path.isfile(prm_path):
        prm = json.load(open(prm_path, encoding="utf-8"))
        want = prm.get("inputs", {}).get("mesh", {}).get("md5")
        check("mesh the networks were grown on", want == inputs["mesh"]["md5"],
              f"{MESH} md5 {inputs['mesh']['md5']}" + ("" if want == inputs["mesh"]["md5"] else f" (parameters.json: {want})"))
    netj = json.load(open(os.path.join(a.network, "network.json"), encoding="utf-8"))
    bad = [f for f, m in netj.get("files_md5", {}).items() if os.path.isfile(os.path.join(a.network, f)) and
           md5(os.path.join(a.network, f)) != m]
    check("network files", not bad, "md5 as in network.json" if not bad else f"md5 differs: {bad}")
    S = (member_case(a, netj, inputs["network_vtu"]["md5"]) if a.member_seed is not None else
         search_best(a, netj, inputs["network_vtu"]["md5"]) if a.search else None)
    cal = json.load(open(a.calibration, encoding="utf-8"))
    res = cal.get("measure", {}).get("result")
    if not res or cal["measure"].get("state") != "final":
        stop(f"{a.calibration}: the calibration is not final (run calibrate_cable.py measure until it ends with Result)")
    T = 2.0 if S is None else round(S["cv"], 2)          # the speed the run is for
    if a.value == "network":
        n = res.get("network")
        if not n or not n.get("verified"):
            stop(f"{a.calibration}: no verified network value")
        D, note = float(n["D"]), f"calibrate_cable.py network value, v_eq {n['v_eq']:.3f} m/s for {n['target']:g} m/s"
        if S is not None:
            check("calibration speed", abs(float(n["target"]) - T) < 1e-9,
                  f"network target {n['target']:g} m/s, the search's best case {T:g} m/s")
            rj_ = os.path.join(os.path.dirname(a.calibration), n.get("run", ""), "run.json")
            src = json.load(open(rj_, encoding="utf-8")).get("source_md5", {}) if os.path.isfile(rj_) else {}
            check("calibration network", src.get("purkinje.vtu") == inputs["network_vtu"]["md5"],
                  f"{rj_}: purkinje.vtu md5 {src.get('purkinje.vtu')} (this network: {inputs['network_vtu']['md5']})")
    else:
        c = res["cable"].get(str(float(T)))
        if not c or not c.get("verified"):
            stop(f"{a.calibration}: no verified cable value for {T:g} m/s")
        D, note = float(c["D"]), f"calibrate_cable.py cable value for {T:g} m/s"
    D = round(D, 6)
    check("calibration", True, f"{a.calibration}: Isotropic_conductivity {D:.6f} mm2/ms ({note})")
    # heart mesh, face, network
    g = read_ug(os.path.join(a.run, MESH))
    P = points(g)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int64)
    fib = vtk_to_numpy(g.GetCellData().GetArray("FIB_DIR")).astype(np.float64)
    if g.GetNumberOfCells() != len(dom) or not np.all(np.array([g.GetCellType(i) for i in range(0, len(dom), 9973)])
                                                       == vtk.VTK_TETRA):
        stop(f"{MESH}: expected tetrahedra with DOMAIN_ID")
    fn = np.linalg.norm(fib, axis=1)
    counts = dict(zip(*np.unique(dom, return_counts=True)))
    mp, myo = domain_map(doms, counts)
    kept = sorted(set(mp.values()))
    moved = {int(i): int(c) for i, c in counts.items() if mp[i] != i}
    check("domains", True, "R28 " + ", ".join(f"{i}->{mp[i]}" for i in sorted(mp) if mp[i] != i)
          + f"; kept {kept[0]}-{kept[-1]} (myocardium, one per APD band)")
    net_doms = NET_DOMAINS if S is None else tuple(range(1, 2 + len(netj["per_site"])))
    check("domain IDs", not set(net_doms) & set(kept), f"network {list(net_doms)}, heart {kept}")
    check("fibres", bool(np.all(np.abs(fn - 1) < 1e-3)), f"all {len(fn):,} tetrahedra have a unit fibre (min |f| "
                                                         f"{fn.min():.4f})")
    new_dom = np.array([mp[i] for i in dom], dtype=np.int64)
    same_file = all(doms[i]["file"] == doms[mp[i]]["file"] for i in counts)
    check("TP06 file per tetrahedron", same_file, "unchanged for every tetrahedron")
    face = read_pd(a.face)
    F = points(face)
    d, k = cKDTree(P).query(F)
    check("endocardial face", d.max() == 0.0, f"{len(F):,} face points, all on mesh nodes (max distance {d.max():.1e})")
    fid = vtk_to_numpy(face.GetPointData().GetArray("GlobalNodeID")).astype(np.int64) - 1
    check("face GlobalNodeID", np.array_equal(fid, k), "1-based mesh node index of every face point")
    net = read_ug(os.path.join(a.network, "purkinje.vtu"))
    X = points(net)
    ends = np.loadtxt(os.path.join(a.network, "purkinje_endnodes.txt"), dtype=np.int64).ravel() - 1
    de, ke = cKDTree(F).query(X[ends])
    check("end nodes on face nodes", de.max() < 1e-9 and len(np.unique(ke)) == len(ke),
          f"{len(ends)} end nodes, max distance {de.max():.1e} mm, {len(np.unique(ke))} distinct face nodes")
    ndom = np.loadtxt(os.path.join(a.network, "purkinje_domain.dat"), dtype=np.int64).ravel()
    check("network domains", set(ndom.tolist()) <= set(NET_DOMAINS), f"{sorted(set(ndom.tolist()))}")
    r28_starts = sorted({float(re.search(r"<Start_time>\s*([^<\s]+)", doms[i]["text"]).group(1))
                         for i in doms if doms[i]["stim"]})
    run_ndom = None
    if S is None:
        starts = {}
        for site, rec in netj["per_site"].items():
            dd = int(ndom[int(rec["first_elements"][0])])
            st = float(rec["start_ms"])
            if dd in starts and starts[dd][0] != st:
                stop(f"network domain {dd} has two start times")
            starts.setdefault(dd, [st, []])[1].append(site)
        starts = {i: (v[0], ", ".join(v[1])) for i, v in sorted(starts.items())}
        site_starts = {site: float(rec["start_ms"]) for site, rec in netj["per_site"].items()}
        check("start times", sorted({v[0] for v in starts.values()}) == r28_starts,
              "; ".join(f"domain {i}: {v[0]:g} ms ({v[1]})" for i, v in starts.items()) + f" (R28's blocks: "
              f"{', '.join(f'{t:g}' for t in r28_starts)} ms)")
    else:
        # one domain per root's stimulus elements, 2, 3, ... in network.json's order, at the best case's start times
        run_ndom = np.ones_like(ndom)
        starts, stim = {}, set()
        for k, (site, rec) in enumerate(netj["per_site"].items()):
            fe = [int(e) for e in rec["first_elements"]]
            run_ndom[fe] = 2 + k
            stim.update(fe)
            starts[2 + k] = (float(S["start"][site]), site)
        site_starts = {v[1]: v[0] for v in starts.values()}
        check("stimulus elements", stim == set(np.flatnonzero(ndom != 1).tolist()),
              f"{len(stim)} elements, each root's first {len(fe)}: the same as the network's own stimulus domains")
        check("start times", set(site_starts) == set(S["start"]),
              "the search's best case: " + "; ".join(f"domain {i}: {v[0]:g} ms ({v[1]})" for i, v in starts.items())
              + f" (R28's blocks: {', '.join(f'{t:g}' for t in r28_starts)} ms)")
    init = None
    if a.initial_states:                         # log.md section 23, initial state
        if not os.path.isfile(a.initial_states):
            stop(f"{a.initial_states} not found (limit_cycle.py)")
        L = json.load(open(a.initial_states, encoding="utf-8"))
        init = {}
        for f in sorted({doms[i]["file"] for i in kept}):
            c = (L.get("cells") or {}).get(f)
            want = md5(os.path.join(a.run, f))
            ok = c is not None and c.get("md5") == want
            check(f"initial states, {f}", ok,
                  f"paced {c['beats']} beats at {c['bcl_ms']:g} ms from this file (md5 {want}); APD90 {c['apd90_first_ms']:.1f} "
                  f"ms on the first beat, {c['apd90_last_ms']:.1f} on the last" if ok else
                  f"{a.initial_states} has no states for this file (md5 {want})")
            if ok:
                init[f] = c
        inputs["initial_states"] = dict(path=a.initial_states, md5=md5(a.initial_states))
    if FAILED:
        stop(f"FAILED: {', '.join(FAILED)}: no run folder written")
    dt = float(root28.find("GeneralSimulationParameters").findtext("Time_step_size"))
    steps28 = int(root28.find("GeneralSimulationParameters").findtext("Number_of_time_steps"))
    save28 = int(root28.find("GeneralSimulationParameters").findtext("Increment_in_saving_VTK_files"))
    nc = dict(zip(*np.unique(new_dom, return_counts=True)))
    ctx = dict(raw=raw, doms=doms, kept=kept, map={int(i): int(j) for i, j in mp.items()}, moved=moved,
               new_counts={int(i): int(c) for i, c in sorted(nc.items())},
               new_dom=new_dom, D=D, D_note=note, starts=starts, dt=dt, inputs=inputs, net_doms=net_doms,
               run_ndom=run_ndom, site_starts=site_starts, search=None if S is None else S["record"], initial_states=init,
               xml_md5=inputs["xml"]["md5"], net_md5=inputs["network_vtu"]["md5"])
    say(f"\nMoved to myocardium: {sum(moved.values()):,} tetrahedra (" + ", ".join(f"domain {i}: {c:,}" for i, c in
                                                                          sorted(moved.items())) + ")")
    say("\nRun folders")
    write_folder(a, a.out_test, "coupling test", int(round(a.t_end_test / dt)), int(round(a.frame_test / dt)), ctx)
    write_folder(a, a.out, "full beat", steps28, save28, ctx)
    tail = (f" --member {a.member_e}:{a.member_seed}" if a.member_seed is not None else
            "" if not a.search else f" --out-test {a.out_test} --out {a.out}")
    say(f"\nNext: bash {a.out_test}/run.sh, then python3 Purkinje/scripts/make_purkinje_run.py measure{tail}; "
        f"the full beat (bash {a.out}/run.sh) once measure says PROCEED.")
    with open(os.path.join(a.out_test, "make_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    shutil.copy(os.path.join(a.out_test, "make_report.txt"), os.path.join(a.out, "make_report.txt"))
    print(f"wrote make_report.txt in both folders ({time.time() - t0:.0f} s)")


# --------------------------------------------------------------------------------------------------------- measure
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def ecg_leads(res_dir):
    """The 12 leads from the solver's 10 ecglead files (electrodes RA, LA, LL, RL, V1-V6; Wilson terminal), as
    virtual_test.py forms them."""
    D = [np.loadtxt(os.path.join(res_dir, f"ecglead_{k}.txt"), delimiter=",", ndmin=2) for k in range(1, 11)]
    t = D[0][:, 0]
    if any(len(d) != len(t) for d in D):
        return None, None
    ph = np.stack([d[:, 1] for d in D], 1)
    RA, LA, LL = ph[:, 0], ph[:, 1], ph[:, 2]
    wct = (RA + LA + LL) / 3
    X = np.stack([LA - RA, LL - RA, LL - LA, RA - (LA + LL) / 2, LA - (RA + LL) / 2, LL - (RA + LA) / 2]
                 + [ph[:, 4 + k] - wct for k in range(6)], -1)
    return t, X


def frames_of(run):
    best = None
    for d in glob.glob(os.path.join(run, "*-procs")):
        fr = glob.glob(os.path.join(d, "result_*.vtu"))
        if fr:
            newest = max(os.path.getmtime(f) for f in fr)
            if best is None or newest > best[0]:
                best = (newest, d, fr)
    if best is None:
        return None, []
    return best[1], sorted(best[2], key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))


def activation(frames, nodes_xyz, dt, thr):
    """First up-crossing of thr at every point of the frames (network nodes, then heart nodes); frame times from
    TimeValue (else step x dt). Returns activation per frame point and the frame points."""
    g = read_ug(frames[0])
    P = points(g)
    if len(P) != len(nodes_xyz) or np.abs(P - nodes_xyz).max() > 1e-3:
        stop(f"{frames[0]}: its points are not the network's nodes followed by the heart's")
    t_act = np.full(len(P), np.nan)
    v_prev = t_prev = None
    times = []
    for f in frames:
        g = read_ug(f)
        tv = g.GetFieldData().GetArray("TimeValue")
        t = float(vtk_to_numpy(tv).ravel()[0]) if tv is not None else int(re.search(r"result_(\d+)\.vtu$", f)
                                                                            .group(1)) * dt
        v = vtk_to_numpy(g.GetPointData().GetArray("Membrane_potential")).astype(np.float64)
        if v_prev is None:
            t_act[v >= thr] = t
        else:
            up = np.isnan(t_act) & (v_prev < thr) & (v >= thr)
            t_act[up] = t_prev + (thr - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
        v_prev, t_prev = v, t
        times.append(t)
    return t_act, np.array(times)


def resolve_prediction(a, rj):
    """What measure and beat compare with: for a run made with --search (run.json: search) the search's best case,
    unless --virtual-activation or --virtual-case is given; otherwise the virtual test's case (--virtual-case, default
    seed01_cv2). Sets a.virtual_activation and a.virtual_case (the activation file and its array) and returns the
    prediction's name, labels, output array name and the 12-lead references in order: prediction, R28."""
    srec = rj.get("search")
    if hasattr(a, "virtual_ecg"):                    # beat: R28's leads (and the virtual test's cases)
        a.virtual_ecg = a.virtual_ecg or R28_ECG
    if srec is not None and a.virtual_activation is None and a.virtual_case is None:
        a.virtual_activation, a.virtual_case = srec["activation"], srec["activation_array"]
        name, label = "search_best", f"the search's best case ({srec['json']})"
        short, array_out = "search's best case", "prediction_ms"
        if srec.get("member"):
            mb = srec["member"]
            label = f"the virtual test's prediction for this network ({mb['set']} seed {mb['seed']}, {srec['json']})"
            short = "prediction for this network"
        srcs = [(srec["ecg"], None)]
        r28 = getattr(a, "virtual_ecg", None) or R28_ECG
    else:
        a.virtual_activation = a.virtual_activation or "Purkinje/virtual_test/activation.vtu"
        a.virtual_case = a.virtual_case or "seed01_cv2"
        name, label = a.virtual_case, f"the virtual test ({a.virtual_case})"
        short, array_out = f"virtual test, {a.virtual_case}", f"virtual_{a.virtual_case}_ms"
        srcs = []
        r28 = a.virtual_ecg if hasattr(a, "virtual_ecg") else \
            os.path.join(os.path.dirname(a.virtual_activation), "virtual_ecg.npz")
    ecg = {}
    if srcs and os.path.isfile(srcs[0][0]):
        Z = np.load(srcs[0][0], allow_pickle=True)
        ecg[name] = (Z["t"], Z[srec["ecg_key"]])
    if os.path.isfile(r28):
        V = np.load(r28, allow_pickle=True)
        cases = [str(c) for c in V["cases"]]
        for c in ((name, "R28_measured") if not srcs else ("R28_measured",)):
            if c in cases:
                ecg[c] = (V["t"], V["X"][cases.index(c)])
    src = ", ".join([f for f, _ in srcs] + [r28])
    return dict(name=name, label=label, short=short, array_out=array_out, ecg=ecg, src=src,
                search=srec is not None and bool(srcs))


def cmd_measure(a, st):
    t0 = time.time()
    run = a.out_test
    rj = json.load(open(os.path.join(run, "run.json"), encoding="utf-8"))
    say(f"make_purkinje_run.py {VERSION} measure: coupling test {run} ({rj['t_end_ms']:g} ms, network at "
        f"{rj['conductivity']['D']:.6f} mm2/ms)")
    pred = resolve_prediction(a, rj)
    if a.calibration_dir is None:
        a.calibration_dir = os.path.dirname(rj["conductivity"]["calibration"])
    if pred["search"]:
        say(f"  the search's best case: {rj['search']['json']} ({rj['search']['met']} of 7 predicted); start times "
            + ", ".join(f"{k} {v:g} ms" for k, v in rj["site_starts"].items()))
    pdir, fr = frames_of(run)
    if not fr:
        stop(f"no result frames in {run}: run {run}/run.sh first")
    net = read_ug(os.path.join(run, "purkinje.vtu"))
    X = points(net)
    E = cells(net, 2)
    heart = read_ug(os.path.join(run, MESH))
    P = points(heart)
    T4 = cells(heart, 4)
    Nn = len(X)
    t, times = activation(fr, np.vstack([X, P]), rj["dt"], a.threshold)
    if np.diff(times).max() > 1.5 * rj["frame_ms"] or times[-1] < rj["t_end_ms"] - 1.5 * rj["frame_ms"]:
        stop(f"the frames do not cover the test (last frame {times[-1]:g} ms of {rj['t_end_ms']:g}): run it again")
    tn, th = t[:Nn], t[Nn:]
    T_end = float(times[-1])
    st.update(frames=len(fr), t_end=T_end)
    say(f"  {len(fr)} frames to {T_end:g} ms ({os.path.basename(pdir)}); activation: first up-crossing of "
        f"{a.threshold:g} mV")
    netj = json.load(open(os.path.join(run, "network.json"), encoding="utf-8"))
    ends = np.loadtxt(os.path.join(run, "purkinje_endnodes.txt"), dtype=np.int64).ravel() - 1
    deg = np.bincount(E.ravel(), minlength=Nn)
    # network-alone activation at the same conductivity (calibrate_cable.py), if there
    alone, alone_starts = None, {}
    D = rj["conductivity"]["D"]
    cand = glob.glob(os.path.join(a.calibration_dir, f"network_D{D:.4f}", "network_activation.vtu"))
    if cand:
        ga = read_ug(cand[0])
        if np.abs(points(ga) - X).max() < 1e-9:
            alone = vtk_to_numpy(ga.GetPointData().GetArray("activation_ms")).astype(np.float64)
            alone[alone < 0] = np.nan
            nj = os.path.join(os.path.dirname(cand[0]), "network.json")
            if os.path.isfile(nj):                   # the start times the network-alone run used
                alone_starts = {k: float(v["start_ms"]) for k, v in
                                json.load(open(nj, encoding="utf-8"))["per_site"].items()}
    # trees: root, stimulus elements, end of the stimulus elements, nodes
    adj = [[] for _ in range(Nn)]
    for e, (p, q) in enumerate(E):
        adj[p].append(q)
        adj[q].append(p)
    elen = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
    say("\n1. Network")
    trees = []
    owner = np.full(Nn, -1)
    elookup = {}
    for e, (p, q) in enumerate(E):
        elookup[(int(p), int(q))] = e
        elookup[(int(q), int(p))] = e
    for k, (site, rec) in enumerate(netj["per_site"].items()):
        fe = [int(e) for e in rec["first_elements"]]
        sn = np.unique(E[fe].ravel())
        root = int(sn[deg[sn] == 1][0])
        # BFS from the root: owner and path
        path = {root: 0.0}
        owner[root] = k
        stack = [root]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if owner[v] == -1:
                    owner[v] = k
                    path[v] = path[u] + elen[elookup[(u, v)]]
                    stack.append(v)
        pe = int(max(sn, key=lambda n: path[n]))
        start = float(rj.get("site_starts", {}).get(site, rec["start_ms"]))      # the run's start time
        trees.append(dict(site=site, root=root, pe=pe, start=start, path=path))
    if alone is not None:                            # the network alone, each tree shifted to the run's start time
        shift = {tr["site"]: tr["start"] - alone_starts.get(tr["site"], tr["start"]) for tr in trees}
        for k, tr in enumerate(trees):
            if shift[tr["site"]]:
                alone[owner == k] += shift[tr["site"]]
        if any(shift.values()):
            say("  network alone (" + os.path.dirname(cand[0]) + ") shifted to this run's start times: "
                + ", ".join(f"{k} {v:+g} ms" for k, v in shift.items()))
    tips = np.array([i for i in ends if deg[i] == 1 and i not in {tr["root"] for tr in trees}])
    rows = []
    for k, tr in enumerate(trees):
        nodes = np.flatnonzero(owner == k)
        launch = tn[tr["pe"]] - tr["start"]
        q = dict(site=tr["site"], start=tr["start"], launch_ms=float(launch))
        if alone is not None:
            due = nodes[alone[nodes] <= T_end - a.margin]
            q["due"] = int(len(due))
            q["due_not_activated"] = int(np.isnan(tn[due]).sum())
            both = nodes[np.isfinite(tn[nodes]) & np.isfinite(alone[nodes])]
            dl = tn[both] - alone[both]
            q["vs_alone_ms"] = dict(median=float(np.median(dl)) if len(dl) else np.nan,
                                    p95=float(np.percentile(dl, 95)) if len(dl) else np.nan,
                                    max=float(dl.max()) if len(dl) else np.nan, n=int(len(dl)))
        q["activated"] = int(np.isfinite(tn[nodes]).sum())
        q["nodes"] = int(len(nodes))
        rows.append(q)
    st["trees"] = rows
    say(f"  {'tree':8s} {'start':>5s} {'launch':>7s} {'activated':>15s}" + (
        f" {'due by ' + format(T_end - a.margin, 'g') + ' ms (alone)':>22s} {'vs network alone: median/p95/max':>34s}"
        if alone is not None else ""))
    for q in rows:
        lt = f"{q['launch_ms']:5.2f}ms" if np.isfinite(q["launch_ms"]) else "    -  "
        say(f"  {q['site']:8s} {q['start']:5.1f} {lt} {q['activated']:6d}/{q['nodes']:<6d}"
            + (f" {q['due']:8d}, {q['due_not_activated']} not activated   "
               f"{q['vs_alone_ms']['median']:+6.2f} {q['vs_alone_ms']['p95']:+6.2f} {q['vs_alone_ms']['max']:+6.2f} ms "
               f"({q['vs_alone_ms']['n']} nodes)" if alone is not None else ""))
    if alone is None:
        say(f"  (no network-alone run at {D:.4f} in {a.calibration_dir}: no comparison)")
    # ---- 2. junctions: the merged node and its heart neighbours
    say("\n2. Junctions")
    F = P
    kd = cKDTree(F)
    dj, hj = kd.query(X[tips])
    if dj.max() > 1e-6:
        stop("a junction is not on a heart node")
    # heart neighbours of each junction node: nodes sharing a tetrahedron
    want = np.zeros(len(P), bool)
    want[hj] = True
    sel = want[T4].any(axis=1)
    nb = {int(h): set() for h in hj}
    for tet in T4[sel]:
        for h in tet:
            if h in nb:
                nb[int(h)].update(int(x) for x in tet if x != h)
    jt = tn[tips]
    delay = np.full(len(tips), np.inf)
    for i, (j, h) in enumerate(zip(tips, hj)):
        tt = th[np.array(sorted(nb[int(h)]))]
        if np.isfinite(jt[i]):
            delay[i] = np.median(np.where(np.isfinite(tt), tt, np.inf)) - jt[i]
    reached = np.isfinite(jt) & (jt <= T_end - rj["frame_ms"])
    cap = reached & (delay <= a.capture_ms)
    undecided = reached & ~cap & (jt > T_end - a.capture_ms)        # not captured yet, but the window is too short
    counted = reached & ~undecided
    n_c = int(counted.sum())
    dc = delay[cap]
    st["junctions"] = dict(total=int(len(tips)), reached=int(reached.sum()), counted=n_c, captured=int(cap.sum()),
                           undecided=int(undecided.sum()),
                           delay_captured=dict(median=float(np.median(dc)) if len(dc) else np.nan,
                                               p5=float(np.percentile(dc, 5)) if len(dc) else np.nan,
                                               p95=float(np.percentile(dc, 95)) if len(dc) else np.nan,
                                               max=float(dc.max()) if len(dc) else np.nan))
    say(f"  {len(tips)} junctions; {int(reached.sum())} reached by the network in the test; {n_c} can be judged "
        f"(captured, or reached at least {a.capture_ms:g} ms before the end)")
    if n_c:
        per = []
        for k, tr in enumerate(trees):
            m = counted & (owner[tips] == k)
            per.append(f"{tr['site']} {int((cap & m).sum())}/{int(m.sum())}")
        say(f"  captured (heart neighbours' median activation within {a.capture_ms:g} ms of the junction's): "
            f"{int(cap.sum())} of {n_c} ({100 * cap.sum() / n_c:.1f}%): " + ", ".join(per))
    if len(dc):
        jd_ = st["junctions"]["delay_captured"]
        say(f"  junction delay of the captured: median {jd_['median']:.2f} ms, 5-95% {jd_['p5']:.2f} to "
            f"{jd_['p95']:.2f} ms, max {jd_['max']:.2f} ms (physiological orthodromic delay 5-15 ms: Vergara et al. "
            f"2016, from Berenfeld & Jalife 1998 and Huelsing et al. 1998)")
    # ---- 3. heart against the virtual test
    say("\n3. Heart")
    act_h = np.isfinite(th)
    st["heart_activated"] = int(act_h.sum())
    say(f"  {int(act_h.sum()):,} of {len(P):,} heart nodes activated by {T_end:g} ms")
    vt = None
    if a.virtual_activation and os.path.isfile(a.virtual_activation):
        gv = read_ug(a.virtual_activation)
        if gv.GetNumberOfPoints() == len(P) and gv.GetPointData().GetArray(a.virtual_case) is not None:
            vt = vtk_to_numpy(gv.GetPointData().GetArray(a.virtual_case)).astype(np.float64)
            vt[vt < 0] = np.nan                      # not activated in the prediction
    if vt is not None:
        m = act_h & (vt <= T_end)
        dlt = th[m] - vt[m]
        pred_n = int((vt <= T_end - a.margin).sum())
        pred_hit = int((act_h & (vt <= T_end - a.margin)).sum())
        st["vs_virtual"] = dict(n=int(m.sum()), median=float(np.median(dlt)), p5=float(np.percentile(dlt, 5)),
                                p95=float(np.percentile(dlt, 95)), predicted_by=pred_n, of_which_activated=pred_hit)
        say(f"  against {pred['label']}: {int(m.sum()):,} nodes activated in both by {T_end:g} ms; "
            f"simulation minus prediction median {np.median(dlt):+.2f} ms (5-95% {np.percentile(dlt, 5):+.2f} to "
            f"{np.percentile(dlt, 95):+.2f}); of the {pred_n:,} nodes predicted by {T_end - a.margin:g} ms, "
            f"{pred_hit:,} activated ({100 * pred_hit / max(pred_n, 1):.1f}%)")
    else:
        say(f"  ({a.virtual_activation} with {a.virtual_case} not found: no comparison)")
    # ---- 4. ECG over the test window
    say("\n4. ECG")
    te, Xe = ecg_leads(pdir)
    ref = pred["ecg"]
    if te is None:
        say("  ecglead files incomplete: no comparison")
    elif not ref:
        say(f"  {pred['src']} not found: no comparison")
    else:
        m = te <= T_end
        cmp_ = {}
        for c, (tv, Xv) in ref.items():
            Xi = np.stack([np.interp(te[m], tv, Xv[:, k]) for k in range(12)], 1)
            r = [float(np.corrcoef(Xe[m, k], Xi[:, k])[0, 1]) if np.std(Xe[m, k]) > 0 and np.std(Xi[:, k]) > 0
                 else np.nan for k in range(12)]
            amp = [float(np.abs(Xe[m, k]).max() / max(np.abs(Xi[:, k]).max(), 1e-12)) for k in range(12)]
            cmp_[c] = dict(r=r, amp_ratio=amp)
            say(f"  against {c}, 0-{T_end:g} ms: correlation per lead " + ", ".join(
                f"{LEADS[k]} {r[k]:.2f}" for k in range(12)))
        st["ecg"] = cmp_
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(3, 4, figsize=(13, 7.5), sharex=True)
            for k, ax in enumerate(axs.T.ravel()):
                ax.plot(te[m], Xe[m, k], color="#c0392b", lw=1.6, label="coupling test (simulated)")
                if pred["name"] in ref:
                    tv, Xv = ref[pred["name"]]
                    ax.plot(tv[tv <= T_end], Xv[tv <= T_end, k], color="#1f6fb4", lw=1.1, ls="--",
                            label=pred["short"])
                if "R28_measured" in ref:
                    tv, Xv = ref["R28_measured"]
                    ax.plot(tv[tv <= T_end], Xv[tv <= T_end, k], color="#888888", lw=0.9,
                            label="R28 (measured)")
                ax.set_title(LEADS[k], fontsize=9, loc="left")
                ax.tick_params(labelsize=7)
                ax.axhline(0, color="#cccccc", lw=0.6)
            axs[-1, 0].set_xlabel("time (ms)", fontsize=8)
            axs[0, 0].legend(fontsize=6.5, loc="upper left")
            fig.suptitle(f"Coupling test: first {T_end:g} ms of the 12 leads", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(os.path.join(run, "coupling_ecg.png"), dpi=120)
            plt.close(fig)
            say(f"  wrote {os.path.join(run, 'coupling_ecg.png')}")
        except Exception as exc:                                         # the figure must not hide the result
            say(f"  figure not drawn: {exc}")
    # ---- verdict
    say("\nVerdict")
    due_ok = all(q.get("due_not_activated", 0) == 0 for q in rows)
    cap_ok = n_c > 0 and cap.sum() >= 0.95 * n_c
    check("network", due_ok, "every network node due in the test window activated" if due_ok else
          "network nodes due in the test window did not activate (coupling slows or blocks the network)")
    check("junction capture", cap_ok, f"{int(cap.sum())} of {n_c} junctions captured (>= 95% needed)" if n_c else
          "no junction can be judged yet: the test is too short")
    st["verdict"] = "PROCEED" if not FAILED else "FLAG"
    say(f"  {st['verdict']}" + (": run the full beat (bash " + a.out + "/run.sh)" if not FAILED else
                                ": do not run the full beat yet; send the report"))
    # ---- outputs
    jd = np.full(len(X), np.nan)
    jd[tips] = delay
    pts = np.vstack([X, P])
    g = vtk.vtkUnstructuredGrid()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(pts), deep=True))
    g.SetPoints(vp)
    conn = np.concatenate([np.c_[np.full(len(E), 2), E].ravel(), np.c_[np.full(len(T4), 4), T4 + Nn].ravel()])
    ca = vtk.vtkCellArray()
    ida = vtk.vtkIdTypeArray()
    ida.DeepCopy(numpy_to_vtk(conn.astype(np.int64), deep=True, array_type=vtk.VTK_ID_TYPE))
    ca.SetCells(len(E) + len(T4), ida)
    types = np.r_[np.full(len(E), vtk.VTK_LINE), np.full(len(T4), vtk.VTK_TETRA)].astype(np.uint8)
    g.SetCells(numpy_to_vtk(types, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR), ca)
    for name, arr in (("activation_ms", np.nan_to_num(t, nan=-1.0)),
                      ("junction_delay_ms", np.nan_to_num(np.r_[jd, np.full(len(P), np.nan)], nan=-1.0, posinf=-1.0))):
        va = numpy_to_vtk(np.ascontiguousarray(arr, dtype=np.float64), deep=True)
        va.SetName(name)
        g.GetPointData().AddArray(va)
    if vt is not None:
        va = numpy_to_vtk(np.ascontiguousarray(np.r_[np.full(Nn, -1.0), np.nan_to_num(vt, nan=-1.0)]), deep=True)
        va.SetName(pred["array_out"])
        g.GetPointData().AddArray(va)
    mid = numpy_to_vtk(np.r_[np.zeros(len(E)), np.ones(len(T4))].astype(np.int32), deep=True)
    mid.SetName("Mesh_ID")
    g.GetCellData().AddArray(mid)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(os.path.join(run, "coupling_activation.vtu"))
    w.SetInputData(g)
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    w.Write()
    say(f"\nwrote {os.path.join(run, 'coupling_activation.vtu')} (ParaView: colour by activation_ms; Mesh_ID 0 = "
        f"network, 1 = heart) ({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------------------------------------- beat
CRITERIA = [("qrs", "QRS duration 60-100 ms"), ("axis", "QRS axis -30 to +90 deg"), ("v1", "R/S in V1 below 1"),
            ("trans", "R/S transition at V3 or V4"), ("q6", "q/R in V6 below 0.25"),
            ("t", "T waves: 9 of 9 checks"), ("start", "normal start of the QRS")]


def scorer():
    """The run log's rules and seven criteria, as virtual_test.py applies them (analyse_new.py ecg_metrics,
    qrs_start_scan.py), so that the simulation and the virtual test are scored by the same code."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import virtual_test as vt
    except ImportError:
        stop(f"virtual_test.py not found next to this script ({here}): it holds the run log's scoring code")
    return vt


def combined_vtu(path, X, E, P, T4, arrays):
    """Network lines then heart tetrahedra in one file, with point arrays; Mesh_ID 0 = network, 1 = heart."""
    Nn = len(X)
    g = vtk.vtkUnstructuredGrid()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(np.vstack([X, P])), deep=True))
    g.SetPoints(vp)
    conn = np.concatenate([np.c_[np.full(len(E), 2), E].ravel(), np.c_[np.full(len(T4), 4), T4 + Nn].ravel()])
    ca = vtk.vtkCellArray()
    ida = vtk.vtkIdTypeArray()
    ida.DeepCopy(numpy_to_vtk(conn.astype(np.int64), deep=True, array_type=vtk.VTK_ID_TYPE))
    ca.SetCells(len(E) + len(T4), ida)
    types = np.r_[np.full(len(E), vtk.VTK_LINE), np.full(len(T4), vtk.VTK_TETRA)].astype(np.uint8)
    g.SetCells(numpy_to_vtk(types, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR), ca)
    for name, arr in arrays.items():
        va = numpy_to_vtk(np.ascontiguousarray(np.nan_to_num(arr, nan=-1.0, posinf=-1.0, neginf=-1.0),
                                               dtype=np.float64), deep=True)
        va.SetName(name)
        g.GetPointData().AddArray(va)
    mid = numpy_to_vtk(np.r_[np.zeros(len(E)), np.ones(len(T4))].astype(np.int32), deep=True)
    mid.SetName("Mesh_ID")
    g.GetCellData().AddArray(mid)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    w.Write()


def crit_cells(s):
    """Value and pass/fail of each criterion for one scored ECG."""
    r = s["rules"]
    if r.get("qrs_off") is None:
        return {k: ("QRS end not found", False) for k, _ in CRITERIA}
    c = s["crit"]
    return dict(qrs=(f"{r['qrs_ms']:.1f} ms", c["qrs"]), axis=(f"{r['axis']:.0f} deg", c["axis"]),
                v1=(f"{r['rs']['V1']:.2f}", c["v1"]), trans=(r["transition"], c["trans"]),
                q6=(f"{r['v6_qR']:.2f}", c["q6"]), t=(f"{r.get('t_checks')}/9", c["t"]),
                start=("normal" if not s["why"] else "abnormal", c["start"]))


def cmd_beat(a, st):
    t0_ = time.time()
    run = a.out
    rj = json.load(open(os.path.join(run, "run.json"), encoding="utf-8"))
    say(f"make_purkinje_run.py {VERSION} beat: {run} ({rj['label']}, {rj['t_end_ms']:g} ms, network at "
        f"{rj['conductivity']['D']:.6f} mm2/ms)")
    pdir, fr = frames_of(run)
    if not fr:
        stop(f"no result frames in {run}: run {run}/run.sh first")
    t, X = ecg_leads(pdir)
    if t is None or t[-1] < rj["t_end_ms"] - 1e-6:
        stop(f"the ecglead files in {pdir} do not cover the run ({rj['t_end_ms']:g} ms): run it again")
    vt = scorer()
    t0 = min(float(v) for v in rj["starts"].values())
    pred = resolve_prediction(a, rj)
    scores = {"simulation": vt.score(t, X, t0)}
    names = {"simulation": "this simulation", pred["name"]: pred["short"], "R28_measured": "R28 (stand-in)"}
    refs = {}
    for c, (tv_, Xv_) in pred["ecg"].items():
        refs[c] = (tv_, Xv_)
        scores[c] = vt.score(tv_, Xv_, t0)
    if not refs:
        say(f"  ({pred['src']} not found: no comparison with the prediction and R28)")
    st["scores"] = scores
    say(f"\n1. ECG: the run log's rules and seven criteria (the code of virtual_test.py; t0 = {t0:g} ms, the first "
        f"stimulus)")
    cols = list(scores)
    table = {c: crit_cells(scores[c]) for c in cols}
    say(f"  {'criterion':30s}" + "".join(f"{names[c]:>30s}" for c in cols))
    for k, label in CRITERIA:
        say(f"  {label:30s}" + "".join(f"{table[c][k][0] + ('  pass' if table[c][k][1] else '  FAIL'):>30s}"
                                      for c in cols))
    say(f"  {'criteria met':30s}" + "".join(f"{str(scores[c].get('met', 0)) + ' of 7':>30s}" for c in cols))
    for c in cols:
        say(f"  {names[c]}: {vt.summary(scores[c])}")
    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        order = [["I", "V1"], ["II", "V2"], ["III", "V3"], ["aVR", "V4"], ["aVL", "V5"], ["aVF", "V6"]]
        fig, axes = plt.subplots(6, 2, figsize=(13, 11), sharex=True)
        for r_ in range(6):
            for c_ in range(2):
                k = LEADS.index(order[r_][c_])
                ax = axes[r_, c_]
                if "R28_measured" in refs:
                    ax.plot(refs["R28_measured"][0], refs["R28_measured"][1][:, k], color="#9a9a9a", lw=0.8,
                            label=names["R28_measured"])
                if pred["name"] in refs:
                    ax.plot(refs[pred["name"]][0], refs[pred["name"]][1][:, k], color="#1f6fb4", lw=0.9,
                            ls="--", label=names[pred["name"]] + " (prediction)")
                ax.plot(t, X[:, k], color="k", lw=0.9, label=names["simulation"])
                ax.axhline(0, lw=0.4, color="0.7")
                ax.set_ylabel(order[r_][c_], rotation=0, ha="right", va="center", fontweight="bold")
                ax.grid(True, lw=0.3, alpha=0.4)
                ax.margins(x=0)
        axes[0, 0].legend(fontsize=7, loc="upper right")
        axes[-1, 0].set_xlabel("Time (ms)")
        axes[-1, 1].set_xlabel("Time (ms)")
        met = {c: scores[c].get("met", 0) for c in cols}
        fig.suptitle(f"12-lead pseudo-ECG | {run} | {rj['label']}: {met['simulation']} of 7 criteria"
                     + (f" (prediction {met[pred['name']]} of 7" if pred["name"] in met else "")
                     + (f", R28 {met['R28_measured']} of 7)" if "R28_measured" in met else ")"), fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(run, "beat_ecg.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        say(f"  wrote {os.path.join(run, 'beat_ecg.png')}")
    except Exception as exc:                                             # the figure must not hide the result
        say(f"  figure not drawn: {exc}")
    if a.no_activation:
        return
    # activation map
    say("\n2. Activation (first up-crossing of -20 mV, linear between frames)")
    net = read_ug(os.path.join(run, "purkinje.vtu"))
    Xn = points(net)
    E = cells(net, 2)
    heart = read_ug(os.path.join(run, MESH))
    P = points(heart)
    T4 = cells(heart, 4)
    Nn = len(Xn)
    tt, times = activation(fr, np.vstack([Xn, P]), rj["dt"], a.threshold)
    ok_fr = times[-1] >= rj["t_end_ms"] - 1.5 * rj["frame_ms"] and np.diff(times).max() <= 1.5 * rj["frame_ms"]
    check("frames", ok_fr, f"{len(fr)} frames to {times[-1]:g} ms (frame every {rj['frame_ms']:g} ms)")
    tn, th = tt[:Nn], tt[Nn:]
    act = np.isfinite(th)
    q = lambda x: np.percentile(th[act], x)
    st["activation"] = dict(heart_nodes=int(len(th)), activated=int(act.sum()), first=float(th[act].min()),
                            t50=float(q(50)), t99=float(q(99)), last=float(th[act].max()),
                            network_activated=int(np.isfinite(tn).sum()), network_nodes=int(Nn))
    A = st["activation"]
    say(f"  heart: {A['activated']:,} of {A['heart_nodes']:,} nodes activated; first {A['first']:.1f} ms, half by "
        f"{A['t50']:.1f} ms, 99% by {A['t99']:.1f} ms, last {A['last']:.1f} ms (total activation "
        f"{A['last'] - A['first']:.1f} ms)")
    say(f"  network: {A['network_activated']:,} of {Nn:,} nodes activated")
    arrays = {"activation_ms": tt}
    if os.path.isfile(a.virtual_activation):
        gv = read_ug(a.virtual_activation)
        arr = gv.GetPointData().GetArray(a.virtual_case)
        if gv.GetNumberOfPoints() == len(P) and arr is not None:
            v = vtk_to_numpy(arr).astype(np.float64)
            v[v < 0] = np.nan                        # not activated in the prediction
            both = act & np.isfinite(v)
            d = th[both] - v[both]
            st["vs_virtual"] = dict(n=int(both.sum()), median=float(np.median(d)), p5=float(np.percentile(d, 5)),
                                    p95=float(np.percentile(d, 95)), virtual_last=float(np.nanmax(v)),
                                    virtual_t99=float(np.nanpercentile(v, 99)))
            W = st["vs_virtual"]
            say(f"  against {pred['label']}: simulation minus prediction median {W['median']:+.1f} ms "
                f"(5-95% {W['p5']:+.1f} to {W['p95']:+.1f}); the prediction's 99% by {W['virtual_t99']:.1f} ms, last "
                f"{W['virtual_last']:.1f} ms")
            arrays[pred["array_out"]] = np.r_[np.full(Nn, np.nan), v]
            arrays["difference_ms"] = np.r_[np.full(Nn, np.nan), th - v]
    combined_vtu(os.path.join(run, "beat_activation.vtu"), Xn, E, P, T4, arrays)
    say(f"  wrote {os.path.join(run, 'beat_activation.vtu')} (ParaView: colour by activation_ms; Mesh_ID 0 = network, "
        f"1 = heart) ({time.time() - t0_:.0f} s)")



def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write the two run folders")
    m.add_argument("--run", default="healthy_01_5pt/run_sept2", help="R28's run folder")
    m.add_argument("--xml", default="solver_healthy01_5pt_sept.xml")
    m.add_argument("--network", default=None, help=f"default {NON_MEMBER['network']}")
    m.add_argument("--face", default=None, help=f"default {NON_MEMBER['face']}")
    m.add_argument("--cell", default="healthy_01_5pt/run_full1/ttp_endocardium_parameters.xml")
    m.add_argument("--calibration", default=None, help=f"default {NON_MEMBER['calibration']}")
    m.add_argument("--value", choices=("network", "cable"), default="network",
                   help="network: v_eq 2 m/s (default, recommended in log.md section 13); cable: 2 m/s on a cable")
    m.add_argument("--out-test", default=None, help=f"default {NON_MEMBER['out_test']}")
    m.add_argument("--out", default=None, help=f"default {NON_MEMBER['out']}")
    m.add_argument("--t-end-test", type=float, default=40.0)
    m.add_argument("--frame-test", type=float, default=1.0)
    m.add_argument("--np", type=int, default=8)
    m.add_argument("--solver", default=SOLVER)
    m.add_argument("--force", action="store_true", help="rewrite folders that have results")
    m.add_argument("--search", default=None, help="search_network.py's JSON: run its best case (start times; checks "
                                                  "of the network and the calibration's speed)")
    m.add_argument("--member", default=None, help="E1:N or E2:N (N a seed, a range 3-10 or a list 3,5): members of an "
                                                  "ensemble (log.md section 23); folders in Purkinje/ensemble_E1 or E2")
    m.add_argument("--robust", default="Purkinje/robust/robust.json", help="--member: search_network.py's part robust")
    m.add_argument("--parallel", type=int, default=4, help="--member: members run at a time by run_members.sh")
    m.add_argument("--initial-states", default=None,
                   help="limit_cycle.py's JSON: the APD bands' TP06 files start from their cells' paced, stable states "
                        "(log.md section 23)")
    q = sub.add_parser("measure", help="check the coupling test")
    q.add_argument("--out-test", default=None, help=f"default {NON_MEMBER['out_test']}")
    q.add_argument("--out", default=None, help=f"default {NON_MEMBER['out']}")
    q.add_argument("--member", default=None, help="E1:N or E2:N: that member's folders")
    q.add_argument("--calibration-dir", default=None, help="the network-alone runs (default: the folder of the "
                                                           "run's calibration, run.json)")
    q.add_argument("--virtual-activation", default=None, help="the prediction's activation (default: the search's "
                                                              "best case for a run made with --search, else "
                                                              "Purkinje/virtual_test/activation.vtu)")
    q.add_argument("--virtual-case", default=None, help="its array (default: best_ms or seed01_cv2)")
    q.add_argument("--threshold", type=float, default=-20.0)
    q.add_argument("--capture-ms", type=float, default=15.0,
                   help="largest junction delay counted as capture, ms (default 15: the upper end of the physiological "
                        "orthodromic delay, 5-15 ms, Vergara et al. 2016)")
    q.add_argument("--margin", type=float, default=8.0, help="network nodes due this long before the end must be "
                                                             "activated (default 8 ms)")
    b = sub.add_parser("beat", help="score the full beat: ECG against the seven criteria, the virtual test and R28; "
                                    "activation map")
    b.add_argument("--out", default=None, help=f"default {NON_MEMBER['out']}")
    b.add_argument("--member", default=None, help="E1:N or E2:N: that member's folder")
    b.add_argument("--virtual-ecg", default=None, help="the virtual test's ECGs with R28's (default "
                                                       "Purkinje/virtual_test/virtual_ecg.npz)")
    b.add_argument("--virtual-activation", default=None, help="as for measure")
    b.add_argument("--virtual-case", default=None, help="as for measure")
    b.add_argument("--threshold", type=float, default=-20.0)
    b.add_argument("--no-activation", action="store_true", help="ECG only (skips reading the frames)")
    a = ap.parse_args()
    keys = [k for k in ("network", "face", "calibration", "out_test", "out") if hasattr(a, k)]
    a.member_e = a.member_seed = None
    if a.member:
        e, seeds = parse_member(a.member)
        if a.cmd != "make" and len(seeds) != 1:
            stop(f"--member {a.member}: one seed for {a.cmd}")
        if a.cmd == "make" and a.search:
            stop("--member and --search: one or the other")
        given = {k: getattr(a, k) for k in keys}
        if len(seeds) > 1 and any(given[k] for k in keys if k != "face"):
            stop("--member with several seeds: the network, calibration and folders follow each member")
        for s in seeds:
            if len(seeds) > 1:
                say(f"\n{'=' * 40} member {e} seed {s}")
            a.member_e, a.member_seed = e, s
            for k, v in member_paths(e, s, getattr(a, "robust", "Purkinje/robust/robust.json")).items():
                if k in keys:
                    setattr(a, k, given[k] or v)
            if a.cmd == "make":
                LINES.clear()
                cmd_make(a)
        if a.cmd == "make":
            write_member_script(a, e, seeds)
            return
    else:
        for k in keys:
            if getattr(a, k) is None:
                setattr(a, k, NON_MEMBER[k])
    if a.cmd == "make":
        cmd_make(a)
        return
    if a.cmd == "beat":
        st = {}
        try:
            cmd_beat(a, st)
        finally:
            if os.path.isdir(a.out):
                rec = dict(script=f"make_purkinje_run.py {VERSION}", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                           software=dict(python=platform.python_version(), numpy=np.__version__,
                                         scipy=scipy.__version__, vtk=vtk.vtkVersion.GetVTKVersion()),
                           settings=dict(threshold_mV=a.threshold, virtual_ecg=a.virtual_ecg,
                                         virtual_activation=a.virtual_activation, virtual_case=a.virtual_case),
                           result=st, failed=FAILED)
                with open(os.path.join(a.out, "beat.json"), "w", encoding="utf-8") as fh:
                    json.dump(jsonable(rec), fh, indent=1)
                with open(os.path.join(a.out, "beat_report.txt"), "w", encoding="utf-8") as fh:
                    fh.write("\n".join(LINES) + "\n")
                print(f"wrote beat_report.txt and beat.json in {a.out}")
        return
    st = {}
    try:
        cmd_measure(a, st)
    finally:
        if os.path.isdir(a.out_test):
            rec = dict(script=f"make_purkinje_run.py {VERSION}", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                       software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                     vtk=vtk.vtkVersion.GetVTKVersion()),
                       settings=dict(threshold_mV=a.threshold, capture_ms=a.capture_ms, margin_ms=a.margin,
                                     virtual=a.virtual_activation, virtual_case=a.virtual_case),
                       result=st, failed=FAILED)
            with open(os.path.join(a.out_test, "coupling.json"), "w", encoding="utf-8") as fh:
                json.dump(jsonable(rec), fh, indent=1)
            with open(os.path.join(a.out_test, "coupling_report.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(LINES) + "\n")
            print(f"wrote coupling_report.txt and coupling.json in {a.out_test}")


if __name__ == "__main__":
    main()
