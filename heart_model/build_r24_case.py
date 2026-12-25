#!/usr/bin/env python3
"""
build_r24_case.py -- R24's set-up (healthy case 01, healthy_01_5pt/run_sept1) built for another heart of the Rodero
                     et al. 2021 healthy cohort with the same scripts, options and calibrated values, so that its ECG
                     shows whether the pipeline holds on a heart it was not tuned on.

Taken over from the reference case (--ref, default healthy_01_5pt), unchanged
  run settings, time step, myocardial conductivities        run_full1/solver_<ref>.xml (R19; the template of R20-R24)
  fast-layer conductivity and its time-step note, length    run_fast2/solver_<ref>_fast.xml (R21)
  and frame interval of the beat; the three TP06 files      run_fast2/
  APD against G_Ks                                          slab_apd/apd_calibration.json (R22)
  layer speed against conductivity, and its slab run        slab_layer/layer_cv_report.txt, slab_layer/check_x
  septal-layer speed, site start times, selection options   run_sept1/septal_layer.json (R24)
  These are effective values for the reference mesh's element size and the 0.1 ms time step. Step 6 checks that the
  new mesh has the same element size; if it has not, the calibrations must be made again on it (README sections 6,
  8, 9) and this script does not apply.

Steps (from SimVascular_project_files; the build stops at the first failed check)
   1  build_ventricles.py           zenodo_4590294/NN.vtk -> healthy_NN_5pt/ventricles.vtu
   2  make_cell_layers.py           ventricles_layers.vtu (endo / mid / epi, the septum)
   3  make_standard_electrodes.py   electrodes_standard/
   4  place_stimuli_5pt.py          healthyNN_5pt.vtu: the five MedalCare-XL sites; run_full1's XML as the template
   5  render_5pt.py, verify_case.py the site figure; an independent check of steps 1-4 (verify_report.txt)
   6  element size                  mean edge within 2% and mean tetrahedron volume within 6% of the reference mesh's
   7  make_fast_layer.py            healthyNN_5pt_fast.vtu: the fast endocardial layer
   8  run_fast1                     R21's set-up on this heart: the heart XML with the layer, written by
                                    measure_layer_cv.py's writer (unchanged) at the reference's layer conductivity,
                                    so no slab runs; it must equal the reference's run_fast2 XML in every element but
                                    the mesh name
   9  make_apd_gradient.py          run_apd1: R22's set-up (APD bands, the reference's calibration)
  10  make_septal_layer.py          run_sept1: R24's set-up (the reference's septal speed and start times)
  11  comparison                    run_sept1 against the reference's run_sept1: every setting equal but the mesh
                                    name, the band domains and their TP06 files; volumes side by side
Every step's own checks apply. One exception can be allowed: --accept-layer-coverage lets step 7 go on when its only
failed check is the coverage of the endocardium by the layer and the coverage is at least 99% (README section 12).

Writes, besides each step's own files: <outdir>/build_r24_report.txt and build_r24.json (a resumed build adds to
them); copies the reference run_sept1's plot_12lead_2.py into the new run_sept1.
Then the run, from inside <outdir>/run_sept1: mpiexec -n 8 <solver> solver_healthyNN_5pt_sept.xml

Usage (from SimVascular_project_files)
  python output/pipeline/build_r24_case.py --case 02 --accept-layer-coverage
  python output/pipeline/build_r24_case.py --case 02 --from-step 7 --accept-layer-coverage   (resume)
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LINES = []
STATE = {"steps": {}, "accepted": []}
COVERAGE_FLOOR = 99.0
EDGE_TOL, VOL_TOL = 0.02, 0.06


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def write_report(outdir):
    """The report and the JSON start afresh on a build from step 1; a resumed build (--from-step) adds to them."""
    if not (outdir and os.path.isdir(outdir)):
        return
    resumed = STATE.get("from_step", 1) > 1
    rep, js = os.path.join(outdir, "build_r24_report.txt"), os.path.join(outdir, "build_r24.json")
    with open(rep, "a" if resumed and os.path.isfile(rep) else "w", encoding="utf-8") as fh:
        if resumed and fh.tell() > 0:
            fh.write("\n" + "#" * 100 + "\n")
        fh.write("\n".join(LINES) + "\n")
    runs = {}
    if resumed and os.path.isfile(js):
        try:
            runs = json.load(open(js, encoding="utf-8"))
        except ValueError:
            runs = {}
    runs[STATE.get("started", "?")] = STATE
    with open(js, "w", encoding="utf-8") as fh:
        json.dump(runs, fh, indent=1, default=str)


def stop(msg, outdir=None):
    say(f"\nSTOPPED: {msg}")
    write_report(outdir)
    sys.exit(1)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def xml_root(path):
    return ET.fromstring(strip_comments(open(path, encoding="utf-8").read()).encode("utf-8"))


def canon(el):
    """An element as a list of (tag, text, sorted attributes) over its subtree."""
    return [(e.tag, (e.text or "").strip(), sorted(e.attrib.items())) for e in el.iter()]


def domains(root):
    return {int(d.get("id")): d for d in root.find("Add_equation").findall("Domain")}


def mesh_name(root):
    return root.find("Add_mesh").findtext("Mesh_file_path").strip()


def fnum(el, tag):
    return float(el.findtext(tag))


def step_header(k, title):
    say(f"\n{'=' * 100}\nStep {k}: {title}\n{'=' * 100}")


# ---------------------------------------------------------------------------------------------- the reference
def read_reference(a):
    ref = a.ref
    full_dir, fast_dir, sept_dir = (os.path.join(ref, d) for d in (a.ref_full, a.ref_fast, a.ref_sept))
    for d in (ref, full_dir, fast_dir, sept_dir):
        if not os.path.isdir(d):
            stop(f"reference folder {d} not found")
    xmls = [f for f in sorted(os.listdir(full_dir)) if f.startswith("solver_") and f.endswith(".xml")]
    if len(xmls) != 1:
        stop(f"{full_dir}: expected one solver_*.xml, found {xmls}")
    r = {"full_xml": os.path.join(full_dir, xmls[0])}
    full = xml_root(r["full_xml"])
    r["name"] = os.path.splitext(mesh_name(full))[0]
    r["full_mesh"] = os.path.join(full_dir, mesh_name(full))
    g = full.find("GeneralSimulationParameters")
    r["dt_text"], r["steps_text"] = g.findtext("Time_step_size").strip(), g.findtext("Number_of_time_steps").strip()
    conds = {(d.findtext("Isotropic_conductivity").strip(), d.findtext("Anisotropic_conductivity").strip())
             for d in domains(full).values()}
    if len(conds) != 1:
        stop(f"{r['full_xml']}: expected one conductivity in every domain (the 5-point template), found {sorted(conds)}")
    r["iso_text"], r["aniso_text"] = next(iter(conds))
    r["fast_xml"] = os.path.join(fast_dir, f"solver_{r['name']}_fast.xml")
    r["sept_json"] = os.path.join(sept_dir, "septal_layer.json")
    r["apd_cal"] = os.path.join(ref, "slab_apd", "apd_calibration.json")
    r["layer_cal"] = os.path.join(ref, "slab_layer", "layer_cv_report.txt")
    r["layer_slab"] = os.path.join(ref, "slab_layer", "check_x")
    for k in ("full_mesh", "fast_xml", "sept_json", "apd_cal", "layer_cal"):
        if not os.path.isfile(r[k]):
            stop(f"reference file {r[k]} not found")
    if not os.path.isdir(r["layer_slab"]):
        stop(f"reference slab run {r['layer_slab']} not found")
    fast_raw = open(r["fast_xml"], encoding="utf-8").read()
    fast = xml_root(r["fast_xml"])
    fd = domains(fast)
    if 12 not in fd or 13 not in fd:
        stop(f"{r['fast_xml']}: no layer domains 12 and 13")
    lay = {(fd[i].findtext("Isotropic_conductivity").strip(), fnum(fd[i], "Anisotropic_conductivity")) for i in (12, 13)}
    if len(lay) != 1 or next(iter(lay))[1] != 0.0:
        stop(f"{r['fast_xml']}: layer domains 12 and 13 differ or are not isotropic: {sorted(lay)}")
    r["layer_D"] = float(next(iter(lay))[0])
    gf = fast.find("GeneralSimulationParameters")
    dt_f = fnum(gf, "Time_step_size")
    r["fast_dt"] = dt_f
    r["t_end"] = round(int(gf.findtext("Number_of_time_steps")) * dt_f, 9)
    r["frame_ms"] = round(int(gf.findtext("Increment_in_saving_VTK_files")) * dt_f, 9)
    m = re.search(r"Layer conductivity calibrated and checked at[^\n]*", fast_raw)
    r["dt_note"] = m.group(0).strip() if m else ""
    r["tp06"] = sorted({d.findtext("Include_xml").strip() for d in fd.values()})
    for f in r["tp06"]:
        if not os.path.isfile(os.path.join(fast_dir, f)):
            stop(f"{os.path.join(fast_dir, f)} not found (named by {r['fast_xml']})")
    r["fast_dir"] = fast_dir
    sj = json.load(open(r["sept_json"], encoding="utf-8"))
    if sj.get("failed"):
        stop(f"{r['sept_json']}: the reference's septal layer has failed checks {sj['failed']}")
    r["sept"] = sj
    r["sept_xml"] = os.path.join(sept_dir, sj["xml"])
    r["sept_dir"] = sept_dir
    if not os.path.isfile(r["sept_xml"]):
        stop(f"{r['sept_xml']} not found")
    r["target"] = float(sj.get("calibration_target", 2.0))
    return r


# ---------------------------------------------------------------------------------------------- running a script
def run_script(step, script, args, accept=None):
    """Runs output/pipeline/<script> with args, shows and keeps its output; stops on a non-zero exit or a [FAIL]
    line unless accept(output_lines, exit_code) returns a note."""
    path = os.path.join(HERE, script)
    shown = " ".join(["python", os.path.relpath(path)] + [shlex.quote(str(x)) for x in args])
    say(f"\n$ {shown}")
    t0 = time.time()
    p = subprocess.Popen([sys.executable, path] + [str(x) for x in args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in p.stdout:
        line = line.rstrip("\n")
        out.append(line)
        print("  | " + line, flush=True)
    code = p.wait()
    fails = [ln.strip() for ln in out if re.match(r"\s*\[FAIL\]", ln)]
    npass = sum(1 for ln in out if re.match(r"\s*\[PASS\]", ln))
    nwarn = sum(1 for ln in out if re.match(r"\s*\[WARN\]", ln))
    dt = time.time() - t0
    rec = {"command": shown, "exit": code, "passed": npass, "warnings": nwarn, "failed": fails, "seconds": round(dt, 1)}
    STATE["steps"].setdefault(str(step), []).append(rec)
    if code == 0 and not fails:
        say(f"  -> {script}: done in {dt:.0f} s, {npass} checks passed" + (f", {nwarn} warnings (reported only)"
                                                                            if nwarn else "") + ", none failed")
        return out
    note = accept(out, code) if accept else None
    if note:
        say(f"  -> {script}: {len(fails)} failed check(s), ALLOWED: {note}")
        STATE["accepted"].append({"step": step, "script": script, "failed": fails, "note": note})
        return out
    say(f"  -> {script}: exit code {code}; failed checks: " + ("; ".join(fails) if fails else "none listed"))
    return None


# ---------------------------------------------------------------------------------------------- step 6
def element_size(a, ref):
    from make_slab import mesh_stats, read_vtu
    from vtk.util.numpy_support import vtk_to_numpy

    def stats(p):
        g = read_vtu(p)
        P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
        T = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
        return mesh_stats(P, T)
    new_mesh = os.path.join(a.outdir, a.name + ".vtu")
    s0, s1 = stats(ref["full_mesh"]), stats(new_mesh)
    say(f"  make_slab.py's mesh statistics (the ones the slab calibrations matched), reference {ref['full_mesh']}, "
        f"this case {new_mesh}:")
    say(f"  {'':24s} {'reference':>12s} {'this case':>12s} {'difference':>11s}")
    for lab, k, f in (("nodes", "nodes", "{:,.0f}"), ("tetrahedra", "tets", "{:,.0f}"),
                      ("myocardium, mL", "total", "{:.1f}"), ("mean edge, mm", "edge", "{:.4f}"),
                      ("edge sd, mm", "edge_sd", "{:.4f}"), ("edge 1st pct, mm", "e1", "{:.4f}"),
                      ("edge 99th pct, mm", "e99", "{:.4f}"), ("mean tet volume, mm3", "vol", "{:.4f}"),
                      ("nodes per mm3", "dens", "{:.4f}"), ("dihedral 1st pct, deg", "d1", "{:.1f}"),
                      ("dihedral 99th pct, deg", "d99", "{:.1f}")):
        v0, v1 = s0[k], s1[k]
        if k == "total":
            v0, v1 = v0 / 1000, v1 / 1000
        say(f"  {lab:24s} {f.format(v0):>12s} {f.format(v1):>12s} {100 * (v1 / v0 - 1):+10.2f}%")
    e = s1["edge"] / s0["edge"] - 1
    v = s1["vol"] / s0["vol"] - 1
    ok = abs(e) <= EDGE_TOL and abs(v) <= VOL_TOL
    say(f"  [{'PASS' if ok else 'FAIL'}] element size as the reference's: mean edge {100 * e:+.2f}% (limit "
        f"{100 * EDGE_TOL:g}%), mean tetrahedron volume {100 * v:+.2f}% (limit {100 * VOL_TOL:g}%)")
    say("  (nodes per mm3 also depends on the heart's size: the larger the heart, the fewer surface nodes per mL)")
    STATE["element_size"] = {"reference": {k: float(x) for k, x in s0.items()}, "case": {k: float(x) for k, x in s1.items()},
                             "edge_diff": e, "vol_diff": v, "ok": ok}
    if not ok:
        stop("the element size differs from the reference's: its calibrations (muscle, layer, APD) do not apply "
             "to this mesh. Calibrate on this mesh instead (README sections 6, 8, 9).", a.outdir)


# ---------------------------------------------------------------------------------------------- step 7 exception
def coverage_acceptance(a):
    def accept(out, code):
        fails = [ln.strip() for ln in out if re.match(r"\s*\[FAIL\]", ln)]
        if not fails or not all(f.startswith("[FAIL] coverage:") for f in fails):
            return None
        if not a.accept_layer_coverage:
            say("  The only failed check is the layer's coverage of the endocardium. README section 12 says when to "
                "let the build go on with --accept-layer-coverage (resume with --from-step 7).")
            return None
        if not any(ln.strip() == "FAILED checks: coverage" for ln in out):
            return None
        m = re.search(r"coverage: ([\d.]+)% of the endocardial", fails[0])
        if not m or float(m.group(1)) < COVERAGE_FLOOR:
            say(f"  coverage {m.group(1) if m else '?'}% is below {COVERAGE_FLOOR:g}%: not allowed even with "
                f"--accept-layer-coverage")
            return None
        for f in (a.name + "_fast.vtu", a.name + "_fast_diag.vtu"):
            if not os.path.isfile(os.path.join(a.outdir, f)):
                return None
        return (f"--accept-layer-coverage: {m.group(1)}% of the endocardial nodes in the layer's z range lie in "
                f"layer cells (check: 99.5%, allowed down to {COVERAGE_FLOOR:g}%); see its report for where the rest are")
    return accept


# ---------------------------------------------------------------------------------------------- step 8
def make_fast_run(a, ref):
    import measure_layer_cv as mlc
    out_dir = os.path.join(a.outdir, "run_fast1")
    xml_out = os.path.join(out_dir, f"solver_{a.name}_fast.xml")
    tmpl = os.path.join(a.outdir, f"solver_{a.name}.xml")
    mesh = os.path.join(a.outdir, f"{a.name}_fast.vtu")
    for p in (tmpl, mesh):
        if not os.path.isfile(p):
            stop(f"{p} not found (steps 4 and 7 make it)", a.outdir)
    note = ref["dt_note"]
    note += ("\n     " if note else "") + (f"Layer conductivity taken over from {ref['fast_xml']} "
                                          f"(build_r24_case.py): this mesh has the same element size.")
    hx = types.SimpleNamespace(heart_template=tmpl, t_end=ref["t_end"], frame_ms=ref["frame_ms"],
                               fast_mesh=f"{a.name}_fast.vtu", target=ref["target"])
    os.makedirs(out_dir, exist_ok=True)
    say(f"  measure_layer_cv.write_heart_xml: template {tmpl}, layer {ref['layer_D']:.6f} mm2/ms, dt {ref['fast_dt']:g} "
        f"ms, {ref['t_end']:g} ms, a frame every {ref['frame_ms']:g} ms (all from {ref['fast_xml']})")
    try:
        mlc.write_heart_xml(hx, ref["layer_D"], xml_out, ref["fast_dt"], note)
    except SystemExit:
        stop("measure_layer_cv.py's writer refused the fast XML (its message is above)", a.outdir)
    raw = open(xml_out, encoding="utf-8").read()
    old = f"Mesh: {a.name}.vtu (place_stimuli_5pt.py;"
    if old in raw:                                       # the header line, as the reference's run_fast2 has it
        new_raw = raw.replace(old, f"Mesh: {a.name}_fast.vtu (make_fast_layer.py, from place_stimuli_5pt.py's "
                                   f"{a.name}.vtu;", 1)
        if strip_comments(new_raw) != strip_comments(raw):
            stop("the header edit of the fast XML touched more than its comment", a.outdir)
        with open(xml_out, "w", encoding="utf-8") as fh:
            fh.write(new_raw)
    shutil.copyfile(mesh, os.path.join(out_dir, os.path.basename(mesh)))
    for f in ref["tp06"]:
        shutil.copyfile(os.path.join(ref["fast_dir"], f), os.path.join(out_dir, f))
    for f in ("x_coords.dat", "y_coords.dat", "z_coords.dat"):
        shutil.copyfile(os.path.join(a.outdir, "electrodes_standard", f), os.path.join(out_dir, f))
    # the XML must be the reference's run_fast2 XML but for the mesh name
    rr, nr = xml_root(ref["fast_xml"]), xml_root(xml_out)
    for root, nm in ((rr, f"{ref['name']}_fast.vtu"), (nr, f"{a.name}_fast.vtu")):
        for t in ("Mesh_file_path", "Fiber_direction_file_path", "Domain_file_path"):
            el = root.find("Add_mesh").find(t)
            if el.text.strip() != nm:
                stop(f"{t} of a fast XML is {el.text.strip()}, expected {nm}", a.outdir)
            el.text = " MESH "
    c0, c1 = canon(rr), canon(nr)
    diffs = [(x, y) for x, y in zip(c0, c1) if x != y]
    ok = len(c0) == len(c1) and not diffs
    say(f"  [{'PASS' if ok else 'FAIL'}] run_fast1's XML = {ref['fast_xml']} in every element but the mesh name: "
        f"{len(c1)} elements" + ("" if ok else f"; {len(diffs)} differ, first {diffs[:3]}"))
    tp_ok = all(md5(os.path.join(out_dir, f)) == md5(os.path.join(ref["fast_dir"], f)) for f in ref["tp06"])
    el_ok = all(md5(os.path.join(out_dir, f)) == md5(os.path.join(a.outdir, "electrodes_standard", f))
                for f in ("x_coords.dat", "y_coords.dat", "z_coords.dat"))
    me_ok = md5(os.path.join(out_dir, os.path.basename(mesh))) == md5(mesh)
    say(f"  [{'PASS' if tp_ok else 'FAIL'}] TP06 files = the reference's, byte for byte: {', '.join(ref['tp06'])}")
    say(f"  [{'PASS' if el_ok else 'FAIL'}] electrode files = this case's electrodes_standard, byte for byte")
    say(f"  [{'PASS' if me_ok else 'FAIL'}] mesh = {mesh}, byte for byte")
    STATE["run_fast1"] = {"xml": xml_out, "layer_D": ref["layer_D"], "t_end": ref["t_end"], "frame_ms": ref["frame_ms"],
                          "same_as_reference": ok}
    if not (ok and tp_ok and el_ok and me_ok):
        stop("run_fast1 is not R21's set-up on this mesh", a.outdir)
    say(f"  wrote {out_dir}: {os.path.basename(xml_out)}, {os.path.basename(mesh)}, {len(ref['tp06'])} TP06 files, "
        f"x/y/z_coords.dat")


# ---------------------------------------------------------------------------------------------- step 11
def classify(root):
    out = {"stim": {}, "muscle": {}, "layer": {}}
    for i, d in domains(root).items():
        if d.find("Stimulus") is not None:
            out["stim"][i] = d
        elif fnum(d, "Anisotropic_conductivity") == 0.0:
            out["layer"][i] = d
        else:
            out["muscle"][i] = d
    return out


def volumes(mesh_path, cls):
    from make_fast_layer import read_vtu, tets_of
    from vtk.util.numpy_support import vtk_to_numpy
    g = read_vtu(mesh_path)
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    T = tets_of(g)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    X = P[T]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
    by = np.bincount(dom, weights=vol)
    get = lambda ids: float(sum(by[i] for i in ids if i < len(by))) / 1000.0
    lay_D = {i: fnum(d, "Isotropic_conductivity") for i, d in cls["layer"].items()}
    out = {"nodes": len(P), "tets": len(T), "total_mL": float(vol.sum()) / 1000.0,
           "muscle_mL": get(cls["muscle"]), "blocks_mm3": get(cls["stim"]) * 1000.0,
           "domains": sorted(int(x) for x in np.unique(dom))}
    for D in sorted(set(lay_D.values()), reverse=True):
        out[f"layer_{D:.6f}_mL"] = get([i for i, v in lay_D.items() if v == D])
    return out


def compare(a, ref):
    run = os.path.join(a.outdir, "run_sept1")
    if not os.path.isfile(os.path.join(run, "septal_layer.json")):
        stop(f"{run}/septal_layer.json not found (step 10 makes it)", a.outdir)
    nj = json.load(open(os.path.join(run, "septal_layer.json"), encoding="utf-8"))
    new_xml = os.path.join(run, nj["xml"])
    rr, nr = xml_root(ref["sept_xml"]), xml_root(new_xml)
    res = []

    def chk(name, ok, detail):
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        res.append((name, bool(ok)))
    chk("general settings equal", canon(rr.find("GeneralSimulationParameters")) ==
        canon(nr.find("GeneralSimulationParameters")), "GeneralSimulationParameters")
    paths = [nr.find("Add_mesh").findtext(t).strip() for t in ("Mesh_file_path", "Fiber_direction_file_path",
                                                              "Domain_file_path")]
    chk("mesh paths name this case's mesh", set(paths) == {nj["mesh"]}, ", ".join(sorted(set(paths))))
    top = lambda r: [canon(c) for c in r if c.tag not in ("GeneralSimulationParameters", "Add_mesh", "Add_equation")]
    eqs = lambda r: [canon(c) for c in r.find("Add_equation") if c.tag != "Domain"]
    chk("equation settings, output, linear solver and ECG leads equal",
        eqs(rr) == eqs(nr) and rr.find("Add_equation").attrib == nr.find("Add_equation").attrib and top(rr) == top(nr),
        f"{len(eqs(nr))} elements of Add_equation besides the domains")
    cr, cn = classify(rr), classify(nr)
    same_stim = sorted(cr["stim"]) == sorted(cn["stim"])
    detail = []
    for i in sorted(cn["stim"]):
        if i not in cr["stim"]:
            same_stim = False
            continue
        d0, d1 = cr["stim"][i], cn["stim"][i]
        eq_ = (canon(d0.find("Stimulus")) == canon(d1.find("Stimulus")) and
               all(d0.findtext(t).strip() == d1.findtext(t).strip() for t in
                   ("Electrophysiology_model", "Isotropic_conductivity", "Anisotropic_conductivity", "ODE_solver")))
        same_stim &= eq_
        detail.append(f"{i}: {d1.find('Stimulus').findtext('Start_time').strip()} ms")
    chk("stimulus domains equal (stimulus, model, conductivity, ODE solver; the band file may differ)", same_stim,
        ", ".join(detail))
    mus = lambda c: sorted({(d.findtext("Isotropic_conductivity").strip(), d.findtext("Anisotropic_conductivity").strip())
                            for d in c["muscle"].values()})
    lay = lambda c: sorted({d.findtext("Isotropic_conductivity").strip() for d in c["layer"].values()})
    chk("myocardium conductivity equal", mus(cr) == mus(cn), f"{mus(cn)}")
    chk("layer conductivities equal (isotropic)", lay(cr) == lay(cn), f"{lay(cn)} mm2/ms")
    mo = lambda c: sorted({(d.findtext("Electrophysiology_model").strip(), d.findtext("ODE_solver").strip())
                           for k in c for d in c[k].values()})
    chk("cell model and ODE solver equal in every domain", mo(cr) == mo(cn), f"{mo(cn)}")
    # TP06 files: every Include_xml next to the XML; band files = the reference base file but G_Ks
    base = os.path.join(ref["fast_dir"], json.load(open(ref["apd_cal"], encoding="utf-8"))["base_file"])
    b0 = canon(xml_root(base))
    incs = sorted({d.findtext("Include_xml").strip() for d in domains(nr).values()})
    missing = [f for f in incs if not os.path.isfile(os.path.join(run, f))]
    gks, bad = [], []
    for f in incs:
        if f in missing:
            continue
        c1 = canon(xml_root(os.path.join(run, f)))
        dif = [(x, y) for x, y in zip(b0, c1) if x != y]
        if len(c1) != len(b0) or any(x[0] != "G_Ks" for x, _ in dif):
            bad.append(f)
        gk = [float(y[1]) for x, y in dif if x[0] == "G_Ks"]
        gks.append(gk[0] if gk else float(dict((t, v) for t, v, _ in b0)["G_Ks"]))
    chk("every TP06 file named by the XML is in run_sept1", not missing, f"{len(incs)} files" +
        (f"; missing {missing}" if missing else ""))
    chk("each TP06 file = the reference's base file but G_Ks", gks and not bad,
        (f"G_Ks {min(gks):g}-{max(gks):g}" if gks else "no file read") + (f"; other changes in {bad}" if bad else ""))
    el_ok = all(md5(os.path.join(run, f)) == md5(os.path.join(a.outdir, "electrodes_standard", f))
                for f in ("x_coords.dat", "y_coords.dat", "z_coords.dat"))
    chk("electrodes = this case's electrodes_standard", el_ok, "x/y/z_coords.dat, byte for byte")
    rj = ref["sept"]
    keys = ("speed", "conductivity", "start_times", "lv_layer", "min_share", "tolerance", "calibration_target")
    diff = [k for k in keys if rj.get(k) != nj.get(k)]
    chk("septal layer: speed, conductivity, start times and options equal", not diff,
        f"{nj['speed']:g} m/s, {nj['conductivity']:.6f} mm2/ms, starts {nj['start_times']}" +
        (f"; differ: {diff}" if diff else ""))
    sc_new, sc_ref = os.path.join(run, "slab_check"), os.path.join(ref["sept_dir"], "slab_check")
    same_slab = all(os.path.isfile(os.path.join(sc_new, f)) and os.path.isfile(os.path.join(sc_ref, f)) and
                    md5(os.path.join(sc_new, f)) == md5(os.path.join(sc_ref, f))
                    for f in ("slab.vtu", "solver_slab.xml", "ttp_endocardium_parameters.xml"))
    say(f"  slab check: {'the same files as' if same_slab else 'NOT the same as'} the reference's "
        f"{sc_ref} (slab.vtu, solver_slab.xml, TP06 file)")
    ref_result = ""
    rep = os.path.join(sc_ref, "slab_check_report.txt")
    if same_slab and os.path.isfile(rep):
        txt = open(rep, encoding="utf-8").read()
        m = re.search(r"layer speed ([\d.]+ m/s \([+-][\d.]+%)", txt)
        if m and "PASS" in txt:
            ref_result = f"the reference's passed: {m.group(1)})"
            say(f"  ({ref_result})")
    # volumes side by side
    v0 = volumes(os.path.join(ref["sept_dir"], ref["sept"]["mesh"]), cr)
    v1 = volumes(os.path.join(run, nj["mesh"]), cn)
    say(f"\n  {'':38s} {'reference':>14s} {'this case':>14s}")
    rows = [("nodes", "nodes", "{:,}"), ("tetrahedra", "tets", "{:,}"), ("ventricles, mL", "total_mL", "{:.1f}"),
            ("myocardium (APD bands), mL", "muscle_mL", "{:.1f}")]
    for k in sorted(set(v0) | set(v1)):
        if k.startswith("layer_"):
            rows.append((f"layer at {k.split('_')[1]} mm2/ms, mL", k, "{:.1f}"))
    rows += [("stimulus blocks, mm3", "blocks_mm3", "{:.1f}")]
    for lab, k, f in rows:
        say(f"  {lab:38s} {f.format(v0.get(k, 0)):>14s} {f.format(v1.get(k, 0)):>14s}")
    say(f"  {'APD bands (myocardium domains)':38s} {len(cr['muscle']):>14d} {len(cn['muscle']):>14d}")
    say(f"  {'domains used (at most 30)':38s} {len(v0['domains']):>14d} {len(v1['domains']):>14d}")
    STATE["comparison"] = {"checks": res, "reference": v0, "case": v1, "slab_check_same": same_slab,
                           "slab_check_reference": ref_result, "run": run, "xml": new_xml}
    if not all(ok for _, ok in res):
        stop("run_sept1 differs from the reference's set-up beyond the geometry", a.outdir)
    return run, nj, same_slab, ref_result


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--case", required=True, help="case number of the Rodero et al. 2021 cohort, e.g. 02")
    ap.add_argument("--source", help="the case's .vtk (default zenodo_4590294/NN.vtk)")
    ap.add_argument("--outdir", help="case folder (default healthy_NN_5pt)")
    ap.add_argument("--name", help="mesh and XML stem (default healthyNN_5pt)")
    ap.add_argument("--ref", default="healthy_01_5pt", help="reference case folder (default healthy_01_5pt)")
    ap.add_argument("--ref-full", default="run_full1", help="reference run folder of the 5-point template")
    ap.add_argument("--ref-fast", default="run_fast2", help="reference run folder of R21 (fast layer)")
    ap.add_argument("--ref-sept", default="run_sept1", help="reference run folder of R24 (septal layer)")
    ap.add_argument("--accept-layer-coverage", action="store_true",
                    help=f"go on when step 7's only failed check is the layer's coverage of the endocardium and the "
                         f"coverage is at least {COVERAGE_FLOOR:g}%% (README section 12)")
    ap.add_argument("--from-step", type=int, default=1, help="start at this step (1-11); earlier outputs must exist")
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics")
    ap.add_argument("--np", type=int, default=8, help="processes in the printed run command (default 8)")
    a = ap.parse_args()
    if not re.fullmatch(r"\d{1,2}", a.case):
        sys.exit("--case takes the cohort's case number, e.g. 02")
    nn = f"{int(a.case):02d}"
    a.source = a.source or os.path.join("zenodo_4590294", f"{nn}.vtk")
    a.outdir = a.outdir or f"healthy_{nn}_5pt"
    a.name = a.name or f"healthy{nn}_5pt"
    if not 1 <= a.from_step <= 11:
        sys.exit("--from-step takes 1 to 11")
    if os.path.abspath(a.outdir) == os.path.abspath(a.ref):
        sys.exit("--outdir is the reference folder: give a new case folder")
    t_start = time.time()
    say(f"build_r24_case.py: R24's set-up for case {nn}")
    say(f"  source {a.source} | case folder {a.outdir} | names {a.name}* | reference {a.ref} "
        f"({a.ref_full}, {a.ref_fast}, {a.ref_sept}) | from step {a.from_step}"
        + (" | --accept-layer-coverage" if a.accept_layer_coverage else ""))
    STATE.update(case=nn, source=a.source, outdir=a.outdir, name=a.name, ref=a.ref, from_step=a.from_step,
                 accept_layer_coverage=a.accept_layer_coverage, started=time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- before anything runs
    ref = read_reference(a)
    say(f"\nFrom the reference ({a.ref}):")
    say(f"  {ref['full_xml']}: myocardium isotropic {ref['iso_text']}, anisotropic {ref['aniso_text']} mm2/ms; "
        f"dt {ref['dt_text']} ms x {ref['steps_text']} steps")
    say(f"  {ref['fast_xml']}: layer {ref['layer_D']:.6f} mm2/ms (isotropic), dt {ref['fast_dt']:g} ms, {ref['t_end']:g} ms, "
        f"a frame every {ref['frame_ms']:g} ms; TP06 files {', '.join(ref['tp06'])}")
    say(f"  {ref['apd_cal']}; {ref['layer_cal']} with {ref['layer_slab']}")
    sj = ref["sept"]
    say(f"  {ref['sept_json']}: septal layer {sj['speed']:g} m/s ({sj['conductivity']:.6f} mm2/ms), new start times "
        f"{sj['start']}, all start times {sj['start_times']}")
    STATE["reference"] = {k: v for k, v in ref.items() if k != "sept"}
    STATE["reference"]["sept_settings"] = {k: sj.get(k) for k in ("speed", "conductivity", "start", "start_times",
                                                                  "min_share", "lv_layer", "tolerance")}
    if a.from_step <= 1 and not os.path.isfile(a.source):
        stop(f"{a.source} not found")
    for k, d in ((8, "run_fast1"), (9, "run_apd1"), (10, "run_sept1")):
        p = os.path.join(a.outdir, d)
        if a.from_step <= k and os.path.isdir(p) and os.listdir(p):
            stop(f"{p} exists and is not empty: move it away, or start at a later step (--from-step)")
    os.makedirs(a.outdir, exist_ok=True)
    O, N = a.outdir, a.name

    def need(out):
        if out is None:
            stop("a step failed; see its checks above. Fix it and resume with --from-step.", O)

    if a.from_step <= 1:
        step_header(1, "ventricles from the source mesh")
        need(run_script(1, "build_ventricles.py", ["--in", a.source, "--outdir", O]))
    if a.from_step <= 2:
        step_header(2, "endocardial / mid-myocardial / epicardial cells, the septum")
        need(run_script(2, "make_cell_layers.py", ["--in", f"{O}/ventricles.vtu", "--outdir", O]))
    if a.from_step <= 3:
        step_header(3, "standard 12-lead electrodes")
        need(run_script(3, "make_standard_electrodes.py", ["--mesh", f"{O}/ventricles_layers.vtu", "--outdir",
                                                           f"{O}/electrodes_standard"]))
    if a.from_step <= 4:
        step_header(4, "the five stimulus sites (run settings from the reference's 5-point XML)")
        need(run_script(4, "place_stimuli_5pt.py", ["--in", f"{O}/ventricles_layers.vtu", "--out", f"{N}.vtu",
                                                    "--outdir", O, "--d-iso", ref["iso_text"], "--d-aniso",
                                                    ref["aniso_text"], "--template", ref["full_xml"], "--dt",
                                                    ref["dt_text"], "--steps", ref["steps_text"]]))
    if a.from_step <= 5:
        step_header(5, "site figure and the independent check of steps 1-4")
        need(run_script(5, "render_5pt.py", [f"{O}/{N}_diag.vtu", f"{O}/{N}_sites.csv", f"{O}/{N}_views.png",
                                             "--electrodes", f"{O}/electrodes_standard/x_coords.dat",
                                             f"{O}/electrodes_standard/y_coords.dat",
                                             f"{O}/electrodes_standard/z_coords.dat"]))
        need(run_script(5, "verify_case.py", ["--source", a.source, "--ventricles", f"{O}/ventricles.vtu", "--layers",
                                              f"{O}/ventricles_layers.vtu", "--solver-mesh", f"{O}/{N}.vtu", "--sites",
                                              f"{O}/{N}_sites.csv", "--electrodes", f"{O}/electrodes_standard",
                                              "--report", f"{O}/verify_report.txt"]))
    if a.from_step <= 6:
        step_header(6, "element size against the reference mesh (the calibrations hold for that size)")
        element_size(a, ref)
    if a.from_step <= 7:
        step_header(7, "fast endocardial layer")
        need(run_script(7, "make_fast_layer.py", ["--mesh", f"{O}/{N}.vtu", "--diag", f"{O}/{N}_diag.vtu", "--out",
                                                  f"{O}/{N}_fast.vtu"], accept=coverage_acceptance(a)))
    if a.from_step <= 8:
        step_header(8, "run_fast1: R21's set-up on this heart (the reference's layer conductivity, no slab runs)")
        make_fast_run(a, ref)
    if a.from_step <= 9:
        step_header(9, "run_apd1: R22's set-up (APD bands from the reference's calibration)")
        need(run_script(9, "make_apd_gradient.py", ["--mesh", f"{O}/run_fast1/{N}_fast.vtu", "--diag",
                                                    f"{O}/{N}_fast_diag.vtu", "--layers", f"{O}/ventricles_layers.vtu",
                                                    "--template", f"{O}/run_fast1/solver_{N}_fast.xml",
                                                    "--calibration", ref["apd_cal"], "--outdir", f"{O}/run_apd1",
                                                    "--name", f"{N}_apd"]))
    if a.from_step <= 10:
        step_header(10, "run_sept1: R24's set-up (the reference's septal speed and start times)")
        starts = [f"{k}={v:g}" for k, v in sj["start"].items()]
        need(run_script(10, "make_septal_layer.py", ["--from", f"{O}/run_apd1", "--to", f"{O}/run_sept1", "--speed",
                                                     f"{sj['speed']:g}", "--start"] + starts +
                        ["--name", f"{N}_sept", "--calibration", ref["layer_cal"], "--slab", ref["layer_slab"],
                         "--min-share", f"{sj['min_share']:g}", "--lv-layer", str(sj["lv_layer"]),
                         "--tolerance", f"{sj['tolerance']:g}"]))
    step_header(11, f"run_sept1 against the reference's {ref['sept_dir']}")
    run, nj, same_slab, ref_slab = compare(a, ref)
    plot = os.path.join(ref["sept_dir"], "plot_12lead_2.py")
    if os.path.isfile(plot) and not os.path.exists(os.path.join(run, "plot_12lead_2.py")):
        shutil.copyfile(plot, os.path.join(run, "plot_12lead_2.py"))
        say(f"\n  copied {plot} into {run} (for the ECG plot after the run)")

    # ---- summary
    say(f"\n{'=' * 100}\nDone in {(time.time() - t_start) / 60:.1f} min: {run} holds R24's set-up on case {nn}.")
    if STATE["accepted"]:
        for x in STATE["accepted"]:
            say(f"  allowed in step {x['step']} ({x['script']}): {x['note']}")
    if same_slab:
        say(f"  The slab check in {run}/slab_check is the reference's, file for file (same slab, same conductivity"
            + (f"; {ref_slab}" if ref_slab else "") + "): it need not be run again.")
    else:
        say(f"  Run the slab check first: bash {run}/slab_check/run_slab_check.sh (about 20 s).")
    say(f"  Run the heart: cd {run} && mpiexec -n {a.np} {a.solver} {nj['xml']}")
    STATE["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    say(f"wrote {os.path.join(O, 'build_r24_report.txt')} and build_r24.json")
    write_report(O)


if __name__ == "__main__":
    main()
