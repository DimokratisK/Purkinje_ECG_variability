#!/usr/bin/env python3
"""
measure_slab_cv.py -- planar conduction speed in the slab runs of make_slab.py, the Isotropic and Anisotropic
                      conductivity that together give the target speeds, check runs at that pair, and the heart XML
                      for the full beat.

Why both conductivities at once (first slab calibration, 30 October 2026)
  On this 1 mm mesh the speed across the fibres depends on the Anisotropic conductivity almost as much as on the
  Isotropic one: lowering it from 0.150 to 0.115 slowed the across front by 9%. In smooth tissue it would not matter;
  here it is a numerical effect of coarse elements with strong anisotropy, and the heart mesh shares it. The three
  TP06 files also conduct at different speeds (endo about 1.5-2% and mid about 3.5% slower than epi).

Each run with frames
  activation time of every node (first upward crossing of -20 mV, interpolated linearly between frames);
  speed = 1 / slope of a straight line of activation time against x, over the nodes from 8 mm after the stimulated end
  to 4 mm before the far end and at least 1 mm from the side faces. Also the speed in each half of that window (a
  steady front has the same in both) and the scatter about the line. Runs with gaps in their frames are left out.
Fit
  Grid runs (grid_along_*, grid_across_*, from make_slab.py --grid-iso --grid-aniso) share one cell model. For each
  direction, log speed is fitted as a quadratic in log Isotropic and log Anisotropic.
  Cell models: the log speed ratio of each TP06 file to the grid's, measured at one conductivity pair by the check
  runs of this folder, or, before those exist, of the folders given with --cell-from.
  Solution: the pair at which the speeds averaged over the cell models with the heart's volume weights (the volume
  of the heart mesh per TP06 file, from --heart-template) hit both targets.
Check runs (check_*)
  Written at the solution, along and across, once per TP06 file, with run_check.sh. Once they have run, their
  weighted speeds are compared with the targets, they join the fit, and the solution is refined.
--heart-xml
  The heart template with the final pair in every domain, --steps time steps and a frame every --save-every steps.
  Written only when the check runs are within --tolerance of both targets and the refinement moves neither
  conductivity by more than that (--force overrides). Otherwise --rewrite-check writes new check runs at the refined
  pair.
The report (slab_cv_report.txt) and figure (slab_cv_fit.png) are written on every call, also when it refuses.

Usage (from SimVascular_project_files)
  python output/pipeline/measure_slab_cv.py healthy_01_5pt/slab2 --cell-from healthy_01_5pt/slab \\
         --heart-template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml
  bash healthy_01_5pt/slab2/run_check.sh
  python output/pipeline/measure_slab_cv.py healthy_01_5pt/slab2 --cell-from healthy_01_5pt/slab \\
         --heart-template healthy_01_5pt/run_cal1/solver_healthy01_5pt.xml \\
         --heart-xml healthy_01_5pt/run_full1/solver_healthy01_5pt.xml
"""
import argparse
import glob
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def short(cell):
    return cell.replace("ttp_", "").replace("_parameters.xml", "")


# ------------------------------------------------------------------ input
def read_vtu(path, cell_arrays=True):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.UpdateInformation()
    if not cell_arrays:
        for i in range(r.GetNumberOfCellArrays()):
            r.SetCellArrayStatus(r.GetCellArrayName(i), 0)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"could not read {path}")
    return g


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def parse_run_xml(raw):
    root = ET.fromstring(strip_comments(raw).encode("utf-8"))
    g = root.find("GeneralSimulationParameters")
    doms = root.find("Add_equation").findall("Domain")
    cells = {d.findtext("Include_xml").strip() for d in doms}
    return dict(dt=float(g.findtext("Time_step_size")), steps=int(g.findtext("Number_of_time_steps")),
                iso=float(doms[0].findtext("Isotropic_conductivity")),
                aniso=float(doms[0].findtext("Anisotropic_conductivity")),
                cell=cells.pop() if len(cells) == 1 else None,
                conds={(float(d.findtext("Isotropic_conductivity")), float(d.findtext("Anisotropic_conductivity")))
                       for d in doms})


def frames_of(run):
    for d in sorted(x for x in glob.glob(os.path.join(run, "*-procs")) if os.path.isdir(x)):
        fr = glob.glob(os.path.join(d, "result_*.vtu"))
        if fr:
            return sorted(fr, key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))
    return []


def activation(frames, n, dt, thr):
    t_act = np.full(n, np.nan)
    v_prev = t_prev = None
    times = []
    for f in frames:
        g = read_vtu(f, cell_arrays=False)
        tv = g.GetFieldData().GetArray("TimeValue")
        t = float(vtk_to_numpy(tv).ravel()[0]) if tv is not None else \
            int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt
        if g.GetNumberOfPoints() != n:
            sys.exit(f"{f}: {g.GetNumberOfPoints()} nodes, the mesh has {n}")
        v = vtk_to_numpy(g.GetPointData().GetArray("Membrane_potential")).astype(float)
        if v_prev is None:
            t_act[v >= thr] = t
        else:
            up = np.isnan(t_act) & (v_prev < thr) & (v >= thr)
            t_act[up] = t_prev + (thr - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
        v_prev, t_prev = v, t
        times.append(t)
    return t_act, np.array(times)


def measure_run(run, a):
    x = parse_run_xml(open(os.path.join(run, "solver_slab.xml"), encoding="utf-8").read())
    m = read_vtu(os.path.join(run, "slab.vtu"))
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    fib = vtk_to_numpy(m.GetCellData().GetArray("FIB_DIR")).astype(float)
    fx = float(np.median(np.abs(fib[:, 0]) / np.linalg.norm(fib, axis=1)))
    kind = "along" if fx > 0.99 else "across" if fx < 0.01 else None
    if kind is None:
        sys.exit(f"{run}: fibres are neither along nor across x")
    name = os.path.basename(os.path.normpath(run))
    r = dict(run=run, name=name, kind=kind, iso=x["iso"], aniso=x["aniso"], cell=x["cell"], v=np.nan, ok=False,
             note="", role="grid" if name.startswith("grid_") else "check" if name.startswith("check") else "other")
    if len(x["conds"]) != 1 or x["cell"] is None:
        r["note"] = "the two domains differ in conductivity or cell model: not used"
        return r
    fr = frames_of(run)
    if not fr:
        r["note"] = "not run yet (no frames)"
        return r
    t, times = activation(fr, len(P), x["dt"], a.threshold)
    gaps = np.diff(times)
    if len(gaps) == 0 or gaps.max() > 1.5 * np.median(gaps):
        r["note"] = (f"frames missing (largest gap {gaps.max():g} ms against {np.median(gaps):g} ms): not used"
                     if len(gaps) else "only one frame: not used")
        return r
    lo, hi = P.min(0), P.max(0)
    x0, x1 = lo[0] + a.window[0], hi[0] - a.window[1]
    side = np.minimum(np.minimum(P[:, 1] - lo[1], hi[1] - P[:, 1]), np.minimum(P[:, 2] - lo[2], hi[2] - P[:, 2]))
    sel = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (side >= 1.0)
    reached = np.isfinite(t[sel])
    notes = []
    if reached.mean() < 1.0:
        notes.append(f"front did not cross the whole window by {times[-1]:g} ms ({100 * reached.mean():.0f}% of it)")
        if reached.mean() < 0.5:
            r["note"] = notes[0] + ": not used (run longer)"
            return r
    s = sel & np.isfinite(t)
    A = np.c_[np.ones(s.sum()), P[s, 0]]
    coef, *_ = np.linalg.lstsq(A, t[s], rcond=None)
    res = t[s] - A @ coef
    xm = 0.5 * (x0 + x1)
    halves = []
    for q in (s & (P[:, 0] < xm), s & (P[:, 0] >= xm)):
        c2, *_ = np.linalg.lstsq(np.c_[np.ones(q.sum()), P[q, 0]], t[q], rcond=None)
        halves.append(float(1.0 / c2[1]))
    g3, *_ = np.linalg.lstsq(np.c_[np.ones(s.sum()), P[s]], t[s], rcond=None)
    tilt = float(np.degrees(np.arccos(abs(g3[1]) / np.linalg.norm(g3[1:]))))
    r.update(v=float(1.0 / coef[1]), halves=halves, sd=float(res.std()), tilt=tilt, ok=True, window=(x0, x1))
    if abs(halves[1] / halves[0] - 1) > 0.02:
        notes.append(f"halves differ by {100 * (halves[1] / halves[0] - 1):+.1f}%")
    r["note"] = "; ".join(notes)
    return r


def find_runs(folder, only_checks=False):
    runs = sorted(d for d in glob.glob(os.path.join(folder, "*")) if os.path.isfile(os.path.join(d, "solver_slab.xml")))
    if only_checks:
        runs = [d for d in runs if os.path.basename(d).startswith("check")]
    return runs


# ------------------------------------------------------------------ heart
def heart_weights(template):
    """Share of the heart mesh volume per TP06 file (domain -> Include_xml from the XML, volumes from the mesh)."""
    raw = open(template, encoding="utf-8").read()
    root = ET.fromstring(strip_comments(raw).encode("utf-8"))
    cell_of = {int(d.get("id")): d.findtext("Include_xml").strip() for d in root.find("Add_equation").findall("Domain")}
    mpath = os.path.join(os.path.dirname(os.path.abspath(template)),
                         root.find("Add_mesh").findtext("Mesh_file_path").strip())
    m = read_vtu(mpath)
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    T = vtk_to_numpy(m.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    dom = vtk_to_numpy(m.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    X = P[T]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6
    w = {}
    for d, c in cell_of.items():
        w[c] = w.get(c, 0.0) + float(vol[dom == d].sum())
    tot = sum(w.values())
    return {c: v / tot for c, v in w.items() if v > 0}, mpath


def write_heart_xml(template, out, d_iso, d_aniso, steps, save, note):
    raw = open(template, encoding="utf-8").read()
    n_dom = len(ET.fromstring(strip_comments(raw).encode("utf-8")).find("Add_equation").findall("Domain"))
    new, n1 = re.subn(r"(<Isotropic_conductivity>)\s*[-+0-9.eE]+\s*(</Isotropic_conductivity>)",
                      rf"\g<1> {d_iso:.6f} \g<2>", raw)
    new, n2 = re.subn(r"(<Anisotropic_conductivity>)\s*[-+0-9.eE]+\s*(</Anisotropic_conductivity>)",
                      rf"\g<1> {d_aniso:.6f} \g<2>", new)
    new, n3 = re.subn(r"(<Number_of_time_steps>)\s*\d+\s*(</Number_of_time_steps>)", rf"\g<1> {steps} \g<2>", new)
    new, n4 = re.subn(r"(<Increment_in_saving_VTK_files>)\s*\d+\s*(</Increment_in_saving_VTK_files>)",
                      rf"\g<1> {save} \g<2>", new)
    if (n1, n2, n3, n4) != (n_dom, n_dom, 1, 1):
        sys.exit(f"{template}: could not set every value ({n1}, {n2} of {n_dom} domains; {n3}, {n4})")
    new = re.sub(r"isotropic [0-9.eE+-]+, anisotropic [0-9.eE+-]+ mm2/ms[^\n]*",
                 f"isotropic {d_iso:.6f}, anisotropic {d_aniso:.6f} mm2/ms ({note.replace('--', '-')})", new, count=1)
    new = re.sub(r"x Number_of_time_steps \d+", f"x Number_of_time_steps {steps}", new, count=1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(new)
    chk = parse_run_xml(open(out, encoding="utf-8").read())
    if chk["conds"] != {(round(d_iso, 6), round(d_aniso, 6))} or chk["steps"] != steps:
        sys.exit(f"{out}: did not read back as written")
    return n_dom


# ------------------------------------------------------------------ fit
def cell_offsets(groups_runs, ref):
    """log(v_cell / v_ref) per direction, from runs of several cell models at one conductivity pair."""
    off = {"along": {}, "across": {}}
    by = {}
    for r in groups_runs:
        if r["ok"]:
            by.setdefault((r["kind"], round(r["iso"], 6), round(r["aniso"], 6), r["folder"]), {})[r["cell"]] = r["v"]
    for (kind, _, _, _), vs in by.items():
        if ref in vs:
            for c, v in vs.items():
                off[kind].setdefault(c, []).append(np.log(v / vs[ref]))
    return {k: {c: float(np.mean(v)) for c, v in d.items()} for k, d in off.items()}


def fit_surface(pts):
    """Quadratic in (u, w) = (log Isotropic, log Anisotropic) for log speed. pts: list of (u, w, log v)."""
    U = np.array(pts)
    c = U[:, :2].mean(0)
    du, dw = U[:, 0] - c[0], U[:, 1] - c[1]
    X = np.c_[np.ones(len(U)), du, dw, du ** 2, dw ** 2, du * dw]
    b, *_ = np.linalg.lstsq(X, U[:, 2], rcond=None)
    res = U[:, 2] - X @ b

    def f(u, w):
        a1, a2 = u - c[0], w - c[1]
        return b[0] + b[1] * a1 + b[2] * a2 + b[3] * a1 ** 2 + b[4] * a2 ** 2 + b[5] * a1 * a2

    def grad(u, w):
        a1, a2 = u - c[0], w - c[1]
        return np.array([b[1] + 2 * b[3] * a1 + b[5] * a2, b[2] + 2 * b[4] * a2 + b[5] * a1])

    return f, grad, float(np.abs(res).max())


def weighted(f, off, w, u, v):
    return float(sum(wc * np.exp(f(u, v) + off.get(c, 0.0)) for c, wc in w.items()))


def solve_pair(fa, fc, offa, offc, w, targets, start):
    """(u, w) where the weighted along and across speeds equal the targets (Newton, numerical Jacobian)."""
    z = np.array(start, float)

    def F(z):
        return np.array([np.log(weighted(fa, offa, w, *z)) - np.log(targets[0]),
                         np.log(weighted(fc, offc, w, *z)) - np.log(targets[1])])

    for _ in range(100):
        r = F(z)
        if np.abs(r).max() < 1e-12:
            return z, True
        J = np.zeros((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-6
            J[:, k] = (F(z + e) - F(z - e)) / 2e-6
        step = np.linalg.solve(J, -r)
        z = z + step * min(1.0, 0.3 / max(np.abs(step).max(), 1e-12))
    return z, False


def write_check_runs(slab, sources, d_iso, d_aniso, cells, solver_line):
    made = []
    for kind in ("along", "across"):
        src = sources[kind]
        raw = open(os.path.join(src, "solver_slab.xml"), encoding="utf-8").read()
        for cell in cells:
            name = f"check_{kind}_{short(cell)}"
            d = os.path.join(slab, name)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
            shutil.copy(os.path.join(src, "slab.vtu"), os.path.join(d, "slab.vtu"))
            cell_src = os.path.join(slab, "ttp", cell)
            if not os.path.isfile(cell_src):
                cell_src = os.path.join(src, cell)
            shutil.copy(cell_src, os.path.join(d, cell))
            new = re.sub(r"(<Isotropic_conductivity>)\s*[-+0-9.eE]+\s*(</Isotropic_conductivity>)",
                         rf"\g<1> {d_iso:.6f} \g<2>", raw)
            new = re.sub(r"(<Anisotropic_conductivity>)\s*[-+0-9.eE]+\s*(</Anisotropic_conductivity>)",
                         rf"\g<1> {d_aniso:.6f} \g<2>", new)
            new = re.sub(r"(<Include_xml>)\s*\S+\s*(</Include_xml>)", rf"\g<1> {cell} \g<2>", new)
            new = re.sub(r"Slab run for conductivity calibration \([^)]*\), written by make_slab\.py",
                         f"Slab check run ({kind} the fibres, at the solution), written by measure_slab_cv.py", new)
            new = re.sub(r"Conductivity: isotropic [0-9.]+, anisotropic [0-9.]+ mm2/ms; cell model \S+?\.xml",
                         f"Conductivity: isotropic {d_iso:.6f}, anisotropic {d_aniso:.6f} mm2/ms; cell model {cell}", new)
            chk = parse_run_xml(new)
            if not (abs(chk["iso"] - round(d_iso, 6)) < 1e-12 and abs(chk["aniso"] - round(d_aniso, 6)) < 1e-12
                    and chk["cell"] == cell and len(chk["conds"]) == 1):
                sys.exit(f"{d}: the check XML did not come out as intended")
            with open(os.path.join(d, "solver_slab.xml"), "w", encoding="utf-8") as fh:
                fh.write(new)
            made.append(name)
    sh = os.path.join(slab, "run_check.sh")
    with open(sh, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by measure_slab_cv.py: runs the check simulations at the solution\n"
                 "cd \"$(dirname \"$0\")\" || exit 1\n"
                 f"for d in {' '.join(made)}; do\n  echo \"== $d\"\n"
                 f"  (cd \"$d\" && {solver_line} solver_slab.xml > solver.log 2>&1) || "
                 "{ echo \"   failed: see $d/solver.log\"; exit 1; }\n"
                 "done\necho \"all check runs done\"\n")
    os.chmod(sh, 0o755)
    return made, sh


# ------------------------------------------------------------------ main
def stop(msg):
    say(msg)
    raise SystemExit(1)


def run(a, state):
    slab = a.slab
    say(f"measure_slab_cv.py: planar conduction speed in {slab}; targets {a.target[0]:g} m/s along the fibres, "
        f"{a.target[1]:g} m/s across")
    w, mpath = state["w"], state["mpath"]
    say("Heart volume per cell model (" + mpath + "): " + ", ".join(f"{short(c)} {w[c]:.3f}" for c in sorted(w)))
    runs = [measure_run(r, a) for r in find_runs(slab)]
    if not runs:
        stop(f"{slab}: no run folders (make_slab.py makes them)")
    for r in runs:
        r["folder"] = slab
    state["runs"] = runs
    say(f"\nEach run: speed from a straight line of activation time against x, {a.window[0]:g} mm after the "
        f"stimulated end to {a.window[1]:g} mm before the far end, nodes >= 1 mm from the side faces")
    say(f"  {'run':34s} {'cell':14s} {'Isotropic':>9s} {'Anisotr.':>9s}   {'speed':>6s}   {'halves':>13s}  "
        f"scatter  tilt")
    for r in runs:
        if r["ok"]:
            say(f"  {r['name']:34s} {short(r['cell']):14s} {r['iso']:9.6f} {r['aniso']:9.6f}   {r['v']:6.4f}   "
                f"{r['halves'][0]:6.4f} {r['halves'][1]:6.4f}  {r['sd']:5.2f} ms {r['tilt']:4.1f} deg"
                + (f"  NOTE: {r['note']}" if r["note"] else ""))
        else:
            say(f"  {r['name']:34s} {short(r['cell'] or '?'):14s} {r['iso']:9.6f} {r['aniso']:9.6f}   {r['note']}")

    grid = [r for r in runs if r["role"] == "grid" and r["ok"]]
    ref = {r["cell"] for r in runs if r["role"] == "grid"}
    if len(ref) != 1:
        stop(f"\nthe grid runs must share one cell model (found {sorted(ref) or 'no grid runs'}); "
                 "make them with make_slab.py --grid-iso ... --grid-aniso ...")
    ref = ref.pop()
    state["ref"] = ref

    # ---- cell models
    checks = [r for r in runs if r["role"] == "check"]
    off = cell_offsets(checks, ref)
    src = f"the check runs in {slab}"
    if not all(off[k] and all(c in off[k] for c in w) for k in off):
        prior = []
        for d in a.cell_from or []:
            for rr in find_runs(d, only_checks=True):
                m = measure_run(rr, a)
                m["folder"] = d
                prior.append(m)
        off2 = cell_offsets(prior, ref)
        for k in off:
            for c, v in off2[k].items():
                off[k].setdefault(c, v)
        src = f"the check runs in {', '.join(a.cell_from)}" if a.cell_from else "none"
    for k in off:
        off[k].setdefault(ref, 0.0)
    missing = [c for c in w if c not in off["along"] or c not in off["across"]]
    say(f"\nCell models relative to {short(ref)} (log speed ratios from {src}):")
    for k in ("along", "across"):
        say(f"  {k:6s}: " + ", ".join(f"{short(c)} {100 * (np.exp(off[k].get(c, 0.0)) - 1):+.1f}%" for c in sorted(w)))
    if missing:
        say(f"  WARNING: no measurement for {', '.join(short(c) for c in missing)}; taken as equal to {short(ref)} "
            "(give --cell-from, or run the check runs)")
    state["off"] = off

    # ---- surfaces
    fits = {}
    for kind in ("along", "across"):
        pts = [(np.log(r["iso"]), np.log(r["aniso"]), np.log(r["v"])) for r in runs
               if r["kind"] == kind and r["ok"] and r["cell"] == ref and r["role"] in ("grid", "check")]
        nu = len({round(p[0], 6) for p in pts})
        nw = len({round(p[1], 6) for p in pts})
        if len(pts) < 6 or nu < 3 or nw < 3:
            stop(f"\n{kind}: {len(pts)} finished runs with {nu} Isotropic and {nw} Anisotropic values; a fit needs "
                     "at least 3 of each (run run_all.sh)")
        f, gr, worst = fit_surface(pts)
        fits[kind] = (f, gr, pts)
        say(f"\n{kind} the fibres: quadratic fit of log speed in log Isotropic and log Anisotropic over {len(pts)} runs "
            f"of {short(ref)}; largest misfit {100 * (np.exp(worst) - 1):.2f}%")
    state["fits"] = fits

    # ---- solution
    gu = [np.log(r["iso"]) for r in grid]
    gw = [np.log(r["aniso"]) for r in grid]
    z, ok = solve_pair(fits["along"][0], fits["across"][0], off["along"], off["across"], w, a.target,
                       (np.mean(gu), np.mean(gw)))
    if not ok:
        stop("\nno conductivity pair found that gives both targets: widen the grid")
    iso, an = float(np.exp(z[0])), float(np.exp(z[1]))
    state["sol"] = (iso, an)
    inside = min(gu) - 0.02 <= z[0] <= max(gu) + 0.02 and min(gw) - 0.02 <= z[1] <= max(gw) + 0.02
    say(f"\nSOLUTION: Isotropic_conductivity {iso:.6f}, Anisotropic_conductivity {an:.6f} mm2/ms "
        f"(along the fibres D = {iso + an:.6f}, ratio {(iso + an) / iso:.2f})"
        + ("" if inside else "  -- OUTSIDE the grid: extrapolated; make a grid around it"))
    for kind, tgt in (("along", a.target[0]), ("across", a.target[1])):
        f, gr, _ = fits[kind]
        e = gr(*z)
        say(f"  {kind:6s}: weighted {weighted(f, off[kind], w, *z):.4f} m/s (target {tgt:g}); "
            + ", ".join(f"{short(c)} {np.exp(f(*z) + off[kind].get(c, 0.0)):.4f}" for c in sorted(w))
            + f"; speed ~ Isotropic^{e[0]:.2f} x Anisotropic^{e[1]:.2f}")

    # ---- check runs
    solver_line = "mpiexec -n 4 /opt/svmultiphysics/2026-10-20/bin/svmultiphysics"
    ra = os.path.join(slab, "run_all.sh")
    if os.path.isfile(ra):
        mm = re.search(r"\(cd \"\$d\" && (.+?) solver_slab\.xml", open(ra, encoding="utf-8").read())
        if mm:
            solver_line = mm.group(1)
    cells = sorted(f for f in os.listdir(os.path.join(slab, "ttp")) if f.endswith(".xml")) \
        if os.path.isdir(os.path.join(slab, "ttp")) else sorted(w)
    sources = {k: next(r["run"] for r in runs if r["role"] == "grid" and r["kind"] == k) for k in ("along", "across")}
    verified = False
    if checks:
        pairs = {(round(r["iso"], 6), round(r["aniso"], 6)) for r in checks}
        if len(pairs) != 1:
            stop(f"\nthe check runs differ in conductivity ({sorted(pairs)}): use --rewrite-check")
        c_iso, c_an = pairs.pop()
        if not all(r["ok"] for r in checks):
            say("\nCheck runs: not all have finished (run run_check.sh)")
        else:
            say(f"\nCheck runs at Isotropic {c_iso:.6f}, Anisotropic {c_an:.6f}:")
            good = True
            for kind, tgt in (("along", a.target[0]), ("across", a.target[1])):
                vs = {r["cell"]: r["v"] for r in checks if r["kind"] == kind}
                lack = [c for c in w if c not in vs]
                if lack:
                    stop(f"  {kind}: no check run for {lack}")
                vw = sum(w[c] * vs[c] for c in w)
                miss = vw / tgt - 1
                good &= abs(miss) <= a.tolerance
                say(f"  {kind:6s}: " + ", ".join(f"{short(c)} {vs[c]:.4f}" for c in sorted(vs))
                    + f" m/s; weighted {vw:.4f} ({100 * miss:+.1f}% from {tgt:g})")
            move = max(abs(iso / c_iso - 1), abs(an / c_an - 1))
            say(f"  refined pair (the check runs joined the fit): {100 * (iso / c_iso - 1):+.1f}% Isotropic, "
                f"{100 * (an / c_an - 1):+.1f}% Anisotropic from the checked pair")
            verified = good and move <= a.tolerance
            if verified:
                say(f"  VERIFIED: both weighted speeds within {100 * a.tolerance:g}% of the targets, and the refinement "
                    f"moves neither conductivity by more than that")
            elif not a.rewrite_check:
                say("  NOT VERIFIED: run this script with --rewrite-check (new check runs at the refined pair), then "
                    "run_check.sh, then this script again")
    if not checks or a.rewrite_check:
        made, sh = write_check_runs(slab, sources, iso, an, cells, solver_line)
        say(f"\nWrote {len(made)} check runs at the solution ({', '.join(made)}) and {sh}.")
        say("Run it, then run this script again with --heart-xml for the full-beat XML.")
    elif a.heart_xml:
        if not verified and not a.force:
            stop("\n  heart XML not written: the check runs are not verified (--force overrides)")
        note = f"slab calibration, {a.target[0]:g} / {a.target[1]:g} m/s planar, heart-weighted cell models"
        n_dom = write_heart_xml(a.heart_template, a.heart_xml, iso, an, a.steps, a.save_every, note)
        fr = frames_of(os.path.dirname(os.path.abspath(a.heart_template)))
        dt = parse_run_xml(open(a.heart_template, encoding="utf-8").read())["dt"]
        size = (f"; about {a.steps // a.save_every * os.path.getsize(fr[-1]) / 1e9:.1f} GB of frames "
                f"({a.steps // a.save_every} x {os.path.getsize(fr[-1]) / 1e6:.0f} MB, as in "
                f"{os.path.relpath(os.path.dirname(fr[-1]))})" if fr else "")
        say(f"\n  wrote {a.heart_xml}: the heart XML with Isotropic {iso:.6f}, Anisotropic {an:.6f} in all {n_dom} "
            f"domains, {a.steps} time steps ({a.steps * dt:g} ms), a frame every {a.save_every} steps{size}")


def figure(a, state, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fits, off, ref, runs = state["fits"], state["off"], state["ref"], state["runs"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.0))
    for ax, kind, tgt in ((axs[0], "along", a.target[0]), (axs[1], "across", a.target[1])):
        f, _, pts = fits[kind]
        an_levels = sorted({round(r["aniso"], 6) for r in runs if r["kind"] == kind and r["role"] == "grid" and r["ok"]})
        isos = np.exp(np.linspace(min(p[0] for p in pts) - 0.05, max(p[0] for p in pts) + 0.05, 100))
        cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(an_levels)))
        for col, al in zip(cols, an_levels):
            ax.plot(isos, np.exp(f(np.log(isos), np.log(al))), "-", color=col, lw=1, label=f"Anisotropic {al:g}")
            q = [r for r in runs if r["kind"] == kind and r["ok"] and r["role"] == "grid" and
                 abs(r["aniso"] - al) < 1e-9]
            ax.plot([r["iso"] for r in q], [r["v"] for r in q], "o", color=col)
        for r in runs:
            if r["kind"] == kind and r["ok"] and r["role"] == "check":
                ax.plot(r["iso"], r["v"], "s", ms=7, mfc="none", mew=1.5, zorder=5, label=f"check, {short(r['cell'])}")
        if "sol" in state:
            iso, an = state["sol"]
            ax.plot(iso, np.exp(f(np.log(iso), np.log(an))), "*", ms=14, color="tab:red", alpha=0.6, zorder=4,
                    label=f"solution ({short(ref)}): {iso:.4f} / {an:.4f}")
        wfac = sum(state["w"][c] * np.exp(off[kind].get(c, 0.0)) for c in state["w"])
        ax.axhline(tgt / wfac, color="tab:red", ls="--", lw=1, label=f"{short(ref)} speed for a weighted {tgt:g}")
        ax.set_xlabel("Isotropic conductivity (mm2/ms)")
        ax.set_ylabel(f"planar speed, {short(ref)} (m/s)")
        ax.set_title(f"{kind} the fibres", fontsize=10)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("slab", help="the folder made by make_slab.py --grid-iso ... --grid-aniso ...")
    ap.add_argument("--heart-template", required=True, help="the heart solver XML: the volume weights of the cell "
                                                             "models, and the template for --heart-xml")
    ap.add_argument("--cell-from", nargs="+", default=None, help="other slab folders whose check runs give the "
                                                                  "cell-model differences until this folder has its own")
    ap.add_argument("--target", type=float, nargs=2, default=(0.6, 0.3), metavar=("ALONG", "ACROSS"),
                    help="target speeds, m/s (default 0.6 0.3)")
    ap.add_argument("--tolerance", type=float, default=0.02, help="largest accepted miss of the check runs "
                                                                   "(default 0.02)")
    ap.add_argument("--threshold", type=float, default=-20.0, help="activation threshold, mV (default -20)")
    ap.add_argument("--window", type=float, nargs=2, default=(8.0, 4.0), metavar=("START", "END_MARGIN"),
                    help="measure from START mm to (length - END_MARGIN) mm (default 8 4)")
    ap.add_argument("--heart-xml", default=None, help="write the heart XML with the final conductivity here")
    ap.add_argument("--steps", type=int, default=5000, help="time steps of the heart run (default 5000 = 500 ms)")
    ap.add_argument("--save-every", type=int, default=20, help="heart frame interval in time steps (default 20)")
    ap.add_argument("--rewrite-check", action="store_true", help="write the check runs again at the current solution")
    ap.add_argument("--force", action="store_true", help="write the heart XML even if the check runs are not verified")
    a = ap.parse_args()
    state = {}
    try:
        state["w"], state["mpath"] = heart_weights(a.heart_template)
        run(a, state)
    finally:
        if "fits" in state:
            try:
                figure(a, state, os.path.join(a.slab, "slab_cv_fit.png"))
                say(f"\nwrote {os.path.join(a.slab, 'slab_cv_fit.png')}")
            except Exception as exc:
                say(f"\nfigure not drawn: {exc}")
        if os.path.isdir(a.slab):
            with open(os.path.join(a.slab, "slab_cv_report.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(LINES) + "\n")
            print(f"wrote {os.path.join(a.slab, 'slab_cv_report.txt')}")


if __name__ == "__main__":
    main()
