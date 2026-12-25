#!/usr/bin/env python3
"""chest_electrodes.py -- a finished run's 12-lead pseudo-ECG recomputed from its result frames, at its own electrodes
and with the chest electrodes moved (log.md section 19), 25 Nov 2026.

  A. The run's own electrodes: the pseudo-ECG of the heart's frames against the solver's ecglead files.
     svMultiPhysics writes the sum of the last mesh it assembles (cep.cpp construct_cep; log.md section 5), the heart
     when the network is declared first. If the heart's pseudo-ECG reproduces the files as closely as in a run without
     a network (R28, the control), the network adds nothing to them (log.md section 17, open point 6).
  B. The chest electrodes V1-V6 moved as in the run log's test of 11 Nov 2026 (Runs_Log.xlsx, Methods 'Transition and
     V6 T (cases 01-03)'), the limb electrodes kept: the whole set moved to the left (+x of the patient frame, LPS) by
     10-100 mm, and turned about the vertical axis through the heart's centre by -20 to +60 deg (+ toward the left, as
     the run log's Electrodes sheet gives the chest electrodes' angles). Each placement is scored with the run log's
     rules and seven criteria (virtual_test.py's code, as make_purkinje_run.py beat). Check B: the run's own placement,
     scored from the frames in the same way, gives the verdicts of the ecglead files.

Method
  phi_e = - sum over the heart's tetrahedra of vol grad(Vm) . (x_e - x_c) / |x_e - x_c|^3, the solver's formula as in
  virtual_test.py (grad(Vm) of the linear tetrahedron, x_c its centroid); 12 leads with the Wilson terminal (RA, LA,
  LL), electrodes in the order of x/y/z_coords.dat (RA, LA, LL, RL, V1-V6). Frames: every one to --fine-until ms,
  then one every --coarse-step ms to the end (the run log's virtual tests: 2 ms to 120 ms, 10 ms to 500 ms); at t = 0
  Vm is uniform and phi = 0. The leads at the frame times are interpolated linearly onto the ecglead files' grid and
  scored there (t0 = the first stimulus). The heart's centre is the mean of its mesh nodes, the centre of the
  electrode report of make_standard_electrodes.py (its 'left / posterior / superior of the heart's centre').
  Reads only: the run folder (its solver XML, meshes, coordinate files, frames and ecglead files). Writes only --out.

Usage (from SimVascular_project_files):
  python3 Purkinje/scripts/chest_electrodes.py --run Purkinje/run_b --out Purkinje/chest_test/run_b
  python3 Purkinje/scripts/chest_electrodes.py --run healthy_01_5pt/run_sept2 --out Purkinje/chest_test/R28 --t0 1
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import virtual_test as vt  # noqa: E402  (the run log's rules: score, first_text, t_failed; LEADS, CHEST, to_leads)

VERSION = "2026-11-25"
CORR_MIN = 0.998            # check A, as virtual_test.py's check A (the run log's virtual tests)
SHIFTS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]          # mm to the left (+x)
TURNS = [-20, -10, 10, 20, 30, 40, 50, 60]                   # deg about the vertical axis, + toward the left
NAMES = ["RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def read_vtu(path, arrays=None):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.UpdateInformation()
    if arrays is not None:
        for i in range(r.GetNumberOfPointArrays()):
            nm = r.GetPointArrayName(i)
            r.SetPointArrayStatus(nm, int(nm in arrays))
        for i in range(r.GetNumberOfCellArrays()):
            r.SetCellArrayStatus(r.GetCellArrayName(i), 0)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"cannot read {path}")
    return g


def run_xml(run):
    """The run's solver XML: time step, frame prefix, the meshes in order (the heart is the last) and the electrodes."""
    cands = sorted(glob.glob(os.path.join(run, "solver*.xml")))
    if len(cands) != 1:
        sys.exit(f"{run}: expected one solver*.xml, found {len(cands)}")
    root = ET.parse(cands[0]).getroot()
    gp = root.find("GeneralSimulationParameters")
    meshes = [(m.get("name"), m.find("Mesh_file_path").text.strip(), m.find("Set_mesh_as_fibers") is not None)
              for m in root.findall("Add_mesh")]
    ecg = root.find(".//ECGLeads")
    if ecg is None:
        sys.exit(f"{cands[0]}: no ECGLeads")
    coords = [os.path.join(run, ecg.find(f"{c}_coords_file_path").text.strip()) for c in "XYZ"]
    E = np.stack([np.loadtxt(p) for p in coords], 1)
    if E.shape != (10, 3):
        sys.exit(f"expected 10 electrodes, found {E.shape[0]}")
    return dict(xml=cands[0], dt=float(gp.find("Time_step_size").text), prefix=gp.find(
        "Name_prefix_of_saved_VTK_files").text.strip(), meshes=meshes, electrodes=E)


def lead_weights(P, T, X):
    """phi_e = W[e] @ Vm for electrodes X (n x 3): the solver's formula (as virtual_test.py's Muscle)."""
    Xt = P[T]
    J = np.stack([Xt[:, 1] - Xt[:, 0], Xt[:, 2] - Xt[:, 0], Xt[:, 3] - Xt[:, 0]], 1)
    vol = np.abs(np.linalg.det(J)) / 6.0
    Ji = np.linalg.inv(J)
    Gh = np.concatenate([-Ji.sum(axis=2, keepdims=True), Ji], axis=2)       # gradient of each node's shape function
    xc = Xt.mean(1)
    del Xt, J, Ji
    W = np.zeros((len(X), len(P)))
    for i, el in enumerate(X):
        dd = el - xc
        K = vol[:, None] * dd / (np.linalg.norm(dd, axis=1) ** 3)[:, None]
        for k in range(4):
            W[i] += np.bincount(T[:, k], weights=-np.einsum("ti,ti->t", K, Gh[:, :, k]), minlength=len(P))
    return W


def placements(E, centre):
    """The run's own placement and the chest set V1-V6 moved left or turned; the limb electrodes kept."""
    out = [("as run", "as run", 0.0, E.copy())]
    for d in SHIFTS:
        Ed = E.copy()
        Ed[4:, 0] += d
        out.append((f"left {d} mm", "left", float(d), Ed))
    for a in TURNS:
        th = np.radians(a)
        Ed = E.copy()
        dx, dy = E[4:, 0] - centre[0], E[4:, 1] - centre[1]
        r, ang = np.hypot(dx, dy), np.arctan2(dx, -dy)          # angle from anterior (-y) toward the left (+x)
        Ed[4:, 0] = centre[0] + r * np.sin(ang + th)
        Ed[4:, 1] = centre[1] - r * np.cos(ang + th)
        out.append((f"turned {a:+d} deg", "turned", float(a), Ed))
    return out


def chest_cells(s):
    r = s["rules"]
    rs = " ".join(f"{r['rs'][k]:.2f}" for k in vt.CHEST) if r.get("rs") else "-"
    tf = ", ".join(vt.t_failed(r)) if r.get("t_polarity") else ""
    return rs, r.get("transition", "-"), vt.first_text(s["first"]) if s.get("first") else "-", \
        r.get("v6_qR", float("nan")), r.get("t_checks"), tf


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--run", required=True, help="a finished run folder (solver XML, meshes, frames, ecglead files)")
    ap.add_argument("--out", required=True, help="output folder (created; nothing is written into the run folder)")
    ap.add_argument("--t0", type=float, default=None, help="first stimulus (ms); default: run.json's earliest start")
    ap.add_argument("--fine-until", type=float, default=120.0)
    ap.add_argument("--coarse-step", type=float, default=10.0)
    a = ap.parse_args()
    t_start = time.time()
    run = os.path.normpath(a.run)
    info = run_xml(run)
    if a.t0 is None:
        rj = os.path.join(run, "run.json")
        if not os.path.isfile(rj):
            sys.exit("give --t0 (no run.json in the run folder)")
        a.t0 = float(min(json.load(open(rj, encoding="utf-8"))["starts"].values()))
    say(f"chest_electrodes.py {VERSION}: {run} ({os.path.basename(info['xml'])}); t0 = {a.t0:g} ms (first stimulus)")

    # meshes: the frames hold every mesh's points in the XML's order; the heart is the last
    offs, n0 = [], 0
    for name, path, fib in info["meshes"]:
        g = read_vtu(os.path.join(run, path), arrays=())
        offs.append((name, path, fib, n0, g.GetNumberOfPoints()))
        n0 += g.GetNumberOfPoints()
    hname, hpath, hfib, hoff, nh = offs[-1]
    if hfib:
        sys.exit("the last mesh is a fibre mesh: the heart must be declared last (log.md section 5)")
    gh = read_vtu(os.path.join(run, hpath), arrays=())
    P = vtk_to_numpy(gh.GetPoints().GetData()).astype(np.float64)
    off = vtk_to_numpy(gh.GetCells().GetOffsetsArray())
    if not np.all(np.diff(off) == 4):
        sys.exit(f"{hpath}: expected tetrahedra only")
    T = vtk_to_numpy(gh.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    centre = P.mean(0)
    say("  meshes in the frames: " + ", ".join(f"{n} ({p}, points {o:,}-{o + c - 1:,})" for n, p, f, o, c in offs)
        + f"; the heart: {nh:,} nodes, {len(T):,} tetrahedra; centre (node mean) "
        + ", ".join(f"{v:.1f}" for v in centre) + " mm")

    # frames
    pdirs = sorted(glob.glob(os.path.join(run, "*-procs")))
    if len(pdirs) != 1:
        sys.exit(f"{run}: expected one *-procs folder, found {len(pdirs)}")
    pdir = pdirs[0]
    files = {}
    for f in os.listdir(pdir):
        m = re.fullmatch(re.escape(info["prefix"]) + r"_(\d+)\.vtu", f)
        if m:
            files[int(m.group(1))] = os.path.join(pdir, f)
    steps = np.array(sorted(files))
    times = steps * info["dt"]
    fine = times[times <= a.fine_until + 1e-9]
    rest = times[times > a.fine_until + 1e-9]
    rel = (rest - fine[-1]) / a.coarse_step
    coarse = rest[np.abs(rel - np.round(rel)) < 1e-6]
    use = np.r_[fine, coarse]
    df = np.diff(np.r_[0.0, fine])
    if not np.allclose(df, df[0], atol=1e-6) or (len(coarse) and not np.allclose(np.diff(np.r_[fine[-1], coarse]),
                                                                                  a.coarse_step, atol=1e-6)):
        sys.exit("frames missing in the selection (every frame to --fine-until, then every --coarse-step)")

    # ecglead files
    D = [np.loadtxt(os.path.join(pdir, f"ecglead_{i}.txt"), delimiter=",") for i in range(1, 11)]
    if len({len(d) for d in D}) != 1:
        sys.exit("the ecglead files differ in length")
    tf = D[0][:, 0]
    Xf = vt.to_leads(np.stack([d[:, 1] for d in D], 1))
    say(f"  frames: {len(use)} of {len(times)} ({len(fine)} every {df[0]:g} ms to {fine[-1]:g} ms, {len(coarse)} every "
        f"{a.coarse_step:g} ms to {use[-1]:g} ms); ecglead files: {len(tf)} samples, {tf[0]:g}-{tf[-1]:g} ms")

    # placements and their lead weights
    E = info["electrodes"]
    pl = placements(E, centre)
    Xall = np.concatenate([E] + [p[3][4:] for p in pl[1:]])          # 10 + 6 per moved placement
    t0w = time.time()
    W = lead_weights(P, T, Xall)
    tree = cKDTree(P)
    say(f"  lead weights: {len(Xall)} electrode positions ({len(pl) - 1} moved placements of V1-V6) "
        f"({time.time() - t0w:.0f} s)")

    # one pass over the frames
    t0r = time.time()
    PH = np.zeros((len(use) + 1, len(Xall)))                           # t = 0: phi = 0
    for i, t in enumerate(use):
        f = files[int(round(t / info["dt"]))]
        g = read_vtu(f, arrays=("Membrane_potential",))
        v = g.GetPointData().GetArray("Membrane_potential")
        if v is None or g.GetNumberOfPoints() != n0:
            sys.exit(f"{f}: expected Membrane_potential on {n0:,} points")
        if i == 0:
            d = np.abs(vtk_to_numpy(g.GetPoints().GetData())[hoff:hoff + nh] - P).max()
            if d > 1e-3:
                sys.exit(f"{f}: the heart's points differ from {hpath} by {d:.3g} mm")
        PH[i + 1] = W @ vtk_to_numpy(v)[hoff:hoff + nh].astype(np.float64)
    tt = np.r_[0.0, use]
    say(f"  read in {time.time() - t0r:.0f} s")

    # A. the run's own electrodes against the ecglead files, at the frame times
    say("\nA. The run's own electrodes: the heart's pseudo-ECG from the frames against the ecglead files")
    k = np.array([int(np.argmin(np.abs(tf - t))) for t in tt])
    if np.abs(tf[k] - tt).max() > 1e-6:
        sys.exit("frame times not on the ecglead grid")
    Xr = vt.to_leads(PH[:, :10])
    qrs = tt <= a.fine_until + 1e-9
    resA = {}
    say(f"  {'lead':5s} {'r QRS':>8s} {'r beat':>8s} {'RMS diff/RMS, QRS':>18s} {'beat':>7s}   (0-{a.fine_until:g} ms: QRS)")
    for j, n in enumerate(vt.LEADS):
        y, x = Xf[k, j], Xr[:, j]
        rq, rb = np.corrcoef(y[qrs], x[qrs])[0, 1], np.corrcoef(y, x)[0, 1]
        eq = np.sqrt(np.mean((x[qrs] - y[qrs]) ** 2)) / np.sqrt(np.mean(y[qrs] ** 2))
        eb = np.sqrt(np.mean((x - y) ** 2)) / np.sqrt(np.mean(y ** 2))
        resA[n] = dict(r_qrs=float(rq), r_beat=float(rb), rel_rms_qrs=float(eq), rel_rms_beat=float(eb))
        say(f"  {n:5s} {rq:8.5f} {rb:8.5f} {eq:18.4f} {eb:7.4f}")
    okA = all(v["r_qrs"] >= CORR_MIN and v["r_beat"] >= CORR_MIN for v in resA.values())
    say(f"  [{'pass' if okA else 'FAIL'}] check A: correlation >= {CORR_MIN} in every lead over the QRS and the beat "
        f"(min {min(v['r_qrs'] for v in resA.values()):.5f} / {min(v['r_beat'] for v in resA.values()):.5f}); "
        f"relative RMS difference over the QRS: median {np.median([v['rel_rms_qrs'] for v in resA.values()]):.4f}, "
        f"max {max(v['rel_rms_qrs'] for v in resA.values()):.4f}")

    # B. scoring: the ecglead files, and every placement from the frames (interpolated onto the files' grid)
    def leads_of(cols):
        ph = PH[:, :10].copy()
        if cols is not None:
            ph[:, 4:] = PH[:, cols]
        X = vt.to_leads(ph)
        return np.stack([np.interp(tf, tt, X[:, j]) for j in range(12)], 1)

    s_file = vt.score(tf, Xf, a.t0)
    rows = []
    col = 10
    for label, kind, amount, Ep in pl:
        cols = None if kind == "as run" else list(range(col, col + 6))
        if cols is not None:
            col += 6
        s = vt.score(tf, leads_of(cols), a.t0)
        dist = tree.query(Ep[4:])[0]
        rows.append(dict(label=label, kind=kind, amount=amount, electrodes=Ep[4:].round(2).tolist(),
                         v4_from_centre=(Ep[7] - centre).round(1).tolist(), chest_to_heart_mm=dist.round(1).tolist(),
                         score=s))
    say("\nB. Check: the run's own placement scored from the frames, against the ecglead files")
    sf, sr = s_file, rows[0]["score"]
    for name, s in (("ecglead files", sf), ("from the frames", sr)):
        r = s["rules"]
        rs, tr, ft, q6, tc, tfl = chest_cells(s)
        say(f"  {name:16s} QRS {r['qrs_ms']:.1f} ms ({r['qrs_on']:.1f}-{r['qrs_off']:.1f}), axis {r['axis']:.0f}, R/S "
            f"V1-V6 {rs}, transition {tr}, V6 q/R {q6:.2f}, T {tc}/9{' (' + tfl + ')' if tfl else ''} | {ft} | "
            f"{s['met']}/7")
    same = (sf["met"] == sr["met"] and sf["crit"] == sr["crit"] and sf["rules"]["transition"] == sr["rules"]["transition"]
            and vt.first_text(sf["first"]) == vt.first_text(sr["first"]))
    say(f"  [{'pass' if same else 'FAIL'}] check B: the same criteria, transition and QRS start"
        + ("" if same else " (the moved placements below are less certain)"))

    say("\nThe chest electrodes moved (limb electrodes kept; QRS duration and axis change only through the QRS limits)")
    say(f"  {'placement':16s} {'V4 from centre (L,P,S mm)':>26s} {'V1-V6 to heart (mm)':>24s}  {'R/S V1-V6':30s} "
        f"{'trans':5s} {'V6 q/R':>6s} {'T':>4s}  {'QRS start':48s} criteria")
    for w in rows:
        s = w["score"]
        rs, tr, ft, q6, tc, tfl = chest_cells(s)
        failed = [kk for kk, v in s["crit"].items() if not v]
        say(f"  {w['label']:16s} {', '.join(f'{v:.0f}' for v in w['v4_from_centre']):>26s} "
            f"{' '.join(f'{v:.0f}' for v in w['chest_to_heart_mm']):>24s}  {rs:30s} {tr:5s} {q6:6.2f} {tc!s:>2s}/9  "
            f"{ft:48s} {s['met']}/7" + (f" (fails {', '.join(failed)})" if failed else "")
            + (f"; T: {tfl}" if tfl else ""))

    # the smallest move (either direction for turns) that brings the transition to V3 or V4
    summ = {}
    say("\nSummary: the smallest move that brings the transition to V3 or V4")
    for kind, unit, top in (("left", "mm to the left", SHIFTS[-1]), ("turned", "deg", max(abs(x) for x in TURNS))):
        ws = [w for w in rows if w["kind"] == kind and w["score"]["rules"].get("transition") in ("V3", "V4")]
        if not ws:
            summ[kind] = None
            say(f"  {kind}: not within the range tried (up to {top} {unit})")
            continue
        w = min(ws, key=lambda x: abs(x["amount"]))
        s = w["score"]
        failed = [kk for kk, v in s["crit"].items() if not v]
        summ[kind] = dict(label=w["label"], amount=w["amount"], transition=s["rules"]["transition"], met=s["met"],
                          failed=failed, first=vt.first_text(s["first"]), t_failed=vt.t_failed(s["rules"]))
        say(f"  {kind}: {w['label']} (transition {s['rules']['transition']}); criteria there {s['met']}/7"
            + (f", failing {', '.join(failed)}" if failed else "") + f"; QRS start {summ[kind]['first']}"
            + (f"; T: {', '.join(summ[kind]['t_failed'])}" if summ[kind]["t_failed"] else ""))

    os.makedirs(a.out, exist_ok=True)
    # figure: V1-V6 over the QRS
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        show = [("as run (ecglead files)", None, "k", "-")]
        picks = [("left 40 mm", "tab:blue", "-"), ("left 100 mm", "tab:blue", ":"), ("turned +30 deg", "tab:orange", "-"),
                 ("turned +60 deg", "tab:orange", ":")]
        for kind, ls in (("left", "-"), ("turned", "--")):      # and the first placement at V3-V4, if any
            if summ.get(kind) and summ[kind]["label"] not in [p[0] for p in picks]:
                picks.append((summ[kind]["label"], "tab:green", ls))
        for label, c, ls in picks:
            i = next((j for j, w in enumerate(rows) if w["label"] == label), None)
            if i is not None:
                show.append((label, i, c, ls))
        cols_of = {}
        c0 = 10
        for i, w in enumerate(rows):
            if w["kind"] != "as run":
                cols_of[i] = list(range(c0, c0 + 6))
                c0 += 6
        m = tf <= 150
        for name, i, c, ls in show:
            X = Xf if i is None else leads_of(cols_of.get(i))
            for j, ax in enumerate(axs.ravel()):
                ax.plot(tf[m], X[m, 6 + j], color=c, ls=ls, lw=1.2, label=name)
        for j, ax in enumerate(axs.ravel()):
            ax.set_title(vt.CHEST[j])
            ax.axhline(0, color="0.8", lw=0.6)
        axs[0, 0].legend(fontsize=8)
        for ax in axs[1]:
            ax.set_xlabel("ms")
        fig.suptitle(f"{run}: V1-V6 as run and with the chest electrodes V1-V6 moved (limb electrodes kept)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "chest_v1v6.png"), dpi=130)
        plt.close(fig)
        say(f"\nwrote {os.path.join(a.out, 'chest_v1v6.png')}")
    except Exception as e:  # noqa: BLE001
        say(f"\n(no figure: {e})")

    def clean(s):
        return json.loads(json.dumps(s, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    res = dict(script="chest_electrodes.py", version=VERSION, run=run, xml=info["xml"], t0=a.t0,
               settings=dict(fine_until=a.fine_until, coarse_step=a.coarse_step, shifts_mm=SHIFTS, turns_deg=TURNS,
                             corr_min=CORR_MIN),
               heart=dict(mesh=hpath, nodes=nh, tetrahedra=int(len(T)), centre=centre.round(3).tolist(), offset=hoff),
               frames=dict(used=len(use), first=float(use[0]), last=float(use[-1])),
               electrodes=dict(zip(NAMES, E.round(4).tolist())),
               check_A=dict(passed=bool(okA), leads=resA), check_B=dict(passed=bool(same), files=clean(s_file)),
               placements=clean(rows), summary=summ, seconds=round(time.time() - t_start, 1),
               date=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(a.out, "chest.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    say(f"wrote {os.path.join(a.out, 'chest_report.txt')} and chest.json ({time.time() - t_start:.0f} s)")
    with open(os.path.join(a.out, "chest_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
