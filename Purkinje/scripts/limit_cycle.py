#!/usr/bin/env python3
"""
limit_cycle.py -- R28's APD-band cells paced to a stable rhythm (a limit cycle), for a full beat that starts from
                  their states, and that beat compared with run_b (log.md section 23, initial state), 6 Dec 2026.

Why: every run of this project starts every cell from the TP06 file's initial states and simulates one beat (a first
beat). Tissue models are usually started from a stable rhythm: single cells paced at the basic cycle length and their
states put into the tissue (openCARP's tutorial "Limit cycle initialization"; forCEPSS, opencarp.org). This measures,
once, on run_b's set-up, what that changes.

pace
  Check T first: tp06_cell.py, svMultiPhysics' TP06 code ported line for line, reproduces the solver's unit-test
  reference trajectory of the endocardial cell (--reference-csv, svMultiPhysics' tests/unitTests/reference_data/
  ionic_ttp_endo_trajectory.csv: dt 0.005 ms, -52 pA/pF at 10-11 ms, 120,000 steps, forward Euler with Rush-Larsen
  gates) within the unit test's tolerance, 1e-10 x (1 + |value|), with --check-cell (the runs' endocardial file). Skipped
  with a note if the file is not there.
  Then one cell per APD band: R28's TP06 files (--run healthy_01_5pt/run_sept2, ttp_apd_b01-b12.xml; they differ in
  G_Ks only), each from its own initial states, at R28's time step (0.1 ms) with the runs' scheme (ODE_solver FE),
  paced at --bcl (1000 ms, 60 beats/min) by the TP06 paper's stimulus (-52 pA/pF for 1 ms, carried by K+ as in the
  solver) for --beats beats (1000, as used for TP06 single cells, e.g. Zappon et al. 2024). Per beat: APD90 (from the
  upstroke at -20 mV to 90% repolarization) and the state at the beat's end. Written to --out (Purkinje/limit_cycle):
  limit_cycle.json (each file's states just before the next stimulus, in the files' own names, with md5, APD90 on the
  first and the last beat and the change per beat over the last 10 beats: make_purkinje_run.py make
  --initial-states reads it), limit_cycle_report.txt, limit_cycle.png.

compare
  The full beat from those states (--run, e.g. Purkinje/run_b_lc) against run_b (--reference): the 12 leads (ecglead
  files) scored by the run log's rules with virtual_test.py's code (t0 = the first stimulus, as beat); each lead's
  correlation over the QRS (0-130 ms) and the T wave (130 ms to the end); per heart node, from each run's frames,
  activation (first up-crossing of -20 mV, as beat) and repolarization (last down-crossing of -40 mV, the slab's APD
  criterion), linear between frames, and their differences, overall and per APD band (heart_domain.dat).
  Rule 4 (set before the run, log.md section 23): the first beat's QRS results stand if the beat from the stable
  states meets check E's limits against run_b on the depolarization: the same pass and fail on the six criteria
  other than the T waves, the QRS within 5 ms, the median lead correlation over 0-130 ms at least 0.95. The T-wave
  and QT changes are the measured size of the first-beat limitation, reported either way.
  Writes compare_report.txt, compare.json and compare_ecg.png in --out.

Usage (from SimVascular_project_files)
  python3 Purkinje/scripts/limit_cycle.py pace                 (about 1-2 h on one core)
  python3 Purkinje/scripts/limit_cycle.py compare --run Purkinje/run_b_lc --reference Purkinje/run_b

Sources
  ten Tusscher KHWJ, Panfilov AV. Alternans and spiral breakup in a human ventricular tissue model. Am J Physiol Heart
    Circ Physiol 2006;291:H1088-H1100 (the model, its stimulus).
  openCARP, Limit cycle initialization (F. Campos): opencarp.org/documentation/examples/02_ep_tissue/03b_study_prep_init;
    forCEPSS: opencarp.org/documentation/examples/02_ep_tissue/22_forcepps.
  Zappon E, Salvador M, Piersanti R, Regazzoni F, Dede' L, Quarteroni A. An integrated heart-torso electromechanical
    model for the simulation of electrophysiological outputs accounting for myocardial deformation. arXiv:2402.06308,
    2024 (the TTP06 model initialized by a 1000-cycle single-cell simulation).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tp06_cell as tp      # noqa: E402

VERSION = "2026-12-06"
STIM = dict(amplitude=-52.0, duration_ms=1.0)              # ten Tusscher & Panfilov 2006
REF_COLS = ["V_mV", "Ki", "Nai", "Cai", "Ca_ss", "Ca_SR", "R_prime", "Xr1", "Xr2", "Xs", "m", "h", "j", "d", "f", "f2",
            "fCass", "s", "r"]
RULE4 = dict(qrs_ms=5.0, median_corr=0.95, window_ms=130.0)
LINES, FAILED = [], []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)
    return ok


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_report(out, name):
    with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")


# ----------------------------------------------------------------------------------------------------------- pace
def check_t(csv_path, cell_path):
    """The port against the solver's unit-test reference trajectory (endocardial cell)."""
    if not os.path.isfile(csv_path):
        say(f"  check T not run: {csv_path} not found (it was run in the cloud on 6 Dec 2026: 9.8e-11, log.md)")
        return None
    p, zone, X, G = tp.read_params(cell_path)
    want = {int(r["step"]): np.array([float(r[c]) for c in REF_COLS]) for r in csv.DictReader(open(csv_path))}
    dt, worst = 0.005, 0.0
    X, G = X.astype(float), G.astype(float)
    for n in range(max(want) + 1):
        if n in want:
            got = np.r_[X, G]
            worst = max(worst, float((np.abs(got - want[n]) / (1.0 + np.abs(want[n]))).max()))
        t = n * dt
        X, G, _ = tp.step(p, zone, X, G, dt, -52.0 if 10.0 <= t < 11.0 else 0.0)
    return check("T", worst <= 1e-10, f"tp06_cell.py with {cell_path} against {csv_path} ({len(want)} rows, "
                                      f"{max(want):,} steps of 0.005 ms): largest |difference| / (1 + |reference|) "
                                      f"{worst:.1e}, within the unit test's 1e-10 (its formula)")


def cmd_pace(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    say(f"limit_cycle.py {VERSION} pace: R28's APD-band cells paced to a stable rhythm; "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}; python {platform.python_version()}, numpy {np.__version__}")
    say("\n1. Check T: the TP06 port against the solver's unit-test reference")
    okT = check_t(os.path.expanduser(a.reference_csv), a.check_cell)
    if okT is False:
        write_report(a.out, "limit_cycle_report.txt")
        sys.exit("check T failed: the port does not reproduce the solver's cell; nothing written")
    files = sorted(glob.glob(os.path.join(a.run, "ttp_apd_b*.xml")))
    if len(files) != 12:
        sys.exit(f"{a.run}: expected the 12 APD-band TP06 files ttp_apd_b01-b12.xml, found {len(files)}")
    xml = glob.glob(os.path.join(a.run, "solver*.xml"))
    dt = a.dt if a.dt else float(ET.parse(xml[0]).getroot().find("GeneralSimulationParameters").findtext(
        "Time_step_size"))
    P, Z, X0, G0 = zip(*[tp.read_params(f) for f in files])
    if len(set(Z)) != 1:
        sys.exit("the band files have different myocardial zones")
    keys = list(P[0])
    vary = [k for k in keys if len({q[k] for q in P}) > 1]
    p = {k: (np.array([q[k] for q in P]) if k in vary else P[0][k]) for k in keys}
    zone = Z[0]
    X, G = np.stack(X0, 1).astype(float), np.stack(G0, 1).astype(float)
    steps = int(round(a.bcl / dt))
    n_stim = int(round(STIM["duration_ms"] / dt))
    say(f"\n2. Pacing: {len(files)} cells ({a.run}/ttp_apd_b01-b12.xml; they differ in {', '.join(vary) or 'nothing'}), "
        f"zone {zone}, dt {dt:g} ms (forward Euler, Rush-Larsen gates, as the runs' ODE_solver FE), "
        f"{STIM['amplitude']:g} pA/pF for {STIM['duration_ms']:g} ms every {a.bcl:g} ms, {a.beats} beats")
    hist = dict(apd90=[], Na_i=[], K_i=[], Ca_sr=[], V=[])
    ends = []
    for b in range(a.beats):
        Vr = X[0].copy()
        Vmax = np.full(len(files), -1e9)
        up = np.full(len(files), np.nan)
        rep = np.full(len(files), np.nan)
        for k in range(steps):
            t = k * dt
            Xn, G, _ = tp.step(p, zone, X, G, dt, STIM["amplitude"] if k < n_stim else 0.0)
            V0, V1 = X[0], Xn[0]
            u = np.isnan(up) & (V0 < -20.0) & (V1 >= -20.0)
            up[u] = t + dt * (-20.0 - V0[u]) / (V1[u] - V0[u])
            Vmax = np.maximum(Vmax, V1)
            thr = Vr + 0.1 * (Vmax - Vr)
            d = ~np.isnan(up) & np.isnan(rep) & (t > up + 5.0) & (V0 > thr) & (V1 <= thr)
            rep[d] = t + dt * (thr[d] - V0[d]) / (V1[d] - V0[d])
            X = Xn
        hist["apd90"].append(rep - up)
        for k, i in (("Na_i", 2), ("K_i", 1), ("Ca_sr", 5), ("V", 0)):
            hist[k].append(X[i].copy())
        ends.append(np.r_[X, G])
        if (b + 1) % 50 == 0 or b + 1 in (1, 2, 10) or b + 1 == a.beats:
            say(f"  beat {b + 1:5d} ({time.time() - t0:6.0f} s): APD90 band 1 {rep[0] - up[0]:6.1f}, band 6 "
                f"{rep[5] - up[5]:6.1f}, band 12 {rep[-1] - up[-1]:6.1f} ms; Na_i {X[2].min():.4f}-{X[2].max():.4f} mM"
                + ("" if b == 0 else f"; change per beat: Na_i {np.abs(hist['Na_i'][-1] - hist['Na_i'][-2]).max():.1e}"
                   f" mM, APD90 {np.nanmax(np.abs(hist['apd90'][-1] - hist['apd90'][-2])):.1e} ms"))
    H = {k: np.array(v) for k, v in hist.items()}
    last = slice(max(0, len(ends) - 11), None)
    cells = {}
    for j, f in enumerate(files):
        dA = np.abs(np.diff(H["apd90"][last, j]))
        cells[os.path.basename(f)] = dict(
            md5=md5(f), G_Ks=float(P[j]["G_Ks"]), zone=zone, bcl_ms=a.bcl, dt_ms=dt, beats=a.beats,
            states={k: float(X[i, j]) for i, k in enumerate(tp.STATE)},
            gates={k: float(G[i, j]) for i, k in enumerate(tp.GATES)},
            file_states={k: float(X0[j][i]) for i, k in enumerate(tp.STATE)},
            apd90_first_ms=float(H["apd90"][0, j]), apd90_second_ms=float(H["apd90"][1, j]) if a.beats > 1 else None,
            apd90_last_ms=float(H["apd90"][-1, j]),
            change_per_beat_last10=dict(apd90_ms=float(dA.max()) if len(dA) else None,
                                        Na_i_mM=float(np.abs(np.diff(H["Na_i"][last, j])).max()) if len(dA) else None,
                                        K_i_mM=float(np.abs(np.diff(H["K_i"][last, j])).max()) if len(dA) else None,
                                        Ca_sr_mM=float(np.abs(np.diff(H["Ca_sr"][last, j])).max()) if len(dA) else None))
    say("\n3. Each band's cell: APD90 on the first beat (from the file's states), the second, and the last; the state "
        "used as the run's initial state; the change per beat over the last 10 beats")
    say(f"  {'file':16s} {'G_Ks':>9s} {'APD90 1st':>9s} {'2nd':>7s} {'last':>7s}  {'Na_i':>8s} {'K_i':>9s} {'Ca_sr':>7s}"
        f"  change/beat: APD90, Na_i")
    for f, c in cells.items():
        ch = c["change_per_beat_last10"]
        say(f"  {f:16s} {c['G_Ks']:9.6f} {c['apd90_first_ms']:9.1f} {c['apd90_second_ms'] or float('nan'):7.1f} "
            f"{c['apd90_last_ms']:7.1f}  {c['states']['Na_i']:8.4f} {c['states']['K_i']:9.4f} {c['states']['Ca_sr']:7.4f}"
            f"  {ch['apd90_ms'] if ch['apd90_ms'] is not None else float('nan'):.1e} ms, "
            f"{ch['Na_i_mM'] if ch['Na_i_mM'] is not None else float('nan'):.1e} mM")
    out_json = os.path.join(a.out, "limit_cycle.json")
    rec = dict(script=f"limit_cycle.py {VERSION}", date=time.strftime("%Y-%m-%d %H:%M:%S"),
               software=dict(python=platform.python_version(), numpy=np.__version__),
               settings=dict(run=a.run, bcl_ms=a.bcl, beats=a.beats, dt_ms=dt, stimulus=STIM, scheme="FE",
                             tp06_cell_md5=md5(tp.__file__)),
               check_T=None if okT is None else bool(okT), cells=cells,
               history={k: v.tolist() for k, v in H.items()})
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    try:
        save_pace_png(os.path.join(a.out, "limit_cycle.png"), H, list(cells), a)
        say(f"\n  wrote {out_json}, limit_cycle.png")
    except Exception as e:                            # a figure must not lose the results
        say(f"\n  wrote {out_json} (figure not written: {e})")
    say(f"\n{'all checks passed' if not FAILED else 'FAILED: ' + ', '.join(FAILED)} ({(time.time() - t0) / 60:.1f} min)")
    say("Next: python3 Purkinje/scripts/make_purkinje_run.py make --search Purkinje/search_b/search_b.json --network "
        "Purkinje/case01_b/seed01 --face Purkinje/case01_b/endo_face.vtp --calibration "
        "Purkinje/cable_calibration_b/calibration.json --out-test Purkinje/run_b_lc_test --out Purkinje/run_b_lc "
        f"--initial-states {out_json}")
    write_report(a.out, "limit_cycle_report.txt")


def save_pace_png(path, H, names, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    n = np.arange(1, len(H["apd90"]) + 1)
    cmap = plt.get_cmap("viridis")
    for j, f in enumerate(names):
        col = cmap(j / max(1, len(names) - 1))
        a1.plot(n, H["apd90"][:, j], color=col, lw=1.2, label=f.replace("ttp_apd_", "").replace(".xml", ""))
        a2.plot(n, H["Na_i"][:, j], color=col, lw=1.2)
    for ax, lab in ((a1, "APD90 (ms)"), (a2, "Na_i at the beat's end (mM)")):
        ax.set_xscale("log")
        ax.set_xlabel("beat")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7, ncol=2, title="band", title_fontsize=7)
    fig.suptitle(f"R28's APD-band cells paced at {a.bcl:g} ms ({a.beats} beats; TP06 port, forward Euler, dt as R28)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------- compare
def run_frames(run):
    """The heart's frames of a finished run (chest_electrodes.py's reading of the solver XML)."""
    import chest_electrodes as ce
    from vtk.util.numpy_support import vtk_to_numpy
    info = ce.run_xml(run)
    offs, n0 = [], 0
    for name, path, fib in info["meshes"]:
        g = ce.read_vtu(os.path.join(run, path), arrays=())
        offs.append((path, n0, g.GetNumberOfPoints()))
        n0 += g.GetNumberOfPoints()
    hpath, hoff, nh = offs[-1]
    pdirs = sorted(glob.glob(os.path.join(run, "*-procs")))
    files = {}
    for f in os.listdir(pdirs[0]):
        m = re.fullmatch(re.escape(info["prefix"]) + r"_(\d+)\.vtu", f)
        if m:
            files[int(m.group(1))] = os.path.join(pdirs[0], f)
    steps = sorted(files)
    return info, hpath, hoff, nh, n0, [(s * info["dt"], files[s]) for s in steps], pdirs[0], ce, vtk_to_numpy


def act_rep(run):
    """Per heart node: activation (first up-crossing of -20 mV) and repolarization (last down-crossing of -40 mV),
    linear between frames; t = 0 at rest (the run starts from rest)."""
    info, hpath, hoff, nh, n0, frames, pdir, ce, v2n = run_frames(run)
    act = np.full(nh, np.nan)
    rep = np.full(nh, np.nan)
    t_prev, V_prev = 0.0, None
    for t, f in frames:
        g = ce.read_vtu(f, arrays=("Membrane_potential",))
        V = v2n(g.GetPointData().GetArray("Membrane_potential"))[hoff:hoff + nh].astype(np.float64)
        if V_prev is None:
            V_prev = np.full(nh, -86.0)
        u = np.isnan(act) & (V_prev < -20.0) & (V >= -20.0)
        act[u] = t_prev + (t - t_prev) * (-20.0 - V_prev[u]) / (V[u] - V_prev[u])
        d = ~np.isnan(act) & (V_prev > -40.0) & (V <= -40.0)
        rep[d] = t_prev + (t - t_prev) * (V_prev[d] + 40.0) / (V_prev[d] - V[d])
        t_prev, V_prev = t, V
    return act, rep, len(frames), frames[-1][0], pdir, os.path.join(run, hpath)


def leads(pdir):
    import virtual_test as vt
    D = [np.loadtxt(os.path.join(pdir, f"ecglead_{k}.txt"), delimiter=",", ndmin=2) for k in range(1, 11)]
    return D[0][:, 0], vt.to_leads(np.stack([d[:, 1] for d in D], 1))


def node_band(run, nh):
    """Each heart node's APD band (domains 12-23 of heart_domain.dat -> bands 1-12), from its tetrahedra."""
    import chest_electrodes as ce
    from vtk.util.numpy_support import vtk_to_numpy
    p = os.path.join(run, "heart_domain.dat")
    if not os.path.isfile(p):
        return None
    dom = np.loadtxt(p, dtype=np.int64).ravel()
    info = ce.run_xml(run)
    g = ce.read_vtu(os.path.join(run, info["meshes"][-1][1]), arrays=())
    T = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    if len(T) != len(dom):
        return None
    band = np.zeros(nh, dtype=np.int64)
    for c in range(4):
        band[T[:, c]] = dom - 11
    return band


def stats(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), p5=float(np.percentile(v, 5)),
                p95=float(np.percentile(v, 95)), min=float(v.min()), max=float(v.max()))


def cmd_compare(a):
    import virtual_test as vt
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    say(f"limit_cycle.py {VERSION} compare: {a.run} (cells from their stable states) against {a.reference}; "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
    starts = {}
    for r in (a.run, a.reference):
        rj = os.path.join(r, "run.json")
        starts[r] = (a.t0 if a.t0 is not None else
                     min(float(v) for v in json.load(open(rj, encoding="utf-8"))["starts"].values()))
    if abs(starts[a.run] - starts[a.reference]) > 1e-9:
        sys.exit("the two runs start at different times")
    t_first = starts[a.run]
    rj = os.path.join(a.run, "run.json")
    if os.path.isfile(rj):
        init = json.load(open(rj, encoding="utf-8")).get("initial_states")
        say(f"  {a.run}: initial states " + (f"from {init['path']} ({len(init['files'])} band files)" if init else
                                             "of the TP06 files (no --initial-states)"))
    # ---- ECG
    say(f"\n1. ECG: the run log's rules and seven criteria (virtual_test.py; t0 = {t_first:g} ms, the first stimulus)")
    S, L = {}, {}
    for r in (a.reference, a.run):
        pdir = sorted(glob.glob(os.path.join(r, "*-procs")))[0]
        t, X = leads(pdir)
        L[r] = (t, X)
        S[r] = vt.score(t, X, t_first)
    names = {a.reference: "reference", a.run: "stable states"}
    for r in (a.reference, a.run):
        say(f"  {names[r]:14s}: {vt.summary(S[r])}")
    tR, XR = L[a.reference]
    tL, XL = L[a.run]
    if len(tR) != len(tL) or not np.allclose(tR, tL):
        XL = np.stack([np.interp(tR, tL, XL[:, j]) for j in range(12)], 1)
    q = tR <= RULE4["window_ms"]
    corr_q = [float(np.corrcoef(XR[q, j], XL[q, j])[0, 1]) for j in range(12)]
    corr_t = [float(np.corrcoef(XR[~q, j], XL[~q, j])[0, 1]) for j in range(12)]
    say("  lead correlation, QRS (0-130 ms): " + ", ".join(f"{ld} {c:.3f}" for ld, c in zip(vt.LEADS, corr_q)))
    say("  lead correlation, T wave (130 ms-end): " + ", ".join(f"{ld} {c:.3f}" for ld, c in zip(vt.LEADS, corr_t)))
    sR, sL = S[a.reference], S[a.run]
    depol = [k for k in sR["crit"] if k != "t"]          # the six criteria other than the T waves (virtual_test.py)
    same = all(sR["crit"][k] == sL["crit"][k] for k in depol)
    dq = sL["rules"]["qrs_ms"] - sR["rules"]["qrs_ms"]
    dqt = (None if sL["rules"].get("qt_ms") is None or sR["rules"].get("qt_ms") is None else
           sL["rules"]["qt_ms"] - sR["rules"]["qt_ms"])
    holds = bool(same and abs(dq) <= RULE4["qrs_ms"] and np.median(corr_q) >= RULE4["median_corr"])
    # ---- activation and repolarization
    say("\n2. Heart nodes, from the frames: activation (first up-crossing of -20 mV), repolarization (last down-crossing "
        "of -40 mV)")
    AR = {}
    for r in (a.reference, a.run):
        t1 = time.time()
        act, rep, nf, tend, pdir, hpath = act_rep(r)
        AR[r] = (act, rep)
        say(f"  {names[r]:14s}: {nf} frames to {tend:g} ms ({time.time() - t1:.0f} s); activated {np.isfinite(act).sum():,}"
            f" of {len(act):,}, repolarized {np.isfinite(rep).sum():,}; last activation {np.nanmax(act):.1f} ms, last "
            f"repolarization {np.nanmax(rep):.1f} ms")
    actR, repR = AR[a.reference]
    actL, repL = AR[a.run]
    d_act, d_rep, d_ari = actL - actR, repL - repR, (repL - actL) - (repR - actR)
    sa, sr, si = stats(d_act), stats(d_rep), stats(d_ari)
    fm = lambda s: f"median {s['median']:+.1f} ms (5-95% {s['p5']:+.1f} to {s['p95']:+.1f})" if s["n"] else "-"
    say(f"  stable states minus reference: activation {fm(sa)}; repolarization {fm(sr)}; activation-repolarization "
        f"interval {fm(si)}")
    band = node_band(a.run, len(actR))
    per_band = {}
    if band is not None:
        say("  per APD band (heart_domain.dat 12-23): repolarization and interval, median difference")
        for b in range(1, 13):
            m = band == b
            if m.sum():
                per_band[b] = dict(nodes=int(m.sum()), repolarization=stats(d_rep[m]), interval=stats(d_ari[m]))
                say(f"    band {b:2d}: {m.sum():7,} nodes, repolarization {per_band[b]['repolarization']['median']:+.1f}"
                    f" ms, interval {per_band[b]['interval']['median']:+.1f} ms")
    say(f"\n3. Rule 4 (log.md section 23, set before the run): the same pass and fail on the six criteria other than "
        f"the T waves: {same}; QRS {dq:+.1f} ms (within {RULE4['qrs_ms']:g}); median lead correlation over 0-130 ms "
        f"{np.median(corr_q):.3f} (at least {RULE4['median_corr']})")
    verdict = ("the first beat's QRS results stand" if holds else
               "the first beat's QRS results do not stand: the initial state changes the depolarization")
    say(f"  {verdict}. The measured first-beat effect on repolarization: QT {'-' if dqt is None else f'{dqt:+.1f} ms'}, "
        f"T checks {sR['rules'].get('t_checks')} -> {sL['rules'].get('t_checks')} of 9, criteria met {sR['met']} -> "
        f"{sL['met']}; repolarization {fm(sr)}")
    rec = dict(script=f"limit_cycle.py {VERSION}", date=time.strftime("%Y-%m-%d %H:%M:%S"), run=a.run,
               reference=a.reference, t0=t_first,
               scores={names[r]: dict(met=S[r]["met"], crit=S[r]["crit"], rules=S[r]["rules"]) for r in S},
               corr_qrs=dict(zip(vt.LEADS, corr_q)), corr_t=dict(zip(vt.LEADS, corr_t)), qrs_difference_ms=dq,
               qt_difference_ms=dqt, activation=sa, repolarization=sr, interval=si, per_band=per_band,
               rule4=dict(same_depolarization_criteria=same, holds=holds, verdict=verdict, limits=RULE4))
    with open(os.path.join(a.out, "compare.json"), "w", encoding="utf-8") as fh:
        json.dump(json.loads(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o))), fh, indent=1)
    try:
        save_compare_png(os.path.join(a.out, "compare_ecg.png"), tR, XR, XL, vt.LEADS, verdict)
    except Exception as e:
        say(f"  (figure not written: {e})")
    say(f"\nwrote compare_report.txt, compare.json, compare_ecg.png in {a.out} ({(time.time() - t0) / 60:.1f} min)")
    write_report(a.out, "compare_report.txt")


def save_compare_png(path, t, XR, XL, names, verdict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(6, 2, figsize=(13, 13), sharex=True)
    for ax, j in zip(axs.T.ravel(), range(12)):
        ax.plot(t, XR[:, j], color="#111111", lw=1.1, label="run_b: first beat from the files' states")
        ax.plot(t, XL[:, j], color="#2a6fbb", lw=1.1, ls="--", label="from the cells' stable states")
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_ylabel(names[j], rotation=0, ha="right", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
    axs[0, 0].legend(fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("time (ms)")
    fig.suptitle(f"run_b against the same beat from the cells' stable states: {verdict}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pace", help="the bands' cells paced to a stable rhythm")
    p.add_argument("--run", default="healthy_01_5pt/run_sept2", help="R28's run folder (its 12 band files)")
    p.add_argument("--bcl", type=float, default=1000.0, help="basic cycle length, ms")
    p.add_argument("--beats", type=int, default=1000)
    p.add_argument("--dt", type=float, default=None, help="ms (default: R28's time step)")
    p.add_argument("--out", default="Purkinje/limit_cycle")
    p.add_argument("--reference-csv", default="~/svmp-src/tests/unitTests/reference_data/ionic_ttp_endo_trajectory.csv")
    p.add_argument("--check-cell", default="healthy_01_5pt/run_full1/ttp_endocardium_parameters.xml")
    c = sub.add_parser("compare", help="a beat from the stable states against run_b")
    c.add_argument("--run", default="Purkinje/run_b_lc")
    c.add_argument("--reference", default="Purkinje/run_b")
    c.add_argument("--t0", type=float, default=None, help="first stimulus, ms (default: from run.json)")
    c.add_argument("--out", default="Purkinje/limit_cycle")
    a = ap.parse_args()
    if a.cmd == "pace":
        cmd_pace(a)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
