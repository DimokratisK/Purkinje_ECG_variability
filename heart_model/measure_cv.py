#!/usr/bin/env python3
"""
measure_cv.py -- conduction speed along and across the fibres in a svMultiPhysics run of the heart, by depth in the
                 wall, and capture of every stimulus point. A check of a heart run: the conductivity itself is
                 calibrated on the slab (make_slab.py, measure_slab_cv.py), not here.

Why the heart cannot set the conductivity (run_cal1, 30 October 2026)
  - At the wall surfaces the no-flux condition turns the wavefront to meet the wall at right angles, so the
    arrival-time gradient lies along the wall and the apparent speed there is too high (across the fibres 0.30 m/s
    at the surface against 0.21 m/s inside). The surface nodes are therefore left out of every fit below.
  - Along the fibres the speed of the real front changes with depth: in the LV about 0.42 m/s near the inner wall,
    0.385 mid-wall and 0.44 near the outer wall (medians of fronts within 25 degrees of the fibre), because there the
    fibres turn on both sides. A slab with straight fibres has no such spread, so it defines the tissue speed.

Reads, from the run folder:
  solver_*.xml             stimulus domains and their Start_time, conductivity, time step, mesh name
  the mesh the XML names   DOMAIN_ID and FIB_DIR
  *_diag.vtu (optional)    from place_stimuli_5pt.py: uvc_transmural and uvc_intraventricular, for the depth table
  <n>-procs/result_*.vtu   the solver's frames (Membrane_potential, TimeValue); reading stops one frame after every
                           node has activated

Method
  1. Activation time of each node: first upward crossing of -20 mV, interpolated linearly between frames
     (the rule of check_activation.py).
  2. Arrival-time gradient at each node off the surface: least-squares quadratic fit of the activation times of the
     nodes within 2.5 mm, surface nodes left out.
  3. Nodes used: off the surface, at least 10 mm from every stimulated node (a front leaving a small source is curved
     and slower), every node of the patch activated, apparent speed 1/|gradient| of 0.05-3 m/s (where two fronts meet
     the gradient falls to zero).
  4. With conductivity D_iso*I + D_aniso*f(x)f, the gradient g of a front satisfies
         v_f^2 (f.g)^2 + v_t^2 (|g|^2 - (f.g)^2) = 1        (f: fibre direction; mm/ms = m/s)
     v_f and v_t are fitted by robust least squares: over all nodes used, and separately by depth in the wall.
  Tested on synthetic activation with known speeds and this heart's fibres, sampled every 2 ms: v_f within 3% in
  every depth row; v_t within +2% in the outer LV rows, 5-10% high mid-wall (the patch spans turning fibres) and 7%
  low in the thin RV wall.

Writes (to --outdir, default the run folder)
  cv_report.txt   capture, speeds overall and by depth, speed against fibre angle, ratios to --reference
  cv_fit.png      apparent speed against fibre angle (left) and v_f, v_t by depth (right)
  cv_map.vtu      activation_ms, speed_m_s (nodes used), used_in_fit, for ParaView

Usage
  python output/pipeline/measure_cv.py healthy_01_5pt/run_full1
  python output/pipeline/measure_cv.py healthy_01_5pt/run_full1 --reference 0.6 0.3
"""
import argparse
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def read_xml(path):
    raw = open(path, encoding="utf-8").read()
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", raw, flags=re.S).encode("utf-8"))
    g = root.find("GeneralSimulationParameters")
    doms = {}
    for d in root.find("Add_equation").findall("Domain"):
        st = d.find("Stimulus")
        doms[int(d.get("id"))] = dict(iso=float(d.findtext("Isotropic_conductivity")),
                                      aniso=float(d.findtext("Anisotropic_conductivity")),
                                      start=float(st.findtext("Start_time")) if st is not None else None,
                                      name=f"domain {d.get('id')}")
    for i, c in re.findall(r'<Domain\s+id="(\d+)"\s*>\s*<!--(.*?)-->', raw, re.S):
        if int(i) in doms:
            doms[int(i)]["name"] = c.strip().split(" (")[0].split(",")[0].strip()
    return dict(path=path, dt=float(g.findtext("Time_step_size")), steps=int(g.findtext("Number_of_time_steps")),
                save=int(g.findtext("Increment_in_saving_VTK_files")),
                mesh=root.find("Add_mesh").findtext("Mesh_file_path").strip(), domains=doms)


def pick_xml(run, explicit):
    if explicit:
        return explicit
    c = sorted(glob.glob(os.path.join(run, "solver_*.xml")))
    if len(c) != 1:
        c = [x for x in sorted(glob.glob(os.path.join(run, "*.xml")))
             if not os.path.basename(x).startswith("ttp_") and "_domains" not in os.path.basename(x)]
    if len(c) != 1:
        sys.exit(f"{run}: expected one solver XML, found {[os.path.basename(x) for x in c]} (give it with --xml)")
    return c[0]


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


def find_frames(run):
    for d in sorted(x for x in glob.glob(os.path.join(run, "*-procs")) if os.path.isdir(x)):
        fr = glob.glob(os.path.join(d, "result_*.vtu"))
        if fr:
            return d, sorted(fr, key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))
    return None, []


def activation_times(frames, P, dt, thr, t_max):
    """First upward crossing of thr at each node, interpolated linearly between frames; stops one frame after every
    node has activated."""
    t_act = np.full(len(P), np.nan)
    v_prev = t_prev = perm = None
    times = []
    done = False
    for k, f in enumerate(frames):
        g = read_vtu(f, cell_arrays=False)
        tv = g.GetFieldData().GetArray("TimeValue")
        t = float(vtk_to_numpy(tv).ravel()[0]) if tv is not None else \
            int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt
        if t > t_max + 1e-9:
            break
        if perm is None:
            Q = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
            if len(Q) == len(P) and np.allclose(Q, P, atol=1e-3):
                perm = np.arange(len(P))
            else:
                dist, perm = cKDTree(Q).query(P)
                say(f"  frames mapped onto the mesh by nearest node (largest distance {dist.max():.2g} mm)")
        v = vtk_to_numpy(g.GetPointData().GetArray("Membrane_potential")).astype(float)[perm]
        if v_prev is None:
            t_act[v >= thr] = t
        else:
            up = np.isnan(t_act) & (v_prev < thr) & (v >= thr)
            t_act[up] = t_prev + (thr - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
        v_prev, t_prev = v, t
        times.append(t)
        if k % 10 == 9:
            print(f"    read {os.path.basename(f)}: t {t:g} ms, {np.isfinite(t_act).mean() * 100:.1f}% of nodes activated",
                  flush=True)
        if done:
            break
        done = bool(np.isfinite(t_act).all())
    return t_act, np.array(times)


def node_fibres(T, fib, n):
    """Principal direction of the fibres of the tets around each node (f and -f are the same fibre)."""
    S = np.zeros((n, 3, 3))
    ff = np.einsum("ij,ik->ijk", fib, fib)
    for k in range(4):
        np.add.at(S, T[:, k], ff)
    return np.linalg.eigh(S)[1][:, :, 2]


def boundary_nodes(T):
    """Nodes on the surface of a tetrahedral mesh (on faces that belong to one tetrahedron only)."""
    F = np.sort(np.vstack([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), axis=1)
    _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
    return np.unique(F[cnt[inv.ravel()] == 1])


def local_gradients(P, t_act, radius, sel, nb_ok, chunk=15000):
    """Quadratic least-squares fit of the activation time around each node in sel, over the nodes within radius
    for which nb_ok is true. Returns the gradient at the node and whether every such node is activated."""
    sub = np.where(nb_ok)[0]
    tree = cKDTree(P[sub])
    n = len(P)
    g = np.full((n, 3), np.nan)
    complete = np.zeros(n, bool)
    idx = np.where(sel)[0]
    for c0 in range(0, len(idx), chunk):
        ii = idx[c0:c0 + chunk]
        m = len(ii)
        nb = [sub[np.asarray(x, dtype=np.int64)] for x in tree.query_ball_point(P[ii], radius, workers=-1)]
        lens = np.array([len(x) for x in nb])
        rows = np.repeat(np.arange(m), lens)
        cols = np.concatenate(nb) if len(nb) else np.zeros(0, np.int64)
        okc = np.isfinite(t_act[cols])
        complete[ii] = (np.bincount(rows, weights=okc, minlength=m) == lens) & (lens >= 25)
        rows, cols = rows[okc], cols[okc]
        d = (P[cols] - P[ii[rows]]) / radius
        phi = [np.ones(len(rows)), d[:, 0], d[:, 1], d[:, 2], d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2,
               d[:, 0] * d[:, 1], d[:, 0] * d[:, 2], d[:, 1] * d[:, 2]]
        y = t_act[cols] - t_act[ii[rows]]
        A = np.zeros((m, 10, 10))
        b = np.zeros((m, 10))
        for p in range(10):
            b[:, p] = np.bincount(rows, weights=phi[p] * y, minlength=m)
            for q in range(p, 10):
                A[:, p, q] = A[:, q, p] = np.bincount(rows, weights=phi[p] * phi[q], minlength=m)
        good = complete[ii].copy()
        if not good.any():
            continue
        good[good] = np.linalg.cond(A[good]) < 1e7
        sol = np.full((m, 10), np.nan)
        sol[good] = np.linalg.solve(A[good], b[good][..., None])[..., 0]
        g[ii] = sol[:, 1:4] / radius
    return g, complete


def fit_speeds(g, f, n_boot=0):
    """Robust least squares (Huber weights) for v_f^2 (f.g)^2 + v_t^2 (|g|^2 - (f.g)^2) = 1."""
    gf2 = np.einsum("ij,ij->i", g, f) ** 2
    gt2 = np.maximum(np.einsum("ij,ij->i", g, g) - gf2, 0.0)
    X = np.c_[gf2, gt2]

    def solve(X):
        sol = np.linalg.lstsq(X, np.ones(len(X)), rcond=None)[0]
        for _ in range(20):
            r = X @ sol - 1.0
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
            u = np.abs(r) / (1.345 * s)
            sw = np.sqrt(np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12)))
            sol = np.linalg.lstsq(X * sw[:, None], sw, rcond=None)[0]
        return sol

    sol = solve(X)
    vf, vt = np.sqrt(np.maximum(sol, 1e-12))
    out = dict(vf=float(vf), vt=float(vt), n=len(X), cos=np.sqrt(gf2 / np.maximum(gf2 + gt2, 1e-30)),
               speed=1.0 / np.sqrt(gf2 + gt2), med_abs_res=float(np.median(np.abs(X @ sol - 1.0))))
    if n_boot:
        rng = np.random.default_rng(0)
        boot = np.array([np.sqrt(np.maximum(solve(X[rng.integers(0, len(X), len(X))]), 1e-12))
                         for _ in range(n_boot)])
        out.update(sd_vf=float(boot[:, 0].std()), sd_vt=float(boot[:, 1].std()))
    return out


def normal_speed(c, vf, vt):
    """Speed of a front whose normal makes an angle with |cos| = c to the fibre: sqrt(vf^2 c^2 + vt^2 (1 - c^2))."""
    return np.sqrt(vf ** 2 * c ** 2 + vt ** 2 * (1 - c ** 2))


def save_map(m, t_act, sp, keep, path):
    out = vtk.vtkUnstructuredGrid()
    out.SetPoints(m.GetPoints())
    out.SetCells(vtk.VTK_TETRA, m.GetCells())
    for name, arr in (("activation_ms", t_act), ("speed_m_s", np.where(keep, sp, np.nan)),
                      ("used_in_fit", keep.astype(np.int32))):
        va = numpy_to_vtk(np.ascontiguousarray(arr), deep=True)
        va.SetName(name)
        out.GetPointData().AddArray(va)
    dom = numpy_to_vtk(vtk_to_numpy(m.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32).copy(), deep=True)
    dom.SetName("DOMAIN_ID")
    out.GetCellData().AddArray(dom)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(out)
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()                       # data inline, no <AppendedData>: every ParaView opens it
    if not w.Write():
        print(f"  could not write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("run", help="run folder (solver XML, mesh, *-procs frames)")
    ap.add_argument("--reference", type=float, nargs=2, default=(0.6, 0.3), metavar=("ALONG", "ACROSS"),
                    help="speeds to compare with, m/s (default the targets 0.6 0.3; or the slab's)")
    ap.add_argument("--xml", default=None, help="the solver XML, if the run folder holds more than one")
    ap.add_argument("--threshold", type=float, default=-20.0, help="activation threshold, mV (default -20)")
    ap.add_argument("--radius", type=float, default=2.5, help="patch radius for the gradient, mm (default 2.5)")
    ap.add_argument("--exclude-mm", type=float, default=10.0, help="distance kept from every stimulated node, mm")
    ap.add_argument("--t-max", type=float, default=1e9, help="ignore frames after this time, ms")
    ap.add_argument("--outdir", default=None, help="where the report, figure and map go (default: the run folder)")
    a = ap.parse_args()
    run = a.run
    outdir = a.outdir or run
    os.makedirs(outdir, exist_ok=True)
    say("measure_cv.py: conduction speed in the heart run, by depth in the wall (a check; the conductivity is "
        "calibrated on the slab)")
    x = read_xml(pick_xml(run, a.xml))
    stim = {i: d for i, d in x["domains"].items() if d["start"] is not None}
    tissue = {i: d for i, d in x["domains"].items() if d["start"] is None}
    d1 = x["domains"][min(tissue or x["domains"])]
    conds = {(d["iso"], d["aniso"]) for d in x["domains"].values()}
    say(f"\nRun {run}")
    say(f"  {os.path.basename(x['path'])}: dt {x['dt']:g} ms x {x['steps']} steps, a frame every {x['save']} steps; "
        f"conductivity isotropic {d1['iso']:g}, anisotropic {d1['aniso']:g} mm2/ms"
        + ("" if len(conds) == 1 else f" (WARNING: {len(conds)} different conductivities in the domains)"))
    mpath = os.path.join(run, x["mesh"])
    m = read_vtu(mpath)
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    T = vtk_to_numpy(m.GetCells().GetConnectivityArray()).astype(np.int64)
    if len(T) != 4 * m.GetNumberOfCells():
        sys.exit(f"{mpath}: expected a mesh of tetrahedra only")
    T = T.reshape(-1, 4)
    dom = vtk_to_numpy(m.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    fib = vtk_to_numpy(m.GetCellData().GetArray("FIB_DIR")).astype(float)
    fib /= np.maximum(np.linalg.norm(fib, axis=1), 1e-12)[:, None]
    fdir, frames = find_frames(run)
    if not frames:
        sys.exit(f"{run}: no result_<step>.vtu frames in a *-procs folder")
    say(f"  mesh {x['mesh']}: {len(P):,} nodes, {len(T):,} tetrahedra; {len(frames)} frames in "
        f"{os.path.relpath(fdir, run)}/")
    t_act, times = activation_times(frames, P, x["dt"], a.threshold, a.t_max)
    if len(times) < 2:
        sys.exit(f"{run}: fewer than two frames up to --t-max {a.t_max:g} ms")
    t_last = float(times[-1])
    gaps = np.diff(times)
    act = np.isfinite(t_act)
    say(f"  frames read from {times[0]:g} to {t_last:g} ms"
        + (f" (WARNING: uneven spacing, {gaps.min():g} to {gaps.max():g} ms)" if gaps.max() - gaps.min() > 1e-6
           else f", every {gaps[0]:g} ms") + f"; activated: {100 * act.mean():.1f}% of the nodes, the last at "
        f"{np.nanmax(t_act):.1f} ms")

    # ---- capture
    frame_dt = float(np.median(gaps))
    say("  capture of the stimulus points (captured = the block's nodes activated within 3 ms of the pulse start, plus "
        "one frame interval):")
    stim_nodes = np.zeros(len(P), bool)
    for i, d in sorted(stim.items()):
        nodes = np.unique(T[dom == i])
        stim_nodes[nodes] = True
        ta = t_act[nodes]
        med = float(np.nanmedian(ta)) if np.isfinite(ta).any() else np.nan
        limit = d["start"] + 3.0 + frame_dt
        ok = bool(np.isfinite(med) and med <= limit)
        say(f"    {'captured    ' if ok else 'NOT CAPTURED'} domain {i:2d} {d['name']:8s}: pulse at {d['start']:g} ms, "
            f"its {len(nodes)} nodes activated at {med:.1f} ms (median; limit {limit:.1f} ms)")
    if not stim:
        say("    no stimulus domain in the XML")

    # ---- gradients off the surface
    surf = np.zeros(len(P), bool)
    surf[boundary_nodes(T)] = True
    dsurf = cKDTree(P[surf]).query(P, workers=-1)[0]
    dstim = cKDTree(P[stim_nodes]).query(P, workers=-1)[0] if stim_nodes.any() else np.full(len(P), np.inf)
    fn = node_fibres(T, fib, len(P))
    base = act & ~surf & (dstim >= a.exclude_mm) & (t_act <= t_last - 4.0)
    print(f"  arrival-time gradients at {int(base.sum()):,} nodes ...", flush=True)
    g, complete = local_gradients(P, t_act, a.radius, base, ~surf)
    with np.errstate(divide="ignore", invalid="ignore"):
        sp = 1.0 / np.linalg.norm(g, axis=1)
    keep = base & complete & np.isfinite(sp) & (sp > 0.05) & (sp < 3.0)
    say(f"  nodes used: {int(keep.sum()):,} (activated, off the wall surface, >= {a.exclude_mm:g} mm from every "
        f"stimulated node, every node within {a.radius:g} mm activated, apparent speed 0.05-3 m/s)")
    if keep.sum() < 1000:
        sys.exit("  too few nodes for a fit: the run must cover more time")
    fit = fit_speeds(g[keep], fn[keep], n_boot=30)
    ra, rc = a.reference
    say(f"\n  ALL NODES USED: along the fibres {fit['vf']:.3f} m/s, across {fit['vt']:.3f} m/s "
        f"(+/- {fit['sd_vf']:.4f} / {fit['sd_vt']:.4f}); {fit['vf'] / ra:.2f} x and {fit['vt'] / rc:.2f} x the reference "
        f"{ra:g} / {rc:g}")

    # ---- by depth
    tm = iv = None
    for dg in sorted(glob.glob(os.path.join(run, "*_diag.vtu"))):
        dd = read_vtu(dg)
        if dd.GetNumberOfPoints() != len(P):
            continue
        a1, a2 = dd.GetPointData().GetArray("uvc_transmural"), dd.GetPointData().GetArray("uvc_intraventricular")
        if a1 is not None and a2 is not None:
            tm, iv = vtk_to_numpy(a1), vtk_to_numpy(a2)
            break
    rows = []
    if tm is not None:
        lv = iv < 0
        for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
            rows.append((f"LV wall {lo:.1f}-{min(hi, 1):.1f} (0 inner, 1 outer)", keep & lv & (tm >= lo) & (tm < hi)))
        rows.append(("RV wall", keep & ~lv))
        say("\n  by depth (uvc_transmural from the diag mesh):")
    else:
        say("\n  by depth (distance to the nearest wall surface; no diag mesh with uvc_transmural):")
        for lo, hi in ((0.3, 1.5), (1.5, 3.0), (3.0, 99.0)):
            rows.append((f"{lo:g}-{hi:g} mm under the surfaces" if hi < 99 else f">= {lo:g} mm under the surfaces",
                         keep & (dsurf >= lo) & (dsurf < hi)))
    say(f"    {'nodes':46s} {'along':>7s} {'across':>7s}   nodes")
    depth = []
    for lab, s in rows:
        if s.sum() < 300:
            say(f"    {lab:46s} too few nodes ({int(s.sum())})")
            continue
        f = fit_speeds(g[s], fn[s])
        depth.append((lab, f["vf"], f["vt"], int(s.sum())))
        say(f"    {lab:46s} {f['vf']:7.3f} {f['vt']:7.3f}   {int(s.sum()):,}")
    say("    (on synthetic activation with known speeds and this heart's fibres, this table read along the fibres within "
        "3% in every row;\n     across the fibres +1 to +2% in the outer LV rows, +5 to +10% mid-wall where the patch "
        "spans turning fibres, -7% in the thin RV wall)")

    # ---- speed by angle
    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(fit["cos"], bins) - 1, 0, 9)
    table = []
    say("\n  |cos(front normal, fibre)|   median apparent speed   fitted curve   nodes")
    for b in range(10):
        q = which == b
        if q.sum() >= 30:
            c = 0.5 * (bins[b] + bins[b + 1])
            table.append((c, float(np.median(fit["speed"][q])), float(normal_speed(c, fit["vf"], fit["vt"])),
                          int(q.sum())))
            say(f"     {c:4.2f}                       {table[-1][1]:.3f}                  {table[-1][2]:.3f}     "
                f"{table[-1][3]:,}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[3, 2]))
        sub = np.random.default_rng(0).choice(len(fit["cos"]), min(15000, len(fit["cos"])), replace=False)
        ax.scatter(fit["cos"][sub], fit["speed"][sub], s=1, alpha=0.12, color="tab:blue", rasterized=True)
        c = np.linspace(0, 1, 101)
        ax.plot(c, normal_speed(c, fit["vf"], fit["vt"]), lw=2, color="tab:blue",
                label=f"fit: {fit['vf']:.3f} / {fit['vt']:.3f} m/s")
        ax.plot([q[0] for q in table], [q[1] for q in table], "o", ms=5, mfc="white", mec="tab:blue", label="medians")
        ax.plot(c, normal_speed(c, ra, rc), "k--", lw=1, label=f"reference {ra:g} / {rc:g}")
        ax.set_xlabel("|cos| of the angle between the front normal and the fibre  (0 = across, 1 = along)")
        ax.set_ylabel("apparent speed 1/|grad t|  (m/s)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.3 * max(fit["vf"], ra))
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title(f"{os.path.basename(os.path.normpath(run))}: front speed against fibre angle", fontsize=10)
        if depth:
            yy = np.arange(len(depth))[::-1]
            ax2.plot([d[1] for d in depth], yy, "o", color="tab:red", label="along the fibres")
            ax2.plot([d[2] for d in depth], yy, "s", color="tab:green", label="across the fibres")
            ax2.axvline(ra, color="tab:red", ls=":", lw=1)
            ax2.axvline(rc, color="tab:green", ls=":", lw=1)
            ax2.set_yticks(yy)
            ax2.set_yticklabels([d[0] for d in depth], fontsize=7)
            ax2.set_xlabel("fitted speed (m/s); dotted: reference")
            ax2.set_xlim(0, 1.2 * max(max(d[1] for d in depth), ra))
            ax2.legend(fontsize=8, loc="lower right")
            ax2.set_title("by depth in the wall", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "cv_fit.png"), dpi=120)
        plt.close(fig)
        say(f"\n  wrote {os.path.join(outdir, 'cv_fit.png')}")
    except Exception as exc:                                   # the figure is optional
        say(f"\n  figure not drawn: {exc}")
    save_map(m, t_act, sp, keep, os.path.join(outdir, "cv_map.vtu"))
    say(f"  wrote {os.path.join(outdir, 'cv_map.vtu')} (activation_ms, speed_m_s at the nodes used, used_in_fit)")
    with open(os.path.join(outdir, "cv_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"  wrote {os.path.join(outdir, 'cv_report.txt')}")


if __name__ == "__main__":
    main()
