#!/usr/bin/env python3
"""
check_activation.py -- score the activation sequence of a svMultiPhysics run from its VTK frames.

Reads the result frames (e.g. 3-procs/result_005.vtu ...), takes each node's activation time as its first
upward crossing of -20 mV (linear interpolation between frames), and maps the nodes onto the diagnostic mesh
written by place_stimuli_sweep.py (ventricles_coarse_sweep_diag.vtu, or the fast-layer one), which carries
the UVCs, the planned endocardial times (t_plan_ms), the band, the root nodes and the DOMAIN_IDs -- or by
place_stimuli_cranford.py (ventricles_coarse_cranford12_diag.vtu), which carries every stimulus site with its
own Start_time (site_id, start_time_ms). With that diag every site is checked and the inner-wall section is
skipped (there is no planned map).

Reports (handover "Post-run checks"):
  1  Capture: each root node activates by its Start_time + 5 ms, every node within 7 mm of it by + 25 ms.
     Cranford diag: each site node by its Start_time + 5 ms, every node within 3 mm of it by + 20 ms (no fast
     layer: 3 mm across the fibres takes ~17 ms). A regional site 7 mm from its seed can be rescued by the
     seed's wave, so the S sites (16 mm apart) and the RV sites (5 ms after the LV) are the clean capture tests.
  2  Early sites: the LV nodes active in the first 5 ms lie within 10 mm of an LV root (Durrer: three LV
     areas at 0-5 ms; the handover's "first 5% of LV nodes" was written for 9 LV sites and is reported
     for information); the RV free wall starts within 10 mm of RAIW, 5-10 ms after LV onset.
  3  Late sites: the last 5% of nodes lie in the posterobasal LV (LV, z > 0.67, from the inferior junction
     round toward the lateral wall) or the RV base and outflow (RV, z > 0.8). Pass if at least 80% do.
  +  Inner-wall timing against the plan (LV inner wall, RV free wall, septum's RV face). For the timed
     sweep this shows whether every group fired on time (late nodes = missed capture). For a fast-layer run
     it measures the speed along the layer: robust slope of actual vs planned time, speed = plan / slope.
  +  Speed through the walls: median 1/|grad t| over tetrahedra of the LV and RV free walls that touch no
     stimulated or fast-layer cell (septum left out: fronts from both sides meet there).
  +  Total activation time (cross-check for the QRS duration) and any node that never activated.
Writes activation_map.vtu (activation time, actual minus planned time, per-tet speed) for ParaView, and
activation_report.txt.

Usage:
    python check_activation.py 3-procs --diag ventricles_coarse_sweep_diag.vtu
    python check_activation.py 3-procs --diag ventricles_coarse_endolayer_diag.vtu --dt 0.1 --t-max 200
    python check_activation.py 3-procs --diag ventricles_coarse_cranford12_diag.vtu --dt 0.05
    python check_activation.py 3-procs --diag healthy01_cranford12_diag.vtu --dt 0.1 --t-max 250

The diag's field data give the stimulus domains (site_domains; every other DOMAIN_ID is tissue) and the sign of
uvc_rotational on the anterior wall (rotational_anterior_sign; Strocchi 2020 meshes +, Rodero 2021 meshes -).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

ROOT_NAMES = {1: "S", 2: "LASW", 3: "LPIW", 4: "RAIW"}


class Report:
    def __init__(self):
        self.lines, self.checks = [], []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def check(self, name, ok, detail):
        self.checks.append((name, ok))
        self(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def read_mesh(path):
    try:
        import pyvista as pv
        g = pv.read(path)
        pts = np.asarray(g.points, float)
        cells = (np.asarray(g.cells).reshape(-1, 5)[:, 1:]
                 if g.n_cells and np.all(np.asarray(g.celltypes) == 10) else None)
        return g, pts, cells
    except ImportError:
        import meshio
        mm = meshio.read(path)
        tets = next(c.data for c in mm.cells if c.type == "tetra")
        return mm, np.asarray(mm.points, float), np.asarray(tets)


def point_array(obj, name):
    pdata = obj.point_data
    return np.asarray(pdata[name], float).ravel()


def point_names(obj):
    return list(obj.point_data.keys())


def find_frames(folder):
    pat = re.compile(r"^([A-Za-z]+)_(\d+)\.(p?vtu)$")
    found = {}
    for f in glob.glob(os.path.join(folder, "*.*vtu")):
        mm = pat.match(os.path.basename(f))
        if mm:
            found.setdefault(mm.group(3), []).append((int(mm.group(2)), f))
    kind = "pvtu" if "pvtu" in found else "vtu"
    return sorted(found.get(kind, []))


def tet_gradients(P, tets, t):
    """Gradient of a P1 field t on each tetrahedron; NaN where any node value is NaN."""
    x0 = P[tets[:, 0]]
    A = np.stack([P[tets[:, 1]] - x0, P[tets[:, 2]] - x0, P[tets[:, 3]] - x0], axis=1)
    b = np.stack([t[tets[:, 1]] - t[tets[:, 0]], t[tets[:, 2]] - t[tets[:, 0]],
                  t[tets[:, 3]] - t[tets[:, 0]]], axis=1)
    ok = np.all(np.isfinite(b), axis=1) & (np.abs(np.linalg.det(A)) > 1e-12)
    g = np.full((len(tets), 3), np.nan)
    if ok.any():
        g[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="3-procs")
    ap.add_argument("--diag", default="ventricles_coarse_sweep_diag.vtu")
    ap.add_argument("--dt", type=float, default=0.1, help="solver time step, ms (frame time = step x dt)")
    ap.add_argument("--frame-dt", type=float, default=None,
                    help="only if the file numbers count frames instead of time steps: ms between frames")
    ap.add_argument("--t-max", type=float, default=200.0, help="read frames up to this time, ms")
    ap.add_argument("--threshold", type=float, default=-20.0, help="activation threshold, mV")
    ap.add_argument("--vm", default=None, help="name of the membrane-potential array (auto if omitted)")
    ap.add_argument("--t0", type=float, default=1.0, help="Start_time of the earliest stimulus, ms")
    ap.add_argument("--rv-delay", type=float, default=5.0, help="RAIW fires this long after the LV roots, ms")
    ap.add_argument("--v-plan", type=float, default=1.33, help="inner-wall speed of the plan, m/s")
    ap.add_argument("--step", type=float, default=3.5, help="firing step of the sweep, ms (timing tolerance)")
    ap.add_argument("--cv-max", type=float, default=300.0, help="drop tets faster than this, cm/s")
    ap.add_argument("--out", default="activation_map.vtu")
    a = ap.parse_args()
    rep = Report()

    frames = find_frames(a.folder)
    if not frames:
        sys.exit(f"no result_<step>.vtu / .pvtu frames in '{a.folder}'")
    if a.frame_dt is not None:                            # file numbers are frame counters, not steps
        frames = [(i + 1, f) for i, (s, f) in enumerate(frames)]
        a.dt = a.frame_dt
    gap = int(np.median(np.diff([s for s, _ in frames]))) if len(frames) > 1 else 1
    frames = [(s, f) for s, f in frames if s * a.dt <= a.t_max + 1e-9]
    rep(f"check_activation.py | {len(frames)} frames from {a.folder}, one every {gap} steps = {gap * a.dt:g} ms "
        f"(up to {a.t_max:g} ms) | threshold {a.threshold:g} mV")
    if gap == 1 and a.frame_dt is None and a.dt < 0.5:
        rep("  WARNING: file numbers advance by 1. If they count frames rather than time steps, rerun with "
            "--frame-dt <ms between frames>.")

    diag, P, tets = read_mesh(a.diag)
    site_mode = "site_id" in point_names(diag) and "start_time_ms" in point_names(diag)
    need = ["uvc_longitudinal", "uvc_rotational", "uvc_intraventricular"] + \
        (["site_id", "start_time_ms"] if site_mode else ["t_plan_ms", "band", "root_id"])
    miss = [n for n in need if n not in point_names(diag)]
    if miss:
        sys.exit(f"{a.diag} lacks point arrays {miss}; pass the *_diag.vtu written by place_stimuli_sweep.py "
                 "or place_stimuli_cranford.py")
    z = point_array(diag, "uvc_longitudinal")
    rot = point_array(diag, "uvc_rotational")
    s_ant = 1.0          # sign of uvc_rotational on the anterior LV wall (diag field data; +1 = Strocchi 2020)
    itv = point_array(diag, "uvc_intraventricular")
    if site_mode:
        site_id = point_array(diag, "site_id").astype(int)
        t_start = point_array(diag, "start_time_ms")
        t_plan = np.full(len(P), np.nan)
        band = np.zeros(len(P), int)
        root_id = np.zeros(len(P), int)
        site_names = {}
        try:
            fd = diag.field_data
            site_names = {int(d): str(n) for n, d in zip(fd["site_names"], fd["site_domains"])}
        except Exception:
            pass
        try:
            s_ant = float(np.asarray(diag.field_data["rotational_anterior_sign"]).ravel()[0])
        except Exception:
            pass
        a.t0 = float(np.nanmin(t_start[site_id > 0]))
        rep(f"diag from place_stimuli_cranford.py: {int((site_id > 0).sum())} sites, first Start_time {a.t0:g} ms")
    else:
        t_plan = point_array(diag, "t_plan_ms")
        band = point_array(diag, "band").astype(int)
        root_id = point_array(diag, "root_id").astype(int)
    sept = point_array(diag, "septum_rv_face").astype(bool) if "septum_rv_face" in point_names(diag) \
        else np.zeros(len(P), bool)
    dom = np.asarray(diag.cell_data["DOMAIN_ID"]).astype(int).ravel()
    chamber = np.asarray(diag.cell_data["chamber"]).astype(int).ravel() if "chamber" in diag.cell_data \
        else np.where(dom == 2, 2, 1)
    npt = len(P)
    rot = s_ant * rot    # from here on: anterior = +
    rep(f"  uvc_rotational sign: anterior LV wall is {'+' if s_ant > 0 else '-'} in this mesh; angles below use "
        "anterior = +")
    site_cells = np.isin(dom, list(site_names)) if site_names else dom >= 3

    # ---------------------------------------------------------------- activation times from the frames
    first, fpts, _ = read_mesh(frames[0][1])
    vname = a.vm
    if vname is None:
        names = point_names(first)
        vname = next((n for n in names if n == "Membrane_potential"), None) or \
            next((n for n in names if "potential" in n.lower() or n.lower() in ("vm", "v")), None)
        if vname is None:
            sys.exit(f"no membrane-potential array among {names}; pass --vm")
    if len(fpts) == npt and np.allclose(fpts, P, atol=1e-6):
        perm = np.arange(npt)
        rep(f"frames share the diagnostic mesh's node order ({npt:,} nodes) | potential array '{vname}'")
    else:
        from scipy.spatial import cKDTree
        dist, perm = cKDTree(fpts).query(P)
        rep(f"frames mapped to the diagnostic mesh by nearest node: median {np.median(dist):.3g} mm, "
            f"max {dist.max():.3g} mm | potential array '{vname}'")
        if dist.max() > 0.5:
            rep("  WARNING: some nodes are > 0.5 mm from any frame node -- is this the right diag mesh?")

    act = np.full(npt, np.nan)
    prev_t, prev_v = None, None
    for s, f in frames:
        obj = first if f == frames[0][1] else read_mesh(f)[0]
        v = point_array(obj, vname)[perm]
        tk = s * a.dt
        if prev_v is None:
            act[v >= a.threshold] = tk
        else:
            up = np.isnan(act) & (prev_v < a.threshold) & (v >= a.threshold)
            frac = (a.threshold - prev_v[up]) / np.maximum(v[up] - prev_v[up], 1e-9)
            act[up] = prev_t + frac * (tk - prev_t)
        prev_t, prev_v = tk, v
    done = np.isfinite(act)
    rep(f"activated nodes: {done.sum():,}/{npt:,} ({100 * done.mean():.1f}%) by {frames[-1][0] * a.dt:g} ms")
    if (~done).any():
        zz = z[~done]
        rep(f"  never activated: {int((~done).sum()):,} nodes, uvc z {np.percentile(zz, 5):.2f}-"
            f"{np.percentile(zz, 95):.2f} (5-95%), LV {int(((~done) & (itv < 0)).sum()):,} / "
            f"RV {int(((~done) & (itv > 0)).sum()):,}")

    lv_node = itv < 0
    rv_node = itv > 0
    rel = act - a.t0
    rep("\nTotal activation (QRS cross-check)")
    if done.any():
        rep(f"  last node {np.nanmax(rel):.1f} ms after the first stimulus; 99% by {np.nanpercentile(rel, 99):.1f}"
            f" ms, 95% by {np.nanpercentile(rel, 95):.1f} ms | LV last {np.nanmax(rel[lv_node]):.1f} ms, "
            f"RV last {np.nanmax(rel[rv_node]):.1f} ms")

    # ---------------------------------------------------------------- roots and check 1
    roots = []
    if site_mode:
        for k in np.where(site_id > 0)[0]:
            d = int(site_id[k])
            roots.append(dict(i=d, name=site_names.get(d, f"site{d}"), node=int(k), start=float(t_start[k])))
        roots.sort(key=lambda r: r["i"])
        cap_r, cap_ms = 3.0, 20.0
    else:
        for i in sorted(set(root_id[root_id > 0])):
            k = int(np.where(root_id == i)[0][0])
            roots.append(dict(i=i, name=ROOT_NAMES.get(i, f"root{i}"), node=k,
                              start=a.t0 + (a.rv_delay if ROOT_NAMES.get(i) == "RAIW" else 0.0)))
        cap_r, cap_ms = 7.0, 25.0
    for r in roots:
        r["rv"] = (r["start"] > a.t0 + 1e-6) if site_mode else (r["name"] == "RAIW")
    rep("\nCheck 1 -- capture at the " + ("stimulus sites" if site_mode else "roots"))
    ok1, bits = True, []
    for r in roots:
        k = r["node"]
        near = np.linalg.norm(P - P[k], axis=1) <= cap_r
        t_root = act[k]
        t_near = np.nanmax(act[near]) if np.isfinite(act[near]).all() else np.inf
        good = (t_root <= r["start"] + 5.0) and (t_near <= r["start"] + cap_ms)
        ok1 &= bool(good)
        bits.append(f"{r['name']} node {t_root - r['start']:+.1f} ms, {cap_r:g} mm ring by {t_near - r['start']:+.1f} ms"
                    + ("" if good else " <-- FAIL"))
    if site_mode:
        for b in bits:
            rep("  " + b)
    rep.check(f"1 capture (site by Start+5 ms, {cap_r:g} mm around it by Start+{cap_ms:g} ms)", ok1,
              "all sites" if site_mode and ok1 else ("see above" if site_mode else "; ".join(bits)))

    # ---------------------------------------------------------------- check 2
    rep("\nCheck 2 -- early sites")
    lv_roots = [r for r in roots if not r["rv"]]
    rv_roots = [r for r in roots if r["rv"]]
    lv_ok = lv_node & done
    lv_onset = float(np.nanmin(act[lv_ok]))
    # Durrer: LV activation starts in a few areas during the first 5 ms. (The handover's "first 5% of LV nodes"
    # was written for 9 LV sites; 3 roots cannot hold 5% of the LV within 10 mm, so the 5 ms window is used.)
    early_lv = lv_ok & (act <= lv_onset + 5.0)
    if lv_roots:
        d_lv = np.min(np.stack([np.linalg.norm(P - P[r["node"]], axis=1) for r in lv_roots]), axis=0)
        frac_e = float(np.mean(d_lv[early_lv] <= 10.0))
        frac_5 = float(np.mean(d_lv[lv_ok & (act <= np.nanpercentile(act[lv_ok], 5))] <= 10.0))
    else:
        frac_e = frac_5 = 0.0
    rv_fw = rv_node & done & ~sept
    ok2 = frac_e >= 0.95
    det = [f"{100 * frac_e:.0f}% of the {int(early_lv.sum()):,} LV nodes active in the first 5 ms lie within 10 mm "
           f"of an LV {'site' if site_mode else 'root'} (first 5% of LV nodes: {100 * frac_5:.0f}%)"]
    if rv_roots and rv_fw.any():
        rv_first = rv_fw & (act <= np.nanmin(act[rv_fw]) + 1.0)
        d_rv = np.min(np.stack([np.linalg.norm(P[rv_first] - P[r["node"]], axis=1) for r in rv_roots]), axis=0)
        lag = float(np.nanmin(act[rv_fw]) - lv_onset)
        ok_rv = (np.median(d_rv) <= 10.0) and (5.0 - 0.5 <= lag <= 10.0 + 0.5)
        ok2 &= bool(ok_rv)
        det.append(f"RV free wall starts {lag:.1f} ms after LV onset, {np.median(d_rv):.1f} mm from "
                   + ("an RV site" if site_mode else "RAIW"))
    rep.check("2 early sites", ok2, "; ".join(det))

    # ---------------------------------------------------------------- check 3
    rep("\nCheck 3 -- late sites")
    if sept.any():
        s_lo, s_hi = np.percentile(rot[sept], [5, 95])
    else:
        s_lo, s_hi = -1.2, 1.4
    late = done & (act >= np.nanpercentile(act[done], 95))
    pb_lv = lv_node & (z > 0.67) & (rot < s_lo)
    rv_base = rv_node & (z > 0.8)
    lv_base_other = lv_node & (z > 0.67) & ~pb_lv
    frac_l = float(np.mean((pb_lv | rv_base)[late]))
    rep(f"  septum spans LV angles {s_lo:+.2f} to {s_hi:+.2f} rad (anterior = +; septum RV face, 5-95%); "
        "posterobasal LV = "
        f"z > 0.67 and angle < {s_lo:+.2f}")
    rep(f"  last 5% of nodes ({int(late.sum()):,}): posterobasal LV {100 * np.mean(pb_lv[late]):.0f}%, RV base "
        f"{100 * np.mean(rv_base[late]):.0f}%, other LV base {100 * np.mean(lv_base_other[late]):.0f}%, "
        f"elsewhere {100 * np.mean(~(pb_lv | rv_base | lv_base_other)[late]):.0f}%")
    rep.check("3 late sites in posterobasal LV or RV base", frac_l >= 0.80,
              f"{100 * frac_l:.0f}% of the last 5% (pass at 80%)")

    # ---------------------------------------------------------------- inner wall vs plan
    rep("\nInner-wall timing against the plan (band nodes, z 0-0.9)")
    if site_mode:
        rep("  skipped: the Cranford layout has no planned endocardial map")
    else:
        rep(f"  late = more than one step ({a.step:g} ms) + 2 ms upstroke allowance after plan; early = reached "
            f"by the muscle wave before its own time (normal on the septum's RV face, which the LV side reaches "
            f"first)")
    t_rootplan = np.where(band == 2, a.rv_delay, 0.0)
    for nm, sel in (("LV inner wall", band == 1), ("RV free wall", (band == 2) & ~sept),
                    ("septum RV face", (band == 2) & sept)):
        sel = sel & np.isfinite(t_plan) & done
        if sel.sum() < 10:
            continue
        off = act[sel] - (a.t0 + t_plan[sel])
        late_f = float(np.mean(off > a.step + 2.0))
        early_f = float(np.mean(off < -a.step))
        rep(f"  {nm}: {sel.sum():,} nodes | actual - planned: median {np.median(off):+.1f} ms, 5-95% "
            f"{np.percentile(off, 5):+.1f} to {np.percentile(off, 95):+.1f} | late {100 * late_f:.1f}%, "
            f"early {100 * early_f:.1f}% | done {np.max(act[sel]) - a.t0:.1f} ms after the first stimulus")
        if nm == "septum RV face":
            continue
        fit = sel & (t_plan - t_rootplan >= 5.0)
        x, y = t_plan[fit], act[fit]
        keepf = np.ones(len(x), bool)
        slope = np.nan
        for _ in range(3):                                 # least squares, then drop > 3 MAD outliers
            if keepf.sum() < 10:
                break
            slope, icpt = np.polyfit(x[keepf], y[keepf], 1)
            res = y - (slope * x + icpt)
            mad = np.median(np.abs(res[keepf] - np.median(res[keepf]))) + 1e-9
            keepf = np.abs(res - np.median(res[keepf])) <= 3.0 * 1.4826 * mad
        if np.isfinite(slope) and slope > 0:
            rep(f"       slope actual/planned {slope:.2f} (fit on {int(keepf.sum()):,} nodes) -> speed along the "
                f"inner wall {a.v_plan / slope:.2f} m/s (plan {a.v_plan:g} m/s)")

    # ---------------------------------------------------------------- wall speed
    rep("\nSpeed through the walls (free walls, away from stimulated or fast-layer cells)")
    special = np.zeros(npt, bool)
    special[np.unique(tets[site_cells])] = True
    g = tet_gradients(P, tets, act)
    gn = np.linalg.norm(g, axis=1)
    cv = np.where(gn > 0, 100.0 / gn, np.nan)            # mm/ms -> cm/s is x100; 1/|grad t| in mm/ms
    clean = np.all(done[tets], axis=1) & ~np.any(special[tets], axis=1)
    rt = rot[tets]
    free_lv = (chamber == 1) & np.all((rt < s_lo) | (rt > s_hi), axis=1)
    free_rv = chamber == 2
    keep = clean & np.isfinite(cv) & (cv <= a.cv_max) & (cv >= 2.0)
    cv_cell = np.where(keep & (free_lv | free_rv), cv, np.nan)
    for nm, sel in (("LV free wall", free_lv), ("RV free wall", free_rv), ("both", free_lv | free_rv)):
        s = keep & sel
        if s.sum() >= 20:
            q1, q2, q3 = np.percentile(cv[s], [25, 50, 75])
            rep(f"  {nm}: {q2:.1f} cm/s, IQR {q1:.1f}-{q3:.1f} (n = {int(s.sum()):,} tets)")
        else:
            rep(f"  {nm}: too few clean tets ({int(s.sum())})")
    dropped = clean & (free_lv | free_rv) & np.isfinite(cv) & (cv > a.cv_max)
    rep(f"  dropped as colliding or simultaneous fronts (> {a.cv_max:g} cm/s): {int(dropped.sum()):,} tets")

    # ---------------------------------------------------------------- outputs
    try:
        import pyvista as pv
        outm = pv.read(a.diag)
        outm.point_data["act_ms"] = act
        outm.point_data["act_minus_plan_ms"] = np.where(np.isfinite(t_plan), act - a.t0 - t_plan, np.nan)
        outm.cell_data["wall_cv_cm_s"] = cv_cell
        outm.save(a.out)
        rep(f"\nwrote {a.out} (act_ms, act_minus_plan_ms, wall_cv_cm_s)")
    except Exception as e:
        rep(f"\n(activation map not written: {e})")
    rep("\nSummary: " + ", ".join(f"check {n.split(' ')[0]} {'PASS' if ok else 'FAIL'}" for n, ok in rep.checks))
    with open("activation_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep.lines) + "\n")


if __name__ == "__main__":
    main()
