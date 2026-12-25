#!/usr/bin/env python3
"""
ensemble.py -- the full beats of an ensemble of networks (log.md section 23, A3 and B), 4 Dec 2026.

Members
  E1 (default): run_b's set-up on seeds 1-10: run_b itself (Purkinje/run_b, seed 1) and Purkinje/ensemble_E1/seedNN
  (make_purkinje_run.py make --member E1:N). E2: the seed-robust best case, Purkinje/ensemble_E2/seed01-10. --members
  lists other beat folders. Each member's prediction is search_network.py --part robust's for its network (--robust:
  robust.json, robust_ecg.npz), found by the md5 of the network in the member's run.json; for run_b the robust
  search's reference seed 1 is checked against search_b's best (the same leads).

1. Scores. The member's 12 leads (the solver's ecglead files, Wilson terminal) and its prediction's, scored by the
   run log's rules and seven criteria with virtual_test.py's code (t0 = the first stimulus, as make_purkinje_run.py
   beat); the member's scores must equal those of its beat.json (beat ran on the same files).
2. Check E per member (log.md section 15): the same pass and fail on the seven criteria, the QRS within 5 ms, the
   median correlation of the 12 leads over 0-130 ms at least 0.95. Rule 3 (log.md section 23, set before the runs):
   the surrogate holds across networks if check E passes in at least 8 of the ensemble's 10 members; the report
   gives how many pass and which leads miss either way.
3. The ensemble: per result (QRS, axis, log2 R/S in V1, transition, V6 q/R, T checks passed, QT, criteria met,
   distance to normal), the median and range over the members, and over their predictions. Figure: the 12 leads,
   median and range over the members, with the predictions' median and range.
4. B, electrode placement as a yardstick (needs the beats' frames; --no-placements skips it). The pseudo-ECG from the
   frames with chest_electrodes.py's formula and frame selection (every frame to --fine-until ms, then every
   --coarse-step ms; log.md section 19), checked first at the run's own electrodes against the ecglead files
   (correlation >= 0.998 in every lead over the QRS and the beat, chest_electrodes.py's check A) and by the same
   criteria, transition and QRS start (its check B). Then --placements random placements, the same for every beat
   (--placement-seed): V1-V6 each moved on its own over the surface of the cylinder about the vertical axis through
   the heart's centre (section 19's geometry; each electrode at its own distance from the axis), in a uniformly
   random direction, by a distance from a normal of mean 25 mm and SD 20 mm truncated to 0-60 mm: chest electrodes
   are often misplaced by 2-3 cm and occasionally by 6 cm (Kania et al. 2014). Limb electrodes kept: the axis and
   the QRS duration change only through the QRS limits (chest_electrodes.py). Per result: the spread over placements within each beat (SD; median over the beats with a 95%
   interval from resampling the beats, and the range) against the spread over the networks at the standard
   placement (SD over the members, 95% interval from resampling the members; Efron & Tibshirani 1993); also how
   often a placement changes the transition lead and the criteria met. The axis enters as its unit vector (Mardia &
   Jupp 2000), its SD in degrees. Rule 1: spreads with their intervals; no verdict.
5. --prune (off unless given): after a member is scored and its activation map exists (beat_activation.vtu), its
   frames outside the selection are deleted (the 98 of R28's selection are kept: every 2 ms to 120 ms, every 10 ms
   to 500 ms; about 11 GB down to 4.3 GB a beat). Only frames of the ensemble's own folders (never run_b's), only
   result_*.vtu files; listed in the report.

Writes, in --out (default Purkinje/ensemble_E1)
  ensemble_report.txt      everything printed
  ensemble.json            settings, inputs (md5), members, check E, rule 3, statistics, B
  ensemble_members.csv     one row per member: set-up, conductivity, scores of the beat and of its prediction, check E
  ensemble_placements.csv  B: one row per beat and placement (the standard placement first): electrodes moved, results
  ensemble_ecg.png         the 12 leads: members' median and range, predictions' median and range
  ensemble_placements.png  B: spread over placements against spread over networks, per result

Usage (from SimVascular_project_files; needs numpy, scipy, vtk >= 9, matplotlib)
  python3 Purkinje/scripts/ensemble.py                  (E1: run_b and Purkinje/ensemble_E1/seed02-10)
  python3 Purkinje/scripts/ensemble.py --ensemble E2

Sources
  Kania M, Rix H, Fereniec M, et al. The effect of precordial lead displacement on ECG morphology. Med Biol Eng
    Comput 2014;52:109-119 (often 2-3 cm, occasionally 6 cm).
  Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman & Hall, 1993.
  Mardia KV, Jupp PE. Directional Statistics. Wiley, 2000.
  log.md sections 15 (check E), 19 (chest electrodes), 23 (plan and rules).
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

import numpy as np
import scipy
import vtk
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import virtual_test as vt          # noqa: E402  (the run log's rules)
import chest_electrodes as ce      # noqa: E402  (the pseudo-ECG formula and the run's electrodes)
import search_network as sn        # noqa: E402  (distance to normal, check E's limits)

VERSION = "2026-12-04"
TRANSITIONS = ("V1", "V2", "V3", "V4", "V5", "V6", "none")
MEASURES = ("QRS (ms)", "axis (deg)", "log2 R/S V1", "transition (lead number)", "V6 q/R", "T checks passed",
            "QT (ms)", "criteria met", "distance to normal")
PLACEMENT = dict(mean_mm=25.0, sd_mm=20.0, cut_mm=60.0)      # Kania et al. 2014
RULE3 = 8                                                     # of 10 members
BOOT, BOOT_SEED = 2000, 2027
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


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def values(s):
    """The results of a score (None where the run log's rules give none)."""
    r = s["rules"]
    if r.get("qrs_off") is None:
        return {m: None for m in MEASURES}
    d = sn.distance(s)
    return {"QRS (ms)": r["qrs_ms"], "axis (deg)": r["axis"],
            "log2 R/S V1": float(np.log2(max(r["rs"]["V1"], 1e-6))),
            "transition (lead number)": float(TRANSITIONS.index(r["transition"]) + 1),
            "V6 q/R": r["v6_qR"], "T checks passed": float(r.get("t_checks") or 0), "QT (ms)": r.get("qt_ms"),
            "criteria met": float(s["met"]), "distance to normal": None if d is None else float(sum(d.values()))
            if isinstance(d, dict) else d}


def sd_of(name, v):
    """SD of a result over a set (the axis: of its unit vector, in degrees, close for small spreads)."""
    v = np.asarray([x for x in v if x is not None], dtype=np.float64)
    if len(v) < 2:
        return np.nan
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(u.var(axis=0, ddof=1).sum()) * 180.0 / np.pi)
    return float(v.std(ddof=1))


def axis_median(v):
    v = np.asarray(v, dtype=np.float64)
    c = np.degrees(np.arctan2(np.sin(np.radians(v)).mean(), np.cos(np.radians(v)).mean()))
    d = (v - c + 180.0) % 360.0 - 180.0
    return float(c + np.median(d)), float(c + d.min()), float(c + d.max())


def fmt(name, v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if name in ("QRS (ms)", "QT (ms)"):
        return f"{v:.1f}"
    if name.startswith("axis"):
        return f"{v:.0f}"
    if name in ("transition (lead number)", "T checks passed", "criteria met"):
        return f"{v:g}"
    return f"{v:.2f}"


# ------------------------------------------------------------------------------------------------------- members
def default_members(e):
    if e == "E1":
        return ["Purkinje/run_b"] + [f"Purkinje/ensemble_E1/seed{s:02d}" for s in range(2, 11)]
    return [f"Purkinje/ensemble_E2/seed{s:02d}" for s in range(1, 11)]


def read_member(folder, robust, part, pred_cache):
    """A member's run record, beat scores, leads and prediction; None with a reason if the beat is not there."""
    rj_p, bj_p = os.path.join(folder, "run.json"), os.path.join(folder, "beat.json")
    if not os.path.isfile(rj_p):
        return None, "no run.json (not made)"
    rj = json.load(open(rj_p, encoding="utf-8"))
    pdirs = sorted(glob.glob(os.path.join(folder, "*-procs")))
    if not pdirs or not os.path.isfile(os.path.join(pdirs[0], "ecglead_10.txt")):
        return None, "no ecglead files (not run)"
    if not os.path.isfile(bj_p):
        return None, "no beat.json (make_purkinje_run.py beat not run)"
    bj = json.load(open(bj_p, encoding="utf-8"))
    net_md5 = rj["inputs"]["network_vtu"]["md5"]
    nets = (robust["result"].get(part) or {}).get("networks") or []
    c = next((n for n in nets if (n.get("network") or {}).get("md5", {}).get("purkinje.vtu") == net_md5), None)
    if c is None:
        return None, f"its network (md5 {net_md5}) is not one of {part}'s networks in the robust search"
    p = c.get("prediction") or {}
    if p.get("ecg") not in pred_cache:
        pred_cache[p.get("ecg")] = np.load(p["ecg"]) if p.get("ecg") and os.path.isfile(p["ecg"]) else None
    Z = pred_cache[p.get("ecg")]
    if Z is None or p.get("ecg_key") not in Z.files:
        return None, f"no prediction ({p.get('ecg')}, key {p.get('ecg_key')})"
    t, X = ce_leads(pdirs[0])
    if t is None:
        return None, "ecglead files of different lengths"
    return dict(folder=folder, pdir=pdirs[0], run=rj, beat=bj, seed=int(c["seed"]), net_md5=net_md5, robust=c,
                t=t, X=X, t_pred=np.asarray(Z["t"]), X_pred=np.asarray(Z[p["ecg_key"]]), pred_key=p["ecg_key"],
                t0=min(float(v) for v in rj["starts"].values()), D=float(rj["conductivity"]["D"]),
                calibration=rj["conductivity"].get("calibration")), ""


def ce_leads(pdir):
    D = [np.loadtxt(os.path.join(pdir, f"ecglead_{k}.txt"), delimiter=",", ndmin=2) for k in range(1, 11)]
    if len({len(d) for d in D}) != 1:
        return None, None
    return D[0][:, 0], vt.to_leads(np.stack([d[:, 1] for d in D], 1))


def check_e(m):
    """Section 15's check E between the member's beat and its prediction."""
    t, X, Xp = m["t"], m["X"], m["X_pred"]
    if len(m["t_pred"]) != len(t) or not np.allclose(m["t_pred"], t):
        Xp = np.stack([np.interp(t, m["t_pred"], Xp[:, j]) for j in range(12)], 1)
    w = t <= sn.CHECK_E["window_ms"]
    corr = [float(np.corrcoef(X[w, i], Xp[w, i])[0, 1]) for i in range(12)]
    s, sp = m["score"], m["score_pred"]
    same = all(s["crit"][k] == sp["crit"][k] for k in sp["crit"])
    dq = (sp["rules"]["qrs_ms"] - s["rules"]["qrs_ms"]) if (s["rules"].get("qrs_off") is not None and
                                                            sp["rules"].get("qrs_off") is not None) else None
    ok = bool(same and dq is not None and abs(dq) <= sn.CHECK_E["qrs_ms"] and np.median(corr) >= sn.CHECK_E["median_corr"])
    low = int(np.argmin(corr))
    return dict(same_criteria=bool(same), qrs_difference_ms=dq, corr=dict(zip(vt.LEADS, corr)),
                median_corr=float(np.median(corr)), lowest=vt.LEADS[low], lowest_corr=corr[low],
                below=[vt.LEADS[i] for i in range(12) if corr[i] < sn.CHECK_E["median_corr"]], passed=ok)


# ------------------------------------------------------------------------------------------------------------- B
def selected_frames(run, fine_until, coarse_step):
    """chest_electrodes.py's reading of a finished run: the heart's mesh, its electrodes, the selected frames' Vm on
    the heart's nodes, and the frame files (all and selected)."""
    info = ce.run_xml(run)
    offs, n0 = [], 0
    for name, path, fib in info["meshes"]:
        g = ce.read_vtu(os.path.join(run, path), arrays=())
        offs.append((name, path, fib, n0, g.GetNumberOfPoints()))
        n0 += g.GetNumberOfPoints()
    hname, hpath, hfib, hoff, nh = offs[-1]
    if hfib:
        raise RuntimeError("the last mesh is a fibre mesh: the heart must be declared last")
    gh = ce.read_vtu(os.path.join(run, hpath), arrays=())
    P = vtk_to_numpy(gh.GetPoints().GetData()).astype(np.float64)
    T = vtk_to_numpy(gh.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    pdirs = sorted(glob.glob(os.path.join(run, "*-procs")))
    if len(pdirs) != 1:
        raise RuntimeError(f"{run}: expected one *-procs folder")
    files = {}
    for f in os.listdir(pdirs[0]):
        mm = re.fullmatch(re.escape(info["prefix"]) + r"_(\d+)\.vtu", f)
        if mm:
            files[int(mm.group(1))] = os.path.join(pdirs[0], f)
    steps = np.array(sorted(files))
    times = steps * info["dt"]
    fine = times[times <= fine_until + 1e-9]
    rest = times[times > fine_until + 1e-9]
    rel = (rest - fine[-1]) / coarse_step if len(fine) else rest
    coarse = rest[np.abs(rel - np.round(rel)) < 1e-6]
    use = np.r_[fine, coarse]
    df = np.diff(np.r_[0.0, fine])
    if not len(fine) or not np.allclose(df, df[0], atol=1e-6) or (
            len(coarse) and not np.allclose(np.diff(np.r_[fine[-1], coarse]), coarse_step, atol=1e-6)):
        raise RuntimeError("frames missing in the selection (every frame to --fine-until, then every --coarse-step)")
    keep = {files[int(round(t / info["dt"]))] for t in use}
    V = np.empty((len(use), nh))
    for i, t in enumerate(use):
        f = files[int(round(t / info["dt"]))]
        g = ce.read_vtu(f, arrays=("Membrane_potential",))
        v = g.GetPointData().GetArray("Membrane_potential")
        if v is None or g.GetNumberOfPoints() != n0:
            raise RuntimeError(f"{f}: expected Membrane_potential on {n0:,} points")
        if i == 0:
            d = np.abs(vtk_to_numpy(g.GetPoints().GetData())[hoff:hoff + nh] - P).max()
            if d > 1e-3:
                raise RuntimeError(f"{f}: the heart's points differ from {hpath} by {d:.3g} mm")
        V[i] = vtk_to_numpy(v)[hoff:hoff + nh]
    return dict(P=P, T=T, E=info["electrodes"], tt=np.r_[0.0, use], V=V, files=set(files.values()), keep=keep,
                n_frames=len(times))


def random_placements(E, centre, n, seed):
    """n placements of V1-V6, each electrode moved on its own over the cylinder about the vertical axis through the
    heart's centre: a uniformly random direction, a distance from N(25, 20) mm truncated to 0-60 mm."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        Ed, dist = E.copy(), []
        for e in range(4, 10):
            d = -1.0
            while not (0.0 <= d <= PLACEMENT["cut_mm"]):
                d = rng.normal(PLACEMENT["mean_mm"], PLACEMENT["sd_mm"])
            phi = rng.uniform(0.0, 2.0 * np.pi)
            dx, dy = E[e, 0] - centre[0], E[e, 1] - centre[1]
            r, a0 = np.hypot(dx, dy), np.arctan2(dx, -dy)       # angle from anterior (-y) toward the left (+x)
            a1 = a0 + d * np.cos(phi) / r
            Ed[e, 0] = centre[0] + r * np.sin(a1)
            Ed[e, 1] = centre[1] - r * np.cos(a1)
            Ed[e, 2] = E[e, 2] + d * np.sin(phi)
            dist.append(d)
        out.append((Ed, dist))
    return out


def placement_scores(frames_list, t_files, t0s, placements, chunk, log=say):
    """Per beat: the standard placement and every placement scored from the frames. frames_list: one
    selected_frames() per beat (the same mesh and electrodes). Returns, per beat, (standard leads at the frame
    times, list of scores: the standard placement first)."""
    F0 = frames_list[0]
    for F in frames_list[1:]:
        if F["P"].shape != F0["P"].shape or np.abs(F["P"] - F0["P"]).max() > 1e-9 or np.abs(F["E"] - F0["E"]).max() > 1e-9:
            raise RuntimeError("the beats differ in mesh or electrodes")
    t1 = time.time()
    W0 = ce.lead_weights(F0["P"], F0["T"], F0["E"])
    std = [F["V"] @ W0.T for F in frames_list]                           # frames x 10, per beat
    log(f"  lead weights of the standard placement ({time.time() - t1:.0f} s)")

    def leads_on_grid(ph, tt, tf):
        X = vt.to_leads(np.r_[np.zeros((1, 10)), ph])
        return np.stack([np.interp(tf, tt, X[:, j]) for j in range(12)], 1)

    scores = [[vt.score(tf, leads_on_grid(std[b], F["tt"], tf), t0s[b])]
              for b, (F, tf) in enumerate(zip(frames_list, t_files))]
    pos = np.concatenate([Ed[4:] for Ed, _ in placements])               # 6 per placement
    per = max(1, chunk // 6)
    for k0 in range(0, len(placements), per):
        t1 = time.time()
        k1 = min(len(placements), k0 + per)
        Wk = ce.lead_weights(F0["P"], F0["T"], pos[6 * k0:6 * k1])
        for b, (F, tf) in enumerate(zip(frames_list, t_files)):
            Ph = F["V"] @ Wk.T                                           # frames x 6 per placement
            for k in range(k1 - k0):
                ph = std[b].copy()
                ph[:, 4:] = Ph[:, 6 * k:6 * k + 6]
                scores[b].append(vt.score(tf, leads_on_grid(ph, F["tt"], tf), t0s[b]))
        log(f"  placements {k0 + 1}-{k1} of {len(placements)}: {time.time() - t1:.0f} s")
    return std, scores


def boot_ci(stat, data, n=BOOT, seed=BOOT_SEED):
    """Percentile interval of stat over resamples of data's first axis."""
    rng = np.random.default_rng(seed)
    m = len(data)
    v = [stat([data[j] for j in rng.integers(0, m, m)]) for _ in range(n)]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensemble", choices=("E1", "E2"), default="E1")
    ap.add_argument("--robust", default="Purkinje/robust/robust.json")
    ap.add_argument("--members", nargs="+", default=None, help="beat folders (default: the ensemble's)")
    ap.add_argument("--search-b", default="Purkinje/search_b/search_b_best_ecg.npz",
                    help="E1: run_b's prediction as part (b) stored it (checked against the robust search's seed 1)")
    ap.add_argument("--out", default=None, help="default Purkinje/ensemble_E1 (or E2)")
    ap.add_argument("--placements", type=int, default=200)
    ap.add_argument("--placement-seed", type=int, default=2027)
    ap.add_argument("--no-placements", action="store_true", help="skip B (no frames read)")
    ap.add_argument("--fine-until", type=float, default=120.0)
    ap.add_argument("--coarse-step", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=120, help="B: electrode positions per lead-weight batch")
    ap.add_argument("--prune", action="store_true", help="with B: delete each scored member's frames outside the "
                                                         "selection (ensemble folders only; off unless given)")
    a = ap.parse_args()
    t_start = time.time()
    a.out = a.out or f"Purkinje/ensemble_{a.ensemble}"
    os.makedirs(a.out, exist_ok=True)
    part = "reference" if a.ensemble == "E1" else "best"
    members = a.members or default_members(a.ensemble)
    say(f"ensemble.py {VERSION}: {a.ensemble} ({'run_b' if part == 'reference' else 'the seed-robust best'}'s set-up "
        f"over the seeds), {len(members)} members; {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, vtk "
        f"{vtk.vtkVersion.GetVTKVersion()}")
    if not os.path.isfile(a.robust):
        sys.exit(f"{a.robust} not found (search_network.py --part robust)")
    R = json.load(open(a.robust, encoding="utf-8"))
    info = dict(script=f"ensemble.py {VERSION}", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                settings=dict(ensemble=a.ensemble, set=part, members=members, placements=a.placements,
                              placement_seed=a.placement_seed, placement=PLACEMENT, fine_until=a.fine_until,
                              coarse_step=a.coarse_step, rule3=RULE3, check_E=sn.CHECK_E, boot=BOOT,
                              boot_seed=BOOT_SEED, prune=a.prune),
                inputs=dict(robust=dict(path=a.robust, md5=md5(a.robust))), checks={})

    # ---- 1. members
    say("\n1. Members: the beat, its scores and its prediction (the robust search's, for its network)")
    cache, M, missing = {}, [], []
    for f in members:
        m, why = read_member(f, R, part, cache)
        if m is None:
            missing.append((f, why))
            say(f"  {f}: not included: {why}")
            continue
        m["score"] = vt.score(m["t"], m["X"], m["t0"])
        tp = m["t_pred"]
        m["score_pred"] = vt.score(tp, m["X_pred"], m["t0"])
        b = m["beat"]["result"]["scores"]["simulation"]
        same = b["met"] == m["score"]["met"] and b["crit"] == m["score"]["crit"]
        check(f"seed {m['seed']}: scores", same, f"{f}: recomputed from its ecglead files as in its beat.json "
                                                 f"({m['score']['met']}/7)")
        M.append(m)
    M.sort(key=lambda m: m["seed"])
    if not M:
        sys.exit("no member with a finished beat")
    if a.ensemble == "E1":
        m1 = next((m for m in M if m["seed"] == 1), None)
        if m1 is not None and os.path.isfile(a.search_b):
            Zb = np.load(a.search_b)
            d = float(np.abs(Zb["best"] - m1["X_pred"]).max() / max(np.ptp(Zb["best"]), 1e-12))
            check("run_b's prediction", d <= 1e-9, f"the robust search's {m1['pred_key']} against {a.search_b} (best): "
                                                   f"largest difference {d:.1e} of the leads' range")
    info["inputs"]["members"] = {m["folder"]: dict(seed=m["seed"], network_md5=m["net_md5"],
                                                   run_json_md5=md5(os.path.join(m["folder"], "run.json")))
                                 for m in M}

    # ---- 2. check E, rule 3
    say(f"\n2. Check E per member (log.md section 15): the same pass and fail on the seven criteria, the QRS within "
        f"{sn.CHECK_E['qrs_ms']:g} ms, the median lead correlation over 0-{sn.CHECK_E['window_ms']:g} ms at least "
        f"{sn.CHECK_E['median_corr']}")
    for m in M:
        m["E"] = check_e(m)
        e = m["E"]
        dq = "-" if e["qrs_difference_ms"] is None else f"{e['qrs_difference_ms']:+.1f} ms"
        say(f"  seed {m['seed']:2d}: {'pass' if e['passed'] else 'FAIL'}; beat {m['score']['met']}/7, prediction "
            f"{m['score_pred']['met']}/7, the same criteria {e['same_criteria']}; QRS prediction minus beat {dq}; "
            f"correlation median {e['median_corr']:.3f}, lowest {e['lowest_corr']:.3f} ({e['lowest']})"
            + (f"; below {sn.CHECK_E['median_corr']}: {', '.join(e['below'])}" if e["below"] else ""))
    n_pass = sum(m["E"]["passed"] for m in M)
    below = {}
    for m in M:
        for ld in m["E"]["below"]:
            below[ld] = below.get(ld, 0) + 1
    complete = len(M) == 10
    verdict = (f"check E passes in {n_pass} of {len(M)} members"
               + ("" if complete else f" (incomplete: {len(M)} of 10 beats; rule 3 needs all 10)")
               + (f": the surrogate holds across networks (rule 3, at least {RULE3} of 10)" if complete and
                  n_pass >= RULE3 else f": the surrogate does not hold across networks (rule 3, at least {RULE3} of 10)"
                  if complete else ""))
    say(f"  Rule 3: {verdict}")
    if below:
        say("  leads below " + f"{sn.CHECK_E['median_corr']}: " + ", ".join(f"{k} in {v}" for k, v in
                                                                           sorted(below.items(), key=lambda kv: -kv[1])))
    info["rule3"] = dict(passed=n_pass, members=len(M), complete=complete, holds=complete and n_pass >= RULE3,
                         verdict=verdict, leads_below=below)

    # ---- 3. ensemble statistics
    say("\n3. The ensemble: median (range) over the members' beats and over their predictions")
    stats = {}
    for name in MEASURES:
        row = {}
        for who, key in (("beats", "score"), ("predictions", "score_pred")):
            v = [values(m[key])[name] for m in M]
            v = [x for x in v if x is not None]
            if not v:
                row[who] = None
                continue
            if name.startswith("axis"):
                med, lo, hi = axis_median(v)
            else:
                med, lo, hi = float(np.median(v)), float(min(v)), float(max(v))
            row[who] = dict(median=med, min=lo, max=hi, sd=sd_of(name, v), n=len(v))
        stats[name] = row
        cell = lambda r: "-" if r is None else f"{fmt(name, r['median'])} ({fmt(name, r['min'])} to {fmt(name, r['max'])})"
        say(f"  {name:26s} beats {cell(row['beats']):24s} predictions {cell(row['predictions'])}")
    info["statistics"] = stats

    # ---- 4. B
    B = None
    if not a.no_placements:
        say(f"\n4. B, electrode placement as a yardstick: {a.placements} placements of V1-V6 (each moved on its own, "
            f"N({PLACEMENT['mean_mm']:g}, {PLACEMENT['sd_mm']:g}) mm truncated to 0-{PLACEMENT['cut_mm']:g} mm, "
            f"random direction on the cylinder; seed {a.placement_seed}); limb electrodes kept")
        FR, okB = [], []
        for m in M:
            t1 = time.time()
            try:
                F = selected_frames(m["folder"], a.fine_until, a.coarse_step)
            except (RuntimeError, SystemExit) as exc:
                say(f"  seed {m['seed']}: B not possible: {exc}")
                FR.append(None)
                continue
            if any(x is not None for x in FR):
                del F["T"]                                 # the first beat's tetrahedra serve all (same mesh)
            FR.append(F)
            say(f"  seed {m['seed']}: {len(F['tt']) - 1} of {F['n_frames']} frames read ({time.time() - t1:.0f} s)")
        use = [i for i, F in enumerate(FR) if F is not None]
        if len(use) >= 2:
            Fs = [FR[i] for i in use]
            centre = Fs[0]["P"].mean(0)
            pl = random_placements(Fs[0]["E"], centre, a.placements, a.placement_seed)
            std, sc = placement_scores(Fs, [M[i]["t"] for i in use], [M[i]["t0"] for i in use], pl, a.chunk)
            for j, i in enumerate(use):                    # chest_electrodes.py's checks A and B, per beat
                m, F = M[i], Fs[j]
                tt = F["tt"]
                k = np.array([int(np.argmin(np.abs(m["t"] - t))) for t in tt])
                Xr = vt.to_leads(np.r_[np.zeros((1, 10)), std[j]])
                Xf = m["X"][k]
                q = tt <= a.fine_until + 1e-9
                rq = min(float(np.corrcoef(Xf[q, c], Xr[q, c])[0, 1]) for c in range(12))
                rb = min(float(np.corrcoef(Xf[:, c], Xr[:, c])[0, 1]) for c in range(12))
                s0 = sc[j][0]
                sameB = (s0["met"] == m["score"]["met"] and s0["crit"] == m["score"]["crit"]
                         and s0["rules"]["transition"] == m["score"]["rules"]["transition"]
                         and vt.first_text(s0["first"]) == vt.first_text(m["score"]["first"]))
                okB.append(check(f"seed {m['seed']}: frames", rq >= ce.CORR_MIN and rb >= ce.CORR_MIN and sameB,
                                 f"the standard placement from the frames against the ecglead files: lowest correlation "
                                 f"{rq:.5f} (QRS) / {rb:.5f} (beat), >= {ce.CORR_MIN}; the same criteria, transition and "
                                 f"QRS start: {sameB}"))
            # spreads
            say(f"\n  Spread per result: SD over the placements within a beat (median over {len(use)} beats, 95% "
                f"interval by resampling the beats, range) against the SD over the networks at the standard placement "
                f"(95% interval by resampling the members)")
            say(f"  {'result':26s} {'placements: median SD (95%)':>30s} {'range':>15s} {'networks: SD (95%)':>26s}")
            B = dict(spread={}, changes={}, placements=[dict(moved_mm=[float(x) for x in dist]) for _, dist in pl])
            for name in MEASURES:
                per_beat = [sd_of(name, [values(s)[name] for s in sc[j][1:]]) for j in range(len(use))]
                per_beat = [x for x in per_beat if np.isfinite(x)]
                net = [values(m["score"])[name] for m in M]
                net_sd = sd_of(name, net)
                ci_p = boot_ci(lambda d: float(np.median(d)), per_beat) if len(per_beat) >= 2 else [None, None]
                ci_n = boot_ci(lambda d: sd_of(name, d), [x for x in net if x is not None])
                med = float(np.median(per_beat)) if per_beat else np.nan
                B["spread"][name] = dict(placement_sd_per_beat=per_beat, placement_sd_median=med,
                                         placement_sd_ci=ci_p, network_sd=net_sd, network_sd_ci=ci_n)
                f2 = lambda v: "-" if v is None or not np.isfinite(v) else (f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
                say(f"  {name:26s} {f2(med):>10s} ({f2(ci_p[0])}-{f2(ci_p[1])}){'':6s} "
                    f"{(f2(min(per_beat)) + '-' + f2(max(per_beat))) if per_beat else '-':>15s} "
                    f"{f2(net_sd):>10s} ({f2(ci_n[0])}-{f2(ci_n[1])})")
            for j, i in enumerate(use):
                s0 = sc[j][0]
                tr = sum(s["rules"].get("transition") != s0["rules"].get("transition") for s in sc[j][1:])
                mt = sum(s["met"] != s0["met"] for s in sc[j][1:])
                B["changes"][str(M[i]["seed"])] = dict(transition=tr, criteria_met=mt, of=len(sc[j]) - 1)
            say("  placements that change the transition lead / the criteria met, per beat: " + "; ".join(
                f"seed {k} {v['transition']} / {v['criteria_met']} of {v['of']}" for k, v in B["changes"].items()))
            B["frames_checks_passed"] = all(okB)
            with open(os.path.join(a.out, "ensemble_placements.csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["seed", "placement", "moved V1-V6 (mm)"] + list(MEASURES) + ["transition"])
                for j, i in enumerate(use):
                    for k, s in enumerate(sc[j]):
                        v = values(s)
                        w.writerow([M[i]["seed"], "standard" if k == 0 else k,
                                    "" if k == 0 else " ".join(f"{x:.1f}" for x in pl[k - 1][1])]
                                   + ["" if v[n] is None else float(f"{v[n]:.8g}") for n in MEASURES]
                                   + [s["rules"].get("transition", "")])
            try:
                save_b_png(os.path.join(a.out, "ensemble_placements.png"), B, a.ensemble)
            except Exception as exc:                       # a figure must not lose the results
                say(f"  (figure not written: {exc})")
            # ---- 5. prune
            if a.prune:
                say("\n5. Prune: frames outside the selection deleted (ensemble folders only)")
                root = os.path.normpath(f"Purkinje/ensemble_{a.ensemble}")
                for j, i in enumerate(use):
                    m, F = M[i], Fs[j]
                    if os.path.normpath(m["folder"]).rsplit(os.sep, 1)[0] != root:
                        say(f"  seed {m['seed']}: {m['folder']} is not in {root}: kept")
                        continue
                    if not os.path.isfile(os.path.join(m["folder"], "beat_activation.vtu")):
                        say(f"  seed {m['seed']}: no beat_activation.vtu yet: kept")
                        continue
                    gone, size = 0, 0
                    for f in sorted(F["files"] - F["keep"]):
                        if re.fullmatch(r".*_\d+\.vtu", f) and os.path.dirname(f) == m["pdir"]:
                            size += os.path.getsize(f)
                            os.remove(f)
                            gone += 1
                    say(f"  seed {m['seed']}: {gone} frames deleted ({size / 1e9:.1f} GB), {len(F['keep'])} kept")
        else:
            say("  B needs the frames of at least two beats")
    info["B"] = B

    # ---- files
    with open(os.path.join(a.out, "ensemble_members.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "folder", "network md5", "conductivity (mm2/ms)", "prediction key"]
                   + [f"beat: {n}" for n in MEASURES] + [f"prediction: {n}" for n in MEASURES]
                   + ["check E", "same criteria", "QRS prediction minus beat (ms)", "median correlation",
                      "lowest lead", "lowest correlation"] + [f"r {ld}" for ld in vt.LEADS])
        for m in M:
            v, vp, e = values(m["score"]), values(m["score_pred"]), m["E"]
            g = lambda x: "" if x is None else float(f"{x:.8g}")
            w.writerow([m["seed"], m["folder"], m["net_md5"], m["D"], m["pred_key"]] + [g(v[n]) for n in MEASURES]
                       + [g(vp[n]) for n in MEASURES]
                       + [int(e["passed"]), int(e["same_criteria"]), g(e["qrs_difference_ms"]), g(e["median_corr"]),
                          e["lowest"], g(e["lowest_corr"])] + [g(e["corr"][ld]) for ld in vt.LEADS])
    info["members"] = [dict(seed=m["seed"], folder=m["folder"], network_md5=m["net_md5"], D=m["D"],
                            calibration=m["calibration"], prediction_key=m["pred_key"],
                            beat={k: m["score"][k] for k in ("met", "crit")}, beat_values=values(m["score"]),
                            prediction={k: m["score_pred"][k] for k in ("met", "crit")},
                            prediction_values=values(m["score_pred"]), check_E=m["E"]) for m in M]
    info["missing"] = [dict(folder=f, why=why) for f, why in missing]
    try:
        save_ecg_png(os.path.join(a.out, "ensemble_ecg.png"), M, a.ensemble, verdict)
        say(f"\n  wrote ensemble_ecg.png")
    except Exception as exc:
        say(f"  (figure not written: {exc})")
    say("\n" + ("all checks passed" if not FAILED else f"FAILED: {', '.join(FAILED)}")
        + f" ({(time.time() - t_start) / 60:.1f} min)")
    info["failed"] = FAILED
    with open(os.path.join(a.out, "ensemble.json"), "w", encoding="utf-8") as fh:
        json.dump(jsonable(info), fh, indent=1)
    with open(os.path.join(a.out, "ensemble_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {a.out}/ensemble_report.txt, ensemble.json, ensemble_members.csv"
          + ("" if B is None else ", ensemble_placements.csv"))


def save_ecg_png(path, M, e, verdict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = M[0]["t"]
    X = np.stack([m["X"] if len(m["t"]) == len(t) else np.stack([np.interp(t, m["t"], m["X"][:, j]) for j in range(12)], 1)
                  for m in M])
    Xp = np.stack([np.stack([np.interp(t, m["t_pred"], m["X_pred"][:, j]) for j in range(12)], 1) for m in M])
    fig, axs = plt.subplots(3, 4, figsize=(16, 9), sharex=True)
    for ax, j in zip(axs.T.ravel(), range(12)):      # columns I-III, aVR-aVF, V1-V3, V4-V6 (plot_12lead_2.py)
        ax.fill_between(t, Xp[:, :, j].min(0), Xp[:, :, j].max(0), color="#2a6fbb", alpha=0.18, lw=0)
        ax.plot(t, np.median(Xp[:, :, j], 0), color="#2a6fbb", lw=1.0, ls="--", label="predictions: median, range")
        ax.fill_between(t, X[:, :, j].min(0), X[:, :, j].max(0), color="#555555", alpha=0.25, lw=0)
        ax.plot(t, np.median(X[:, :, j], 0), color="#111111", lw=1.1, label="beats: median, range")
        ax.set_title(vt.LEADS[j], fontsize=10, loc="left")
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_xlim(0, t[-1])
        ax.tick_params(labelsize=7)
    axs[0, 0].legend(fontsize=7, loc="upper right")
    for ax in axs[-1]:
        ax.set_xlabel("time (ms)", fontsize=8)
    fig.suptitle(f"Ensemble {e}: {len(M)} networks; {verdict}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_b_png(path, B, e):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = lambda v: v is not None and np.isfinite(v)
    names = [n for n in MEASURES if ok(B["spread"][n]["network_sd"]) or ok(B["spread"][n]["placement_sd_median"])]
    fig, axs = plt.subplots(1, len(names), figsize=(2.0 * len(names), 4.2))
    for ax, n in zip(np.atleast_1d(axs), names):
        s = B["spread"][n]
        pb = s["placement_sd_per_beat"]
        ax.scatter(np.zeros(len(pb)) + np.linspace(-0.08, 0.08, len(pb)), pb, s=14, color="#2a6fbb", zorder=3)
        if np.isfinite(s["placement_sd_median"]):
            ax.plot([-0.25, 0.25], [s["placement_sd_median"]] * 2, color="#000000", lw=1.5)
        lo, hi = s["network_sd_ci"]
        ax.errorbar([1], [s["network_sd"]], yerr=None if lo is None else [[s["network_sd"] - lo], [hi - s["network_sd"]]],
                    fmt="o", color="#6b6b6b", capsize=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["placements", "networks"], fontsize=7)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(n, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_ylim(bottom=0)
    fig.suptitle(f"Ensemble {e}: SD over the electrode placements within each beat (dots: beats; line: median) "
                 "against the SD over the networks at the standard placement (95% interval)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
