#!/usr/bin/env python3
"""
measure_apd_slab.py -- the APD of every run of make_apd_slab.py and the calibration of APD against the G_Ks factor
                       that make_apd_gradient.py reads.

Each run with frames
  Per node: activation time AT = first upward crossing of -20 mV, repolarization time RT = first downward crossing
  of -40 mV after AT (both interpolated linearly between frames), APD = RT - AT. These are the definitions used for
  the heart runs (activation as in the run log, repolarization as in the R21 analysis). APD90 (the downward
  crossing of the level 90% of the way from the peak back to the node's potential in the first frame) is reported
  alongside. Read over the nodes in the middle 35-65% of the slab length; a run counts only when every one of them
  activated and repolarized before its last frame, and the frames are evenly spaced.
Calibration
  The G_Ks runs give APD against the G_Ks factor. log(factor) against APD is interpolated with a monotone cubic
  (PCHIP) through the runs, never beyond them: an APD outside the runs' range has no factor (run more factors with
  make_apd_slab.py --scales). Checks: APD falls as the factor rises; the APD scatter over the window is below 2 ms
  in every run (a planar front in uniform tissue).
References
  The APD of each reference file (default the mid-myocardial and epicardial files) and of the base file itself (its
  x1 run): make_apd_gradient.py uses them to give the new map the same mean APD as the endo/mid/epi set-up.

Writes, in the folder: apd_calibration.json, apd_calibration_report.txt, apd_calibration.png.

Usage (from SimVascular_project_files)
  python output/pipeline/measure_apd_slab.py healthy_01_5pt/slab_apd
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_slab_cv import frames_of, read_vtu  # noqa: E402

LINES = []
UP, DOWN = -20.0, -40.0


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def crossing(t, v, level, start, upward):
    """First crossing of level after index start (linear interpolation); nan if none."""
    a, b = v[start:-1], v[start + 1:]
    k = np.where((a < level) & (b >= level))[0] if upward else np.where((a >= level) & (b < level))[0]
    if not len(k):
        return np.nan, -1
    k = k[0] + start
    return t[k] + (level - v[k]) / (v[k + 1] - v[k]) * (t[k + 1] - t[k]), k


def measure(run_dir, dt, window):
    """APD over the middle window of one run; dict with the numbers or a note."""
    m = read_vtu(os.path.join(run_dir, "slab.vtu"), cell_arrays=False)
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    L = P[:, 0].max() - P[:, 0].min()
    win = np.where((P[:, 0] >= P[:, 0].min() + window[0] * L) & (P[:, 0] <= P[:, 0].min() + window[1] * L))[0]
    fr = frames_of(run_dir)
    if not fr:
        return dict(ok=False, note="not run yet (no frames)")
    times, V = [], []
    for f in fr:
        g = read_vtu(f, cell_arrays=False)
        if g.GetNumberOfPoints() != len(P):
            return dict(ok=False, note=f"{os.path.basename(f)}: {g.GetNumberOfPoints()} nodes, the slab has {len(P)}")
        tv = g.GetFieldData().GetArray("TimeValue")
        times.append(float(vtk_to_numpy(tv).ravel()[0]) if tv is not None else
                     int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt)
        V.append(vtk_to_numpy(g.GetPointData().GetArray("Membrane_potential")).astype(float)[win])
    t, V = np.array(times), np.array(V)
    gaps = np.diff(t)
    if len(gaps) < 10 or gaps.max() > 1.01 * gaps.min():
        return dict(ok=False, note=f"frames missing or uneven ({len(t)} frames): not used")
    at, rt, r90, peak = (np.full(len(win), np.nan) for _ in range(4))
    for i in range(len(win)):
        v = V[:, i]
        at[i], k = crossing(t, v, UP, 0, True)
        if k < 0:
            continue
        rt[i], _ = crossing(t, v, DOWN, k + 1, False)
        kp = k + int(np.argmax(v[k:]))
        peak[i] = v[kp]
        r90[i], _ = crossing(t, v, v[0] + 0.1 * (v[kp] - v[0]), kp, False)
    apd, apd90 = rt - at, r90 - at
    mid = int(np.argmin(np.abs(P[win, 0] - np.median(P[win, 0]))))
    out = dict(t_last=float(t[-1]), frame_ms=float(np.median(gaps)), n=int(len(win)), trace_t=t.tolist(),
               trace_v=V[:, mid].round(3).tolist())
    if np.isnan(apd).any():
        return dict(out, ok=False, note=f"{int(np.isnan(apd).sum())} of {len(win)} window nodes did not activate and "
                                        f"repolarize by {t[-1]:g} ms: run longer (make_apd_slab.py --t-end)")
    A = np.c_[np.ones(len(win)), P[win, 0]]
    cv = 1.0 / np.linalg.lstsq(A, at, rcond=None)[0][1]
    return dict(out, ok=True, note="", apd=float(apd.mean()), apd_sd=float(apd.std()), apd_min=float(apd.min()),
                apd_max=float(apd.max()), apd90=float(np.nanmean(apd90)), peak=float(np.nanmean(peak)),
                rest=float(V[0].mean()), cv=float(cv), at=[float(at.min()), float(at.max())],
                rt_last=float(rt.max()))


def interpolator(cal):
    """log(factor) as a function of APD through the calibration runs (PCHIP, no extrapolation)."""
    from scipy.interpolate import PchipInterpolator
    pts = sorted((r["apd"], np.log(r["scale"])) for r in cal["runs"] if r["kind"] == "scale" and r.get("ok"))
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return PchipInterpolator(x, y, extrapolate=False), (float(x.min()), float(x.max()))


def scale_for_apd(cal, apd):
    """G_Ks factor for a slab APD (ms), scalar or array; raises ValueError outside the calibrated range."""
    f, (lo, hi) = interpolator(cal)
    a = np.atleast_1d(np.asarray(apd, float))
    if (a < lo - 1e-9).any() or (a > hi + 1e-9).any():
        raise ValueError(f"APD {a.min():.1f}-{a.max():.1f} ms is outside the calibrated range {lo:.1f}-{hi:.1f} ms")
    s = np.exp(f(np.clip(a, lo, hi)))
    return s if np.ndim(apd) else float(s[0])


def apd_for_scale(cal, scale):
    """Slab APD (ms) for a G_Ks factor inside the calibrated range (inverse of scale_for_apd, by bisection)."""
    f, (lo, hi) = interpolator(cal)
    target = np.log(scale)
    a, b = lo, hi                                        # log factor falls as APD rises
    if not (f(b) - 1e-12 <= target <= f(a) + 1e-12):
        raise ValueError(f"factor {scale:g} is outside the calibrated range")
    for _ in range(80):
        c = 0.5 * (a + b)
        a, b = (c, b) if f(c) > target else (a, c)
    return 0.5 * (a + b)


def figure(cal, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sc = [r for r in cal["runs"] if r["kind"] == "scale" and r.get("ok")]
    if len(sc) >= 3:
        f, (lo, hi) = interpolator(cal)
        aa = np.linspace(lo, hi, 200)
        ax[0].plot(np.exp(f(aa)), aa, "-", color="0.5", lw=1, label="PCHIP through the runs")
    ax[0].plot([r["scale"] for r in sc], [r["apd"] for r in sc], "o", color="C0", label=f"{cal['base_file']}, G_Ks scaled")
    for k, r in enumerate(x for x in cal["runs"] if x["kind"] == "reference" and x.get("ok")):
        ax[0].axhline(r["apd"], color=f"C{k + 1}", ls="--", lw=1, label=f"{r['file']} (unchanged): {r['apd']:.1f} ms")
    ax[0].set_xscale("log")
    if sc:
        ax[0].set_xticks([r["scale"] for r in sc])
        ax[0].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_xlabel("G_Ks factor (x base value)")
    ax[0].set_ylabel("APD in the slab, ms (-20 mV up to -40 mV down)")
    ax[0].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    ax[0].set_title("APD against G_Ks")
    for r in sorted(sc, key=lambda r: r["scale"]):
        ax[1].plot(r["trace_t"], r["trace_v"], lw=1, label=f"x{r['scale']:g}: {r['apd']:.0f} ms")
    for r in (x for x in cal["runs"] if x["kind"] == "reference" and x.get("ok")):
        ax[1].plot(r["trace_t"], r["trace_v"], "--", lw=1, color="k", alpha=0.6,
                   label=f"{r['file'].replace('ttp_', '').replace('_parameters.xml', '')}: {r['apd']:.0f} ms")
    ax[1].axhline(DOWN, color="0.6", lw=0.8, ls=":")
    ax[1].set_xlabel("time, ms")
    ax[1].set_ylabel("membrane potential, mV (node in the middle of the slab)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7, ncol=2)
    ax[1].set_title("Action potentials")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("folder", help="the folder written by make_apd_slab.py")
    ap.add_argument("--max-sd", type=float, default=2.0, help="largest APD scatter over the window, ms (default 2)")
    a = ap.parse_args()
    man_path = os.path.join(a.folder, "apd_slab_runs.json")
    if not os.path.isfile(man_path):
        sys.exit(f"{man_path} not found: the folder must come from make_apd_slab.py")
    man = json.load(open(man_path, encoding="utf-8"))
    say(f"measure_apd_slab.py: {a.folder} ({man['base_file']}, {man['param']} {man['base_value']:g}; dt {man['dt']:g} "
        f"ms; myocardium isotropic {man['iso']:.6f}, anisotropic {man['aniso']:.6f} mm2/ms)")
    say(f"APD = first downward crossing of {DOWN:g} mV after the first upward crossing of {UP:g} mV, nodes at "
        f"{100 * man['window'][0]:.0f}-{100 * man['window'][1]:.0f}% of the slab length\n")
    say(f"  {'run':20s} {'G_Ks':>8s} {'APD ms':>8s} {'sd':>5s} {'range':>13s} {'APD90':>7s} {'peak mV':>8s} "
        f"{'CV m/s':>7s}  note")
    runs, problems = [], []
    for r in man["runs"]:
        res = measure(os.path.join(a.folder, r["name"]), man["dt"], man["window"])
        rr = dict(r, **res)
        runs.append(rr)
        if res["ok"]:
            if res["apd_sd"] > a.max_sd:
                problems.append(f"{r['name']}: APD scatter {res['apd_sd']:.2f} ms over the window (limit {a.max_sd:g})")
            say(f"  {r['name']:20s} {r['value']:8.4g} {res['apd']:8.1f} {res['apd_sd']:5.2f} {res['apd_min']:6.1f}-"
                f"{res['apd_max']:<6.1f} {res['apd90']:7.1f} {res['peak']:8.1f} {res['cv']:7.3f}")
        else:
            say(f"  {r['name']:20s} {r['value']:8.4g} {'-':>8s} {'':5s} {'':13s} {'':7s} {'':8s} {'':7s}  {res['note']}")
    sc = sorted((r for r in runs if r["kind"] == "scale" and r["ok"]), key=lambda r: r["scale"])
    if len(sc) < 3:
        problems.append(f"only {len(sc)} G_Ks runs measured: at least 3 are needed")
    elif any(b["apd"] >= a_["apd"] for a_, b in zip(sc, sc[1:])):
        problems.append("APD does not fall steadily as G_Ks rises: " +
                        ", ".join(f"x{r['scale']:g} {r['apd']:.1f}" for r in sc))
    cal = dict(made_by="measure_apd_slab.py", folder=os.path.abspath(a.folder),
               definition=f"APD = RT - AT; AT first upward crossing of {UP:g} mV, RT first downward crossing of "
                          f"{DOWN:g} mV after AT; slab middle {man['window'][0]:g}-{man['window'][1]:g} of the length",
               **{k: man[k] for k in ("template", "base_file", "base_md5", "param", "base_value", "dt", "iso", "aniso",
                                      "length", "width", "t_end", "frame_ms")},
               runs=[{k: v for k, v in r.items()} for r in runs], ok=not problems, problems=problems)
    if len(sc) >= 3 and not problems:
        lo, hi = interpolator(cal)[1]
        cal["apd_range"] = [lo, hi]
        say(f"\nCalibration: G_Ks factor {sc[0]['scale']:g}-{sc[-1]['scale']:g} gives APD {hi:.1f}-{lo:.1f} ms; "
            f"PCHIP of log(factor) against APD, no extrapolation.")
        for apd in np.arange(np.ceil(lo / 10) * 10, hi, 10.0):
            say(f"    APD {apd:5.0f} ms  ->  G_Ks x{scale_for_apd(cal, apd):.3f}")
    refs = {r["file"]: r["apd"] for r in runs if r["kind"] == "reference" and r["ok"]}
    one = next((r for r in sc if abs(r["scale"] - 1.0) < 1e-9), None)
    if one is not None:
        refs[man["base_file"]] = one["apd"]
    cal["reference_apd"] = refs
    if refs:
        say("\nReference files (unchanged): " + "; ".join(f"{k} {v:.1f} ms" for k, v in refs.items()))
    missing = [r["file"] for r in runs if r["kind"] == "reference" and not r["ok"]]
    if missing:
        say("  not measured: " + ", ".join(missing) + " (make_apd_gradient.py needs them for --mean r21)")
    say("")
    if problems:
        say("NOT a usable calibration:")
        for p in problems:
            say("  - " + p)
    else:
        say("Usable calibration: apd_calibration.json. Next: make_apd_gradient.py --calibration "
            + os.path.join(a.folder, "apd_calibration.json"))
    with open(os.path.join(a.folder, "apd_calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(cal, fh, indent=1)
    figure(cal, os.path.join(a.folder, "apd_calibration.png"))
    with open(os.path.join(a.folder, "apd_calibration_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.folder, 'apd_calibration.json')}, apd_calibration_report.txt, apd_calibration.png")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
