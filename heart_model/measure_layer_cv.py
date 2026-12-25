#!/usr/bin/env python3
"""
measure_layer_cv.py -- speed of the fast endocardial layer in the slab runs of make_layer_slab.py, the layer
                       conductivity that gives the target speed (default 2.0 m/s, MedalCare-XL), check runs at that
                       value (including a half time step), and the heart XML with the layer.

Each run with frames
  activation time of every node (first upward crossing of -20 mV, interpolated between frames). Layer speed =
  1 / slope of a straight line of activation time against x over the bottom-face nodes (the layer's surface) from
  8 mm after the stimulated end to 4 mm before the far end, at least 1 mm from the side faces; also the speed in each
  half of that window and the scatter about the line. For the muscle above, the same on the top face where it has
  activated (its delay behind the layer shows how far the layer runs ahead).
Fit
  The layer_D* runs: log speed against log conductivity (quadratic with 4 or more runs, else a straight line); the
  conductivity for the target is read off the fit.
Check runs (check_*), written at that conductivity with run_check.sh when none exist (or with --rewrite-check)
  check_x          as the grid runs                  -> the speed must be within --tolerance (2%) of the target
  check_x_halfdt   half the time step, same frames   -> the speed may change by at most --dt-tolerance (3%); more
                                                       means the layer is not converged in the time step: calibrate
                                                       again at half the time step (make_layer_slab.py --dt), or keep
                                                       the calibration's time step with --accept-dt-sensitivity
  check_y          muscle fibres along y             -> reported: how much the fibres under the layer matter
  Once they have run, check_x joins the fit and the conductivity is refined.
--heart-xml
  The heart template (run_full1's XML) with the mesh --fast-mesh, the layer domains 12 and 13 added (the refined
  conductivity, isotropic; the endocardial TP06 file), the time step of the calibration runs, --t-end ms of simulated
  time and a frame every --frame-ms.
  Written only when the checks pass (--force overrides). --accept-dt-sensitivity writes it when only the
  half-step check fails: the conductivity is then calibrated at the time step the heart run uses, holds at that
  time step only, and the XML header says so with the half-step speed. The report (layer_cv_report.txt) and figure
  (layer_cv_fit.png) are written on every call.

Usage (from SimVascular_project_files)
  python output/pipeline/measure_layer_cv.py healthy_01_5pt/slab_layer \\
         --heart-template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml
  bash healthy_01_5pt/slab_layer/run_check.sh
  python output/pipeline/measure_layer_cv.py healthy_01_5pt/slab_layer \\
         --heart-template healthy_01_5pt/run_full1/solver_healthy01_5pt.xml \\
         --heart-xml healthy_01_5pt/run_fast1/solver_healthy01_5pt_fast.xml --t-end 200
"""
import argparse
import glob
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_layer_slab import LAYER_DOMAIN, layer_slab_xml, run_script  # noqa: E402
from make_slab import template_settings, write_vtu  # noqa: E402
from measure_slab_cv import activation, frames_of, read_vtu, strip_comments  # noqa: E402

LINES = []
CHECKS = ("check_x", "check_x_halfdt", "check_y")


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def stop(msg):
    say("\n" + msg)
    raise SystemExit(1)


def parse_xml(path):
    root = ET.fromstring(strip_comments(open(path, encoding="utf-8").read()).encode("utf-8"))
    g = root.find("GeneralSimulationParameters")
    doms = {int(d.get("id")): d for d in root.find("Add_equation").findall("Domain")}
    f = lambda d, k: float(doms[d].findtext(k))
    return dict(dt=float(g.findtext("Time_step_size")), steps=int(g.findtext("Number_of_time_steps")),
                save=int(g.findtext("Increment_in_saving_VTK_files")), layer=f(LAYER_DOMAIN, "Isotropic_conductivity"),
                bulk_iso=f(1, "Isotropic_conductivity"), bulk_aniso=f(1, "Anisotropic_conductivity"),
                cell=doms[1].findtext("Include_xml").strip())


def fit_line(x, t):
    A = np.c_[np.ones(len(x)), x]
    c, *_ = np.linalg.lstsq(A, t, rcond=None)
    return c, t - A @ c


def measure(run, a):
    x = parse_xml(os.path.join(run, "solver_slab.xml"))
    m = read_vtu(os.path.join(run, "slab.vtu"))
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    fib = vtk_to_numpy(m.GetCellData().GetArray("FIB_DIR")).astype(float)
    fd = np.median(np.abs(fib), axis=0)
    name = os.path.basename(os.path.normpath(run))
    r = dict(run=run, name=name, D=x["layer"], dt=x["dt"], fibres="x" if fd[0] > 0.99 else "y" if fd[1] > 0.99 else "?",
             role="grid" if name.startswith("layer_") else "check" if name.startswith("check_") else "other",
             v=np.nan, ok=False, note="", xml=x)
    fr = frames_of(run)
    if not fr:
        r["note"] = "not run yet (no frames)"
        return r
    t, times = activation(fr, len(P), x["dt"], a.threshold)
    gaps = np.diff(times)
    if len(gaps) == 0 or gaps.max() > 1.5 * np.median(gaps):
        r["note"] = "frames missing: not used"
        return r
    lo, hi = P.min(0), P.max(0)
    x0, x1 = lo[0] + a.window[0], hi[0] - a.window[1]
    side = np.minimum(P[:, 1] - lo[1], hi[1] - P[:, 1])
    win = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (side >= 1.0)
    bot = win & np.isclose(P[:, 2], lo[2])
    top = win & np.isclose(P[:, 2], hi[2])
    if np.isnan(t[bot]).any():
        r["note"] = f"the layer front did not reach the end of the window by {times[-1]:g} ms: run longer"
        return r
    c, res = fit_line(P[bot, 0], t[bot])
    xm = 0.5 * (x0 + x1)
    halves = []
    for q in (bot & (P[:, 0] < xm), bot & (P[:, 0] >= xm)):
        cq, _ = fit_line(P[q, 0], t[q])
        halves.append(1.0 / cq[1])
    r.update(v=1.0 / c[1], halves=halves, sd=float(res.std()), ok=True, n=int(bot.sum()), t_end=times[-1])
    notes = []
    if abs(halves[1] / halves[0] - 1) > 0.02:
        notes.append(f"halves differ by {100 * (halves[1] / halves[0] - 1):+.1f}%")
    reached = np.isfinite(t[top])
    if reached.mean() > 0.9:
        ct, _ = fit_line(P[top & np.isfinite(t), 0], t[top & np.isfinite(t)])
        # delay of the top face behind the layer at the same x (nearest bottom node)
        b_idx = np.where(bot)[0]
        near = b_idx[np.argmin(np.abs(P[b_idx][None, :, 0] - P[top][:, None, 0]) + np.abs(
            P[b_idx][None, :, 1] - P[top][:, None, 1]), axis=1)]
        r.update(v_top=1.0 / ct[1], lag=float(np.nanmedian(t[top] - t[near])))
    else:
        r.update(v_top=np.nan, lag=np.nan)
        notes.append(f"top face {100 * reached.mean():.0f}% activated by {times[-1]:g} ms")
    r["note"] = "; ".join(notes)
    return r


def fit_runs(pts):
    """pts: (D, v). Returns (f, inverse(target) -> D, degree, worst residual)."""
    lx = np.log([p[0] for p in pts])
    ly = np.log([p[1] for p in pts])
    deg = 2 if len(pts) >= 4 else 1
    c = np.polyfit(lx, ly, deg)
    worst = float(np.max(np.abs(np.exp(np.polyval(c, lx) - ly) - 1)))

    def solve(target):
        grid = np.linspace(lx.min() - 0.7, lx.max() + 0.7, 4001)
        val = np.polyval(c, grid) - np.log(target)
        k = np.where(np.sign(val[:-1]) != np.sign(val[1:]))[0]
        if len(k) == 0:
            return None
        # the crossing closest to the data's centre
        k = k[np.argmin(np.abs(grid[k] - lx.mean()))]
        g0, g1 = grid[k], grid[k + 1]
        for _ in range(60):
            gm = 0.5 * (g0 + g1)
            if np.sign(np.polyval(c, gm) - np.log(target)) == np.sign(np.polyval(c, g0) - np.log(target)):
                g0 = gm
            else:
                g1 = gm
        return float(np.exp(0.5 * (g0 + g1)))
    return (lambda D: float(np.exp(np.polyval(c, np.log(D))))), solve, deg, worst, c


def write_checks(a, src_run, D):
    s = template_settings(a.heart_template)
    x = parse_xml(os.path.join(src_run, "solver_slab.xml"))
    m = read_vtu(os.path.join(src_run, "slab.vtu"))
    P = vtk_to_numpy(m.GetPoints().GetData()).astype(float)
    T = vtk_to_numpy(m.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    dom = vtk_to_numpy(m.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)
    names = []
    for name, dt_fac, fib in (("check_x", 1, "x"), ("check_x_halfdt", 2, "x"), ("check_y", 1, "y")):
        d = os.path.join(a.slab, name)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        f = np.tile([1.0, 0.0, 0.0] if fib == "x" else [0.0, 1.0, 0.0], (len(T), 1))
        write_vtu(P, T, dom, f, os.path.join(d, "slab.vtu"))
        shutil.copy(os.path.join(src_run, x["cell"]), os.path.join(d, x["cell"]))
        dt = x["dt"] / dt_fac
        with open(os.path.join(d, "solver_slab.xml"), "w", encoding="utf-8") as fh:
            fh.write(layer_slab_xml(s, x["cell"], x["bulk_iso"], x["bulk_aniso"], D, x["steps"] * dt_fac,
                                    x["save"] * dt_fac, dt, f"check: layer {D:.4f} mm2/ms, dt {dt:g} ms, fibres "
                                    f"along {fib}", f"along {fib}"))
        names.append(name)
    run_script(os.path.join(a.slab, "run_check.sh"), names, a.solver, a.np, "the layer check runs")
    say(f"\nWrote the check runs ({', '.join(names)}) at layer conductivity {D:.4f} mm2/ms and "
        f"{os.path.join(a.slab, 'run_check.sh')}. Run it, then this script again (with --heart-xml).")


def write_heart_xml(a, D, out, dt, dt_note=""):
    raw = open(a.heart_template, encoding="utf-8").read()
    root = ET.fromstring(strip_comments(raw).encode("utf-8"))
    doms = root.find("Add_equation").findall("Domain")
    ids = [int(d.get("id")) for d in doms]
    if 12 in ids or 13 in ids:
        stop(f"{a.heart_template} already has domain 12 or 13")
    d1 = doms[0]
    model, ode = d1.findtext("Electrophysiology_model").strip(), d1.findtext("ODE_solver").strip()
    D = round(D, 6)
    steps, save = int(round(a.t_end / dt)), int(round(a.frame_ms / dt))
    mesh = os.path.basename(a.fast_mesh)
    new, nm = re.subn(r"(<(Mesh|Fiber_direction|Domain)_file_path>)\s*[^<\s]+\s*(</\2_file_path>)",
                      rf"\g<1> {mesh} \g<3>", raw)
    if nm != 3:
        stop(f"{a.heart_template}: expected 3 mesh file paths, found {nm}")
    block = lambda i, what: (f'  <Domain id="{i}">   <!-- {what} fast endocardial layer (make_fast_layer.py), no stimulus -->\n'
                             f"    <Electrophysiology_model> {model} </Electrophysiology_model>\n"
                             f"    <Isotropic_conductivity> {D:.6f} </Isotropic_conductivity>\n"
                             f"    <Anisotropic_conductivity> 0.000000 </Anisotropic_conductivity>\n"
                             f"    <Include_xml> ttp_endocardium_parameters.xml </Include_xml>\n"
                             f"    <ODE_solver> {ode} </ODE_solver>\n  </Domain>\n")
    k = new.rfind("</Domain>")
    k = new.index("\n", k) + 1
    new = new[:k] + block(12, "LV") + block(13, "RV") + new[k:]
    for tag, val in (("Number_of_time_steps", steps), ("Increment_in_saving_VTK_files", save),
                     ("Time_step_size", f"{dt:g}")):
        new, n_ = re.subn(rf"(<{tag}>)\s*[^<]*?\s*(</{tag}>)", rf"\g<1> {val} \g<2>", new, count=1)
        if n_ != 1:
            stop(f"{a.heart_template}: no {tag}")
    note = (f"     Fast endocardial layer: domains 12 (LV) and 13 (RV) of {mesh}, isotropic {D:.6f} mm2/ms, "
            f"anisotropic 0, ttp_endocardium_parameters.xml\n     (layer slab calibration for {a.target:g} m/s, "
            f"measure_layer_cv.py). Time_step_size {dt:g} ms x Number_of_time_steps {steps}, a frame every {save} "
            f"steps.\n" + (f"     {dt_note}\n" if dt_note else ""))
    new = new.replace("no fast layer, no Purkinje network.", "a fast endocardial layer, no Purkinje network.", 1)
    if "Mesh: healthy01_5pt.vtu (place_stimuli_5pt.py;" in new:
        new = new.replace("Mesh: healthy01_5pt.vtu (place_stimuli_5pt.py;",
                          f"Mesh: {mesh} (make_fast_layer.py, from place_stimuli_5pt.py's healthy01_5pt.vtu;", 1)
    else:
        new = re.sub(r"Mesh: healthy01_5pt\.vtu", f"Mesh: {mesh} (make_fast_layer.py)", new, count=1)
    new = new.replace("One conductivity everywhere:", "Myocardium, domains 1-11:", 1)
    new = new.replace("Needs in the run folder: ", f"Needs in the run folder: {mesh}, ", 1)
    new = re.sub(r"\n\s*Time_step_size [\d.]+ ms x Number_of_time_steps \d+\.", "", new, count=1)
    end = new.index("===== -->")
    end = new.rfind("\n", 0, end) + 1
    new = new[:end] + note + new[end:]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(new)
    # read back
    r2 = ET.fromstring(strip_comments(open(out, encoding="utf-8").read()).encode("utf-8"))
    dd = {int(d.get("id")): d for d in r2.find("Add_equation").findall("Domain")}
    g2 = r2.find("GeneralSimulationParameters")
    ok = (sorted(dd) == sorted(ids + [12, 13]) and
          all(float(dd[i].findtext("Isotropic_conductivity")) == D and
              float(dd[i].findtext("Anisotropic_conductivity")) == 0.0 and
              dd[i].findtext("Include_xml").strip() == "ttp_endocardium_parameters.xml" for i in (12, 13)) and
          all(dd[i].findtext("Isotropic_conductivity") == next(d for d in doms if int(d.get("id")) == i)
              .findtext("Isotropic_conductivity") for i in ids) and
          int(g2.findtext("Number_of_time_steps")) == steps and
          r2.find("Add_mesh").findtext("Mesh_file_path").strip() == mesh)
    if not ok:
        stop(f"{out}: did not read back as intended")
    say(f"\n  wrote {out}: the heart XML with the layer (domains 12, 13 at {D:.6f} mm2/ms, isotropic), every other "
        f"domain unchanged, mesh {mesh}, dt {dt:g} ms x {steps} steps ({steps * dt:g} ms), a frame every {save} steps")
    say(f"  the run folder needs: {mesh}, the three ttp_*.xml and x/y/z_coords.dat")


def run(a, st):
    say(f"measure_layer_cv.py: fast-layer speed in {a.slab}; target {a.target:g} m/s")
    say(f"Each run: layer speed from a straight line of activation time against x on the bottom face, "
        f"{a.window[0]:g} mm after the stimulated end to {a.window[1]:g} mm before the far end, >= 1 mm from the sides")
    runs = [measure(d, a) for d in sorted(glob.glob(os.path.join(a.slab, "*")))
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "solver_slab.xml"))]
    if not runs:
        stop(f"no run folders in {a.slab}")
    st["runs"] = runs
    say(f"  {'run':18s} {'layer D':>8s} {'dt':>6s} {'fib':>3s} {'speed':>7s} {'halves':>15s} {'scatter':>8s} "
        f"{'top face':>9s} {'delay':>7s}")
    for r in runs:
        if r["ok"]:
            say(f"  {r['name']:18s} {r['D']:8.4f} {r['dt']:6.3f} {r['fibres']:>3s} {r['v']:7.3f} "
                f"{r['halves'][0]:7.3f} {r['halves'][1]:7.3f} {r['sd']:6.2f}ms {r['v_top']:9.3f} {r['lag']:6.1f}ms"
                + (f"  NOTE: {r['note']}" if r["note"] else ""))
        else:
            say(f"  {r['name']:18s} {r['D']:8.4f} {r['dt']:6.3f} {r['fibres']:>3s}  -- {r['note']}")
    grid = [r for r in runs if r["role"] == "grid" and r["ok"]]
    if len(grid) < 2:
        stop("fewer than two layer_D* runs with frames: run run_all.sh first")
    if len({(r["dt"], r["fibres"]) for r in grid}) != 1:
        stop("the layer_D* runs differ in time step or fibres")
    checks = {r["name"]: r for r in runs if r["role"] == "check"}
    c10 = checks.get("check_x")
    pts = [(r["D"], r["v"]) for r in grid] + ([(c10["D"], c10["v"])] if c10 and c10["ok"] else [])
    f, solve, deg, worst, coef = fit_runs(pts)
    st["fit"] = (f, pts)
    say(f"\nFit: log speed {'quadratic' if deg == 2 else 'linear'} in log layer conductivity over {len(pts)} runs; "
        f"largest misfit {100 * worst:.2f}%; local exponent at the grid centre "
        f"{np.polyval(np.polyder(coef), np.log(np.median([p[0] for p in pts]))):.3f}")
    D = solve(a.target)
    if D is None:
        stop(f"the fit never reaches {a.target:g} m/s near the runs: add layer_D runs (make_layer_slab.py "
             f"--grid-layer) around the needed value")
    st["D"] = D
    Ds = [p[0] for p in pts]
    out = not (min(Ds) <= D <= max(Ds))
    say(f"SOLUTION: layer Isotropic_conductivity {D:.4f} mm2/ms for {a.target:g} m/s"
        + ("  -- outside the runs: extrapolated" if out else ""))
    done = [n for n in CHECKS if n in checks and checks[n]["ok"]]
    if not checks or a.rewrite_check:
        write_checks(a, grid[0]["run"], D)
        return
    if len(done) < len(CHECKS):
        missing = [n for n in CHECKS if n not in done]
        stop(f"check runs without results yet: {', '.join(missing)}. Run run_check.sh first.")
    v10, v05, vy = checks["check_x"]["v"], checks["check_x_halfdt"]["v"], checks["check_y"]["v"]
    Dc = checks["check_x"]["D"]
    dt_cal = grid[0]["dt"]
    e_t = v10 / a.target - 1
    e_dt = v05 / v10 - 1
    e_f = vy / v10 - 1
    move = D / Dc - 1
    say(f"\nCheck runs at layer conductivity {Dc:.4f}:")
    say(f"  speed at dt {checks['check_x']['dt']:g} ms: {v10:.3f} m/s ({100 * e_t:+.1f}% from the target; "
        f"tolerance {100 * a.tolerance:g}%)")
    say(f"  half the time step ({checks['check_x_halfdt']['dt']:g} ms): {v05:.3f} m/s ({100 * e_dt:+.1f}%; tolerance "
        f"{100 * a.dt_tolerance:g}%)")
    say(f"  muscle fibres along y instead of x: {vy:.3f} m/s ({100 * e_f:+.1f}%; for information)")
    say(f"  refined conductivity (the check joined the fit): {D:.4f} ({100 * move:+.1f}% from the checked value)")
    st["checks"] = (Dc, v10, v05, vy)
    ok_t = abs(e_t) <= a.tolerance and abs(move) <= a.tolerance
    ok_dt = abs(e_dt) <= a.dt_tolerance
    accepted = ok_t and not ok_dt and a.accept_dt_sensitivity
    dt_half = checks["check_x_halfdt"]["dt"]
    dt_note = ""
    if ok_t and ok_dt:
        say(f"  VERIFIED (the heart run uses this calibration's time step, {dt_cal:g} ms)")
    elif not ok_t:
        say("  NOT verified: the speed misses the target; run this script with --rewrite-check (new checks at the "
            "refined conductivity)")
    elif accepted:
        say(f"  ACCEPTED at {dt_cal:g} ms only (--accept-dt-sensitivity): the speed changes by {100 * e_dt:+.1f}% when "
            f"the time step is halved, so this conductivity gives {a.target:g} m/s at {dt_cal:g} ms, the time step it "
            f"was calibrated at and the heart run uses; the heart XML records this in its header.")
        dt_note = (f"Layer conductivity calibrated and checked at Time_step_size {dt_cal:g} ms and valid at that step "
                   f"only: at {dt_half:g} ms the same value gives {v05:.3f} m/s ({100 * e_dt:+.1f}%); another time "
                   f"step needs a new layer calibration.")
    else:
        say(f"  NOT verified: the speed changes by {100 * e_dt:+.1f}% when the time step is halved, so the layer is "
            f"not converged at {dt_cal:g} ms. Calibrate again at {dt_cal / 2:g} ms (make_layer_slab.py --dt "
            f"{dt_cal / 2:g}, into a new folder); the heart run then uses that time step (twice the steps). Or keep "
            f"{dt_cal:g} ms with --accept-dt-sensitivity: the conductivity then holds at {dt_cal:g} ms only.")
    if a.heart_xml:
        if not (ok_t and ok_dt) and not accepted and not a.force:
            stop(f"heart XML NOT written ({a.heart_xml}); "
                 + (f"--accept-dt-sensitivity writes it for {dt_cal:g} ms" if ok_t else "--force writes it anyway"))
        write_heart_xml(a, D if ok_t else Dc, a.heart_xml, dt_cal, dt_note)


def figure(a, st, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, pts = st["fit"]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    Ds = np.array([p[0] for p in pts])
    xx = np.exp(np.linspace(np.log(Ds.min()) - 0.3, np.log(Ds.max()) + 0.3, 100))
    ax.plot(xx, [f(v) for v in xx], "-", color="tab:blue", lw=1, label="fit")
    g = [r for r in st["runs"] if r["role"] == "grid" and r["ok"]]
    ax.plot([r["D"] for r in g], [r["v"] for r in g], "o", color="tab:blue", label="layer runs")
    for r in st["runs"]:
        if r["role"] == "check" and r["ok"]:
            ax.plot(r["D"], r["v"], "s", ms=7, mfc="none", mew=1.5, label=r["name"])
    if "D" in st:
        ax.plot(st["D"], a.target, "*", ms=14, color="tab:red", alpha=0.7, label=f"solution {st['D']:.3f}")
    ax.axhline(a.target, color="tab:red", ls="--", lw=1, label=f"target {a.target:g} m/s")
    ax.set_xscale("log")
    ax.set_xlabel("layer conductivity, isotropic (mm2/ms)")
    ax.set_ylabel("layer speed (m/s)")
    ax.set_title("fast-layer speed on the slab", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("slab", help="the folder made by make_layer_slab.py")
    ap.add_argument("--heart-template", required=True, help="the heart solver XML (run_full1's): settings for the "
                                                             "check runs and the template of --heart-xml")
    ap.add_argument("--target", type=float, default=2.0, help="layer speed, m/s (default 2.0, MedalCare-XL)")
    ap.add_argument("--tolerance", type=float, default=0.02, help="accepted miss of the check run (default 0.02)")
    ap.add_argument("--dt-tolerance", type=float, default=0.03, help="accepted speed change at half the time step "
                                                                     "(default 0.03)")
    ap.add_argument("--threshold", type=float, default=-20.0, help="activation threshold, mV (default -20)")
    ap.add_argument("--window", type=float, nargs=2, default=(8.0, 4.0), metavar=("START", "END_MARGIN"))
    ap.add_argument("--heart-xml", default=None, help="write the heart XML with the layer here")
    ap.add_argument("--fast-mesh", default="healthy01_5pt_fast.vtu", help="the mesh name the heart XML uses")
    ap.add_argument("--t-end", type=float, default=200.0, help="simulated time of the heart run, ms (default 200)")
    ap.add_argument("--frame-ms", type=float, default=2.0, help="heart frame interval, ms (default 2)")
    ap.add_argument("--rewrite-check", action="store_true")
    ap.add_argument("--accept-dt-sensitivity", action="store_true",
                    help="write the heart XML when only the half-step check fails; the conductivity then holds at "
                         "the calibration's time step only, and the XML header says so")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics")
    ap.add_argument("--np", type=int, default=4)
    a = ap.parse_args()
    st = {}
    try:
        run(a, st)
    finally:
        if "fit" in st:
            try:
                figure(a, st, os.path.join(a.slab, "layer_cv_fit.png"))
                say(f"\nwrote {os.path.join(a.slab, 'layer_cv_fit.png')}")
            except Exception as exc:
                say(f"\nfigure not drawn: {exc}")
        if os.path.isdir(a.slab):
            with open(os.path.join(a.slab, "layer_cv_report.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(LINES) + "\n")
            print(f"wrote {os.path.join(a.slab, 'layer_cv_report.txt')}")


if __name__ == "__main__":
    main()
