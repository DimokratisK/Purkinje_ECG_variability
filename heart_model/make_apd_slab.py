#!/usr/bin/env python3
"""
make_apd_slab.py -- run folders for calibrating action-potential duration (APD) against the TP06 G_Ks conductance on
                    a slab: a planar front in uniform tissue, one run per G_Ks scale factor, plus one run per
                    reference TP06 file (the heart's mid-myocardial and epicardial files). measure_apd_slab.py reads
                    the APD in the middle of each run and writes the calibration that make_apd_gradient.py uses.

Why G_Ks and why a slab
  TP06 has APD parameters only per domain (one <Include_xml> file each), so an APD gradient is a set of domains whose
  files differ in one conductance. G_Ks is the usual lever for apico-basal and transmural APD differences (the TP06
  mid-myocardial cell differs from the endocardial one by G_Ks / 4). The slab gives the APD of each file in tissue,
  with the heart's conductivity, mesh size, time step and stimulus, where a single cell would not.

The slab (default 20 x 5 x 5 mm)
  Mesh as in make_slab.py: random points at the heart mesh's node density, optimal-Delaunay smoothing, no dihedral
  angle below 12 degrees. DOMAIN_ID 1 = tissue (fibres along x), 2 = end layer (centroid x < 1.2 mm, stimulated over
  the whole end face). A planar front runs along x; measure_apd_slab.py reads the APD over the middle 35-65% of the
  length, away from the stimulated end and the far end.

The runs (in --outdir)
  gks_x<scale>/        the base file (default ttp_endocardium_parameters.xml) with G_Ks times <scale>, written as
                       ttp_apd_gks_x<scale>.xml; one per --scales value (default 0.25 0.35 0.5 0.7 1 1.4 2 2.8)
  ref_<name>/          each --references file unchanged (default the mid-myocardial and epicardial files): their
                       APDs let make_apd_gradient.py match the mean APD of the endo/mid/epi set-up it replaces
  Every other setting is copied from the heart XML (--template, run_fast2's): generalized-alpha, coupling, TTP model,
  ODE solver, linear solver block, the stimulus pulse, the myocardial conductivity of its first domain and the time
  step. --t-end ms per run (default 500, enough for APDs up to about 450 ms), a frame every --frame-ms (default 2).

Writes, in --outdir: the run folders, run_all.sh (--solver, --np), apd_slab_runs.json (what each run is, read by
measure_apd_slab.py), apd_slab_report.txt.

Usage (from SimVascular_project_files)
  python output/pipeline/make_apd_slab.py --like healthy_01_5pt/run_fast2/healthy01_5pt_fast.vtu \\
         --template healthy_01_5pt/run_fast2/solver_healthy01_5pt_fast.xml --outdir healthy_01_5pt/slab_apd
  bash healthy_01_5pt/slab_apd/run_all.sh
  python output/pipeline/measure_apd_slab.py healthy_01_5pt/slab_apd
"""
import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_slab import mesh_stats, read_vtu, slab_mesh, slab_xml, template_settings, tet_vol, write_vtu  # noqa: E402

LINES = []
PARAM = "G_Ks"


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def ttp_value(text, name=PARAM):
    """The value of <name> in a TP06 XML text (exactly one such element)."""
    body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    found = re.findall(rf"<{name}>\s*([-+0-9.eE]+)\s*</{name}>", body)
    if len(found) != 1:
        sys.exit(f"expected one <{name}> in the TP06 file, found {len(found)}")
    return float(found[0])


def ttp_scaled(text, scale, note, name=PARAM):
    """The TP06 XML text with <name> multiplied by scale (the rest byte for byte) and a comment after the XML
    declaration. Returns the new text and the new value."""
    base = ttp_value(text, name)
    value = float(f"{base * scale:.6g}")
    new, n = re.subn(rf"(<{name}>)\s*[-+0-9.eE]+\s*(</{name}>)", rf"\g<1> {value:.6g} \g<2>", text)
    if n != 1:
        sys.exit(f"could not set <{name}> in the TP06 file")
    if "--" in note:
        sys.exit("internal error: '--' in an XML comment")
    k = new.index("?>") + 2 if new.lstrip().startswith("<?xml") else 0
    new = new[:k] + f"\n<!-- {note} -->" + new[k:]
    ET.fromstring(new.encode("utf-8"))                      # well-formed
    if abs(ttp_value(new, name) - value) > 1e-12:
        sys.exit("internal error: the scaled TP06 file does not read back")
    return new, value


def run_script(path, names, solver, nproc):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_apd_slab.py: runs every APD slab simulation in this folder, one after "
                 "the other\n")
        fh.write('cd "$(dirname "$0")" || exit 1\n')
        fh.write("for d in " + " ".join(names) + "; do\n  echo \"== $d\"\n")
        fh.write(f'  (cd "$d" && mpiexec -n {nproc} {solver} solver_slab.xml > solver.log 2>&1) || '
                 '{ echo "   failed: see $d/solver.log"; exit 1; }\ndone\necho "all APD slab runs done"\n')
    os.chmod(path, 0o755)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--like", required=True, help="the heart solver mesh, whose element size the slab copies")
    ap.add_argument("--template", required=True, help="the heart solver XML (run_fast2's): settings, the myocardial "
                                                      "conductivity of its first domain; the TP06 files sit next to it")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--base", default="ttp_endocardium_parameters.xml",
                    help="TP06 file whose G_Ks is scaled (default the endocardial one); next to the template")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8],
                    help="G_Ks scale factors, one run each (default 0.25 0.35 0.5 0.7 1 1.4 2 2.8)")
    ap.add_argument("--references", nargs="*",
                    default=["ttp_midmyocardium_parameters.xml", "ttp_epicardium_parameters.xml"],
                    help="TP06 files run unchanged, for their APD (default the mid-myocardial and epicardial files)")
    ap.add_argument("--length", type=float, default=20.0, help="slab length along x, mm (default 20)")
    ap.add_argument("--width", type=float, default=5.0, help="slab width and height, mm (default 5)")
    ap.add_argument("--t-end", type=float, default=500.0, help="simulated time per run, ms (default 500)")
    ap.add_argument("--frame-ms", type=float, default=2.0, help="frame interval, ms (default 2)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics")
    ap.add_argument("--np", type=int, default=4, help="MPI processes per run (default 4)")
    a = ap.parse_args()

    s = template_settings(a.template)
    dt = float(s["dt"])
    steps, save = int(round(a.t_end / dt)), int(round(a.frame_ms / dt))
    if save < 1 or abs(save * dt - a.frame_ms) > 1e-9:
        sys.exit(f"--frame-ms {a.frame_ms:g} is not a whole number of time steps of {dt:g} ms")
    tdir = os.path.dirname(os.path.abspath(a.template))
    base_src = os.path.join(tdir, a.base)
    if not os.path.isfile(base_src):
        sys.exit(f"{base_src} not found: the TP06 files must sit next to the template XML")
    for f in a.references:
        if not os.path.isfile(os.path.join(tdir, f)):
            sys.exit(f"{os.path.join(tdir, f)} not found")
    scales = sorted(set(round(x, 4) for x in a.scales))
    if len(scales) < 3 or min(scales) <= 0:
        sys.exit("--scales needs at least three positive values")
    base_text = open(base_src, encoding="utf-8").read()
    base_val = ttp_value(base_text)
    os.makedirs(a.outdir, exist_ok=True)

    say("make_apd_slab.py: APD against G_Ks on a slab")
    hm = read_vtu(a.like)
    HP = vtk_to_numpy(hm.GetPoints().GetData()).astype(float)
    HT = vtk_to_numpy(hm.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 4)
    hs = mesh_stats(HP, HT)
    box = np.array([a.length, a.width, a.width])
    dens = hs["dens"]
    for _ in range(3):
        P, T, nbad = slab_mesh(box, hs["edge"], dens, np.random.default_rng(a.seed))
        st = mesh_stats(P, T)
        if abs(st["dens"] / hs["dens"] - 1) < 0.005:
            break
        dens *= hs["dens"] / st["dens"]
    if abs(st["total"] - box.prod()) > 1e-6 * box.prod():
        sys.exit(f"slab volume {st['total']:.4f} mm3 is not the box volume {box.prod():.4f}: mesh error")
    cen = P[T].mean(1)
    dom = np.where(cen[:, 0] < 1.2, 2, 1).astype(np.int32)
    face0 = np.where(np.isclose(P[:, 0], 0.0))[0]
    if not np.isin(face0, T[dom == 2]).all():
        sys.exit("the stimulated end layer does not cover the whole end face: mesh error")
    win = (P[:, 0] >= 0.35 * a.length) & (P[:, 0] <= 0.65 * a.length)
    say(f"\nSlab {a.length:g} x {a.width:g} x {a.width:g} mm, seed {a.seed}; compared with the heart mesh {a.like}:")
    say(f"  {'':22s} {'heart':>12s} {'slab':>12s}")
    for lab, k, f in (("nodes", "nodes", "{:,}"), ("tetrahedra", "tets", "{:,}"), ("nodes per mm3", "dens", "{:.3f}"),
                      ("mean edge, mm", "edge", "{:.3f}"), ("edge sd, mm", "edge_sd", "{:.3f}"),
                      ("dihedral 1st pct, deg", "d1", "{:.1f}"), ("dihedral median, deg", "d50", "{:.1f}")):
        say(f"  {lab:22s} {f.format(hs[k]):>12s} {f.format(st[k]):>12s}")
    say(f"  stimulated end layer: {int((dom == 2).sum()):,} tetrahedra (centroid x < 1.2 mm), "
        f"{np.abs(tet_vol(P, T[dom == 2])).sum():.0f} mm3; APD read on the {int(win.sum())} nodes at x "
        f"{0.35 * a.length:g}-{0.65 * a.length:g} mm")
    if nbad:
        say(f"  note: {nbad} tetrahedra keep a dihedral angle below 12 degrees")

    fx = np.tile([1.0, 0.0, 0.0], (len(T), 1))
    runs = []
    say(f"\nMyocardium from {a.template}: isotropic {s['iso']:.6f}, anisotropic {s['aniso']:.6f} mm2/ms (fibres along "
        f"x); {steps} steps of {dt:g} ms ({steps * dt:g} ms), a frame every {save} steps ({save * dt:g} ms)")
    say(f"Runs ({len(scales) + len(a.references)}): {a.base} ({PARAM} {base_val:g}) with {PARAM} scaled, and the "
        f"reference files unchanged")

    def write_run(name, cell, text, label):
        d = os.path.join(a.outdir, name)
        os.makedirs(d, exist_ok=True)
        write_vtu(P, T, dom, fx, os.path.join(d, "slab.vtu"))
        with open(os.path.join(d, cell), "w", encoding="utf-8") as fh:
            fh.write(text)
        xml = slab_xml(s, cell, s["iso"], s["aniso"], steps, save, label, "along x")
        for old, new in (("Slab run for conductivity calibration", "Slab run for APD calibration"),
                         ("written by make_slab.py", "written by make_apd_slab.py")):
            if xml.count(old) != 1:
                sys.exit(f"internal error: slab XML header changed ({old!r})")
            xml = xml.replace(old, new)
        if "--" in re.sub(r"<!--|-->", "", xml):
            sys.exit("internal error: '--' inside an XML comment")
        ET.fromstring(xml.encode("utf-8"))
        with open(os.path.join(d, "solver_slab.xml"), "w", encoding="utf-8") as fh:
            fh.write(xml)
        return d

    for sc in scales:
        name = f"gks_x{sc:.3f}"
        cell = f"ttp_apd_gks_x{sc:.3f}.xml"
        text, val = ttp_scaled(base_text, sc, f"make_apd_slab.py: {a.base} with {PARAM} x{sc:g} ({base_val:g} to "
                                              f"{base_val * sc:.6g}); every other line unchanged")
        write_run(name, cell, text, f"{a.base} with {PARAM} x{sc:g}")
        runs.append(dict(name=name, kind="scale", scale=sc, file=cell, value=val))
        say(f"  {name:22s} {PARAM} {val:.6g} (x{sc:g})")
    for f in a.references:
        name = "ref_" + f.replace("ttp_", "").replace("_parameters.xml", "").replace(".xml", "")
        text = open(os.path.join(tdir, f), encoding="utf-8").read()
        write_run(name, f, text, f"{f} unchanged")
        runs.append(dict(name=name, kind="reference", file=f, md5=md5(os.path.join(tdir, f)),
                         value=ttp_value(text)))
        say(f"  {name:22s} {f} unchanged ({PARAM} {ttp_value(text):g})")

    manifest = dict(made_by="make_apd_slab.py", template=os.path.abspath(a.template), base_file=a.base,
                    base_md5=md5(base_src), param=PARAM, base_value=base_val, dt=dt, iso=s["iso"], aniso=s["aniso"],
                    length=a.length, width=a.width, window=[0.35, 0.65], t_end=steps * dt, frame_ms=save * dt,
                    runs=runs)
    with open(os.path.join(a.outdir, "apd_slab_runs.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    run_script(os.path.join(a.outdir, "run_all.sh"), [r["name"] for r in runs], a.solver, a.np)
    say(f"\nSettings copied from {a.template}: Time_step_size {s['dt']}, spectral radius {s['rho']}, Coupled "
        f"{s['coupled']}, iterations {s['min_it']}-{s['max_it']}, {s['model']} with ODE solver {s['ode']}, the <LS> "
        f"block, stimulus {s['amp']} for {s['dur']} ms from {s['start']} ms.")
    say(f"Wrote {len(runs)} run folders, {os.path.join(a.outdir, 'run_all.sh')} ({a.np} processes per run) and "
        f"{os.path.join(a.outdir, 'apd_slab_runs.json')}.")
    say("Then: python output/pipeline/measure_apd_slab.py " + a.outdir)
    with open(os.path.join(a.outdir, "apd_slab_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.outdir, 'apd_slab_report.txt')}")


if __name__ == "__main__":
    main()
