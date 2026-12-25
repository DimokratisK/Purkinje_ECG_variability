#!/usr/bin/env python3
"""
make_septal_layer.py -- a new run folder that differs from an existing one in the speed of the fast layer on the LV
                        side of the septum and, optionally, in the start times of named stimulus sites and in the
                        pulse amplitude of the stimulus blocks.

Why
  R22 (run_apd1), the best set-up so far, does not give a normal ECG: the q in V5 and V6 is 44% and 40% of R. A
  virtual test on R22's result (Runs_Log.xlsx, Methods 'Lever screen') found one set-up that meets every criterion of
  a normal ECG but the R/S transition (still at V5): the fast layer on the LV side of the septum at 1.5 m/s instead of
  2.0 and the LV septal site firing 5 ms after the other LV sites. This script builds that set-up for the solver.
  12 Nov 2026: in R26 (case 03) two of the five blocks fired late from the same pulse: the median Vm of RV_sept's
  block crossed -20 mV 9.9 ms after its start and LV_post's 8.0 ms after, against 2.6-4.6 ms for every block of R24
  and R25. The blocks were sized (place_stimuli_5pt.py) before the fast layer existed, and the layer's cells now drain
  most of the pulse. --amp sets a stronger pulse; the capture check shows whether every block fires.

The cells
  LV-side septal layer = the cells of the fast layer's LV part (fast_layer 12 of the diag mesh, make_fast_layer.py) in
  the septum (region 2 of the diag mesh, from ventricles_layers.vtu), the largest piece of them (cells sharing nodes):
  on healthy case 01 another 261 region 2 cells lie apart, about 36 mm away at the lateral base, and are left as they
  are. The septum's cells lie in several layer domains, one per APD band (make_apd_gradient.py). Each of those domains
  that holds at least --min-share (default 1%) of them gets a new domain with the lowest free ID (the solver allows at
  most 30), whose block is the old block (same TP06 file, same everything) with the new isotropic conductivity. Cells
  in domains under that share keep the old speed, so that no domain ID is spent on a few cells (healthy case 01: 157
  of 28,646 cells, in domains 2 and 24). Nodes, tetrahedra, fibres and the domain of every other cell are unchanged.

The conductivity
  Read off the layer slab calibration (layer_cv_report.txt of measure_layer_cv.py): its runs at the heart's time step
  with fibres along x, log speed quadratic in log conductivity, as measure_layer_cv.py fits them. The same fit at that
  calibration's target must give the heart's present layer conductivity (within 0.1%), which shows the calibration is
  this layer's. Slab check: the calibration's check run (--slab) copied into <to>/slab_check with the new
  conductivity; run_slab_check.sh there runs it (about 20 s on 4 processes) and measures the layer speed with the method
  of measure_layer_cv.py (this script with --measure): it must be within 2% of --speed.

The pulse and the capture check
  --amp sets the <Amplitude> of every stimulus block (duration and cycle length unchanged). capture_check/ holds the
  run's XML for the heart's first 20 ms with a frame every 1 ms, reading the mesh and the input files from the run
  folder (../). run_checks.sh runs the slab check and this short run, then measures both (--measure). Capture: the
  median Vm of each block's own nodes (the nodes of its cells) must cross -20 mV within 5 ms of the block's start
  time (every block of R24 and R25: 2.6-4.6 ms; R26's late blocks: 8.0 and 9.9 ms).

Writes, in --to (a new run folder)
  solver_<name>.xml       the --from XML with the new domains, the new mesh name, the --start times, the --amp pulse
                          and a header note; the script compares the two XMLs element by element
  <name>.vtu              the --from mesh with the new DOMAIN_ID
  the TP06 and electrode files the XML needs, copied byte for byte
  slab_check/             slab.vtu, solver_slab.xml, its TP06 file, run_slab_check.sh (slab check alone)
  capture_check/          solver_capture.xml
  run_checks.sh           the slab check and the capture check, then both measured
  septal_layer_report.txt, septal_layer.json, septal_layer_map.png

Usage (from SimVascular_project_files)
  python output/pipeline/make_septal_layer.py --from healthy_03_5pt/run_apd1 --to healthy_03_5pt/run_sept2 \\
         --speed 1.25 --start LV_sept=6 LV_ant=6 --amp -142.856 --name healthy03_5pt_sept \\
         --calibration healthy_01_5pt/slab_layer/layer_cv_report.txt --slab healthy_01_5pt/slab_layer/check_x
  bash healthy_03_5pt/run_sept2/run_checks.sh
  cd healthy_03_5pt/run_sept2 && mpiexec -n 8 /opt/svmultiphysics/2026-10-20/bin/svmultiphysics \\
         solver_healthy03_5pt_sept.xml
  python output/pipeline/make_septal_layer.py --measure healthy_03_5pt/run_sept2 [more run folders]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import textwrap
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_apd_gradient import MAX_ID, template_domains  # noqa: E402
from make_fast_layer import read_vtu, save_vtu, set_domain, tets_of  # noqa: E402
from make_layer_slab import LAYER_DOMAIN  # noqa: E402
from measure_layer_cv import fit_runs, measure  # noqa: E402
from retime_sites import stim_blocks, strip_comments  # noqa: E402

LINES, FAILED = [], []
REPORT, META, CHECK_DIR = "septal_layer_report.txt", "septal_layer.json", "slab_check"
CAPTURE_DIR, CAPTURE_MS, CAPTURE_FRAME_MS, CAPTURE_LIMIT_MS = "capture_check", 20.0, 1.0, 5.0
ISO = r"(<Isotropic_conductivity>)\s*[-+0-9.eE]+\s*(</Isotropic_conductivity>)"
AMP = r"(<Amplitude>)\s*[-+0-9.eE]+\s*(</Amplitude>)"
PATHS = (r"(<(Mesh_file_path|Fiber_direction_file_path|Domain_file_path|Include_xml|X_coords_file_path|"
         r"Y_coords_file_path|Z_coords_file_path)>)\s*([^<\s]+)\s*(</\2>)")
COUNT = r"[\d,]+ tets, [\d.]+ mL"


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def rel(p):
    return os.path.relpath(p)


def canon(el):
    """An element as a list of (tag, text, sorted attributes) over its subtree (comments already stripped)."""
    return [(e.tag, (e.text or "").strip(), sorted(e.attrib.items())) for e in el.iter()]


def parse(raw):
    return ET.fromstring(strip_comments(raw).encode("utf-8"))


def calibration(path, dt):
    """The runs of layer_cv_report.txt that measure_layer_cv.py fits (layer_D* and check_x) at time step dt with the
    fibres along x, as (name, conductivity, speed); and the target the report was made for."""
    pts, target = [], None
    for line in open(path, encoding="utf-8"):
        t = re.search(r"; target ([\d.]+) m/s", line)
        if t and target is None:
            target = float(t.group(1))
        m = re.match(r"\s+(\S+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+([xy?])\s+(\d+\.\d+)\s", line)
        if m and (m.group(1).startswith("layer_D") or m.group(1) == "check_x") and m.group(4) == "x" \
                and abs(float(m.group(3)) - dt) < 1e-9:
            pts.append((m.group(1), float(m.group(2)), float(m.group(5))))
    return pts, target


def node_pieces(T, cells, n_nodes):
    """Connected pieces of a set of cells, two cells being connected when they share a node (the solver's unknowns
    are nodal, so cells that share a node are coupled)."""
    A = coo_matrix((np.ones(4 * len(cells)), (np.repeat(np.arange(len(cells)), 4), T[cells].ravel())),
                   shape=(len(cells), n_nodes)).tocsr()
    return connected_components(A @ A.T, directed=False)


def draw_map(path, T, gd, fl, lv_val, sel, stray, slowed, new_ids, site_doms, dom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pt = lambda k: vtk_to_numpy(gd.GetPointData().GetArray(k)).astype(float)
    zl, rot = pt("uvc_longitudinal"), pt("uvc_rotational")
    zc = zl[T].mean(1)
    rc = np.arctan2(np.sin(rot[T]).mean(1), np.cos(rot[T]).mean(1))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    lv = fl == lv_val
    for cells, col, lab in ((lv & ~sel & ~stray, "0.75", "LV layer, unchanged"),
                            (slowed, "tab:red", f"LV side of the septum, slowed (domains {', '.join(map(str, new_ids))})"),
                            (sel & ~slowed, "k", "LV side of the septum, kept (small domains)"),
                            (stray, "tab:blue", "septum-labelled cells away from the septum, unchanged")):
        idx = np.flatnonzero(cells)
        if len(idx) > 40000:
            idx = rng.choice(idx, 40000, replace=False)
        if len(idx):
            ax.scatter(rc[idx], zc[idx], s=0.6 if col in ("0.75", "tab:red") else 3, color=col, alpha=0.6, rasterized=True,
                       label=f"{lab}: {int(cells.sum()):,} cells")
    for nm, d in site_doms.items():
        if nm.startswith("LV"):
            nn = np.unique(T[dom == d])
            r_ = float(np.arctan2(np.sin(rot[nn]).mean(), np.cos(rot[nn]).mean()))
            ax.plot(r_, zl[nn].mean(), "*", ms=13, color="gold", mec="k")
            ax.annotate(nm, (r_, zl[nn].mean()), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, 1)
    ax.set_xlabel("uvc_rotational (rad)")
    ax.set_ylabel("uvc_longitudinal (0 apex, 1 base)")
    ax.set_title("LV fast layer by cell centroid (stars: LV stimulus blocks)", fontsize=10)
    ax.legend(loc="lower left", fontsize=7, markerscale=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(a):
    xmls = sorted(glob.glob(os.path.join(a.src, "solver_*.xml")))
    if len(xmls) != 1:
        sys.exit(f"{a.src}: expected one solver_*.xml, found {len(xmls)}")
    if os.path.isdir(a.dst) and os.listdir(a.dst):
        sys.exit(f"{a.dst} exists and is not empty: give a new run folder")
    if not a.speed or a.speed <= 0:
        sys.exit("--speed: give the layer speed in m/s, e.g. 1.5")
    if not 0 <= a.min_share < 1:
        sys.exit("--min-share must be between 0 and 1")
    xml_path = xmls[0]
    raw = open(xml_path, encoding="utf-8").read()
    root, doms = template_domains(raw)
    dt = float(root.find("GeneralSimulationParameters").findtext("Time_step_size"))
    mesh_name = root.find("Add_mesh").findtext("Mesh_file_path").strip()
    if not mesh_name.endswith(".vtu"):
        sys.exit(f"{xml_path}: the mesh {mesh_name} is not a .vtu")
    out_mesh, out_xml_name = a.name + ".vtu", f"solver_{a.name}.xml"
    if out_mesh == mesh_name:
        sys.exit(f"--name {a.name}: the new mesh needs a name other than {mesh_name}")
    parent = os.path.dirname(os.path.abspath(a.src))
    diag = a.diag or os.path.join(a.src, mesh_name[:-4] + "_diag.vtu")
    cal_path = a.calibration or os.path.join(parent, "slab_layer", "layer_cv_report.txt")
    slab = a.slab or os.path.join(parent, "slab_layer", "check_x")
    for p in (diag, cal_path, os.path.join(slab, "solver_slab.xml"), os.path.join(a.src, mesh_name)):
        if not os.path.isfile(p):
            sys.exit(f"{p} not found")
    layer_ids = sorted(i for i, d in doms.items() if not d["stim"] and d["aniso"] == 0)
    d_old = sorted({doms[i]["iso"] for i in layer_ids})
    if len(d_old) != 1:
        sys.exit(f"the fast-layer domains {layer_ids} do not share one conductivity: {d_old}")
    d_old = d_old[0]
    blocks = stim_blocks(raw)
    want = {}
    for item in a.start or []:
        if "=" not in item:
            sys.exit(f"--start {item}: use SITE=MS")
        k, v = item.split("=", 1)
        if k not in blocks:
            sys.exit(f"--start {k}: no such site; the XML has {', '.join(blocks)}")
        want[k] = float(v)
    amp_old = {}
    for k, (_, blk, _) in blocks.items():
        f_ = re.findall(r"<Amplitude>\s*([-+0-9.eE]+)\s*</Amplitude>", blk)
        if len(f_) != 1:
            sys.exit(f"site {k}: not one <Amplitude> in its stimulus")
        amp_old[k] = float(f_[0])
    if a.amp is not None and not (a.amp != 0 and all(np.sign(v) == np.sign(a.amp) for v in amp_old.values())):
        sys.exit(f"--amp {a.amp:g}: give an amplitude of the same sign as the XML's ({sorted(set(amp_old.values()))})")
    amp_txt = lambda x: format(x, ".10g")
    old_amps = ", ".join(amp_txt(v) for v in sorted(set(amp_old.values())))

    say("make_septal_layer.py: the fast layer on the LV side of the septum at a new speed")
    say(f"  from {rel(xml_path)} (mesh {mesh_name}, diag {rel(diag)}); to {rel(a.dst)}")
    say(f"  fast-layer domains {layer_ids}, isotropic {d_old:.6f} mm2/ms; time step {dt:g} ms")
    if a.amp is not None:
        say(f"  stimulus pulse: amplitude {old_amps} -> {amp_txt(a.amp)} in the {len(blocks)} stimulus blocks "
            f"(duration and cycle length unchanged)")

    # ---- the cells
    g = read_vtu(os.path.join(a.src, mesh_name))
    T = tets_of(g)
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)
    gd = read_vtu(diag)
    if not (np.array_equal(vtk_to_numpy(gd.GetPoints().GetData()), vtk_to_numpy(g.GetPoints().GetData()))
            and np.array_equal(tets_of(gd), T)):
        sys.exit(f"{diag} does not have the mesh's nodes and tetrahedra")

    def cell(k):
        arr = gd.GetCellData().GetArray(k)
        if arr is None:
            sys.exit(f"{diag}: no cell array {k}")
        return vtk_to_numpy(arr).astype(np.int32)
    fl, region, chamber = cell("fast_layer"), cell("region"), cell("chamber")
    if not np.array_equal(cell("DOMAIN_ID"), dom):
        sys.exit(f"{diag}: its DOMAIN_ID is not the mesh's (a diag mesh of another run?)")
    if set(np.unique(dom).tolist()) != set(doms):
        sys.exit(f"the mesh's domains {sorted(set(np.unique(dom).tolist()))} are not the XML's {sorted(doms)}")
    X = P[T]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
    del X
    sel0 = (fl == a.lv_layer) & (region == 2)
    if not sel0.any():
        sys.exit(f"no cells with fast_layer {a.lv_layer} in region 2 (septum)")
    idx = np.flatnonzero(sel0)
    npc, lab = node_pieces(T, idx, len(P))
    big = int(np.bincount(lab).argmax())
    sel = np.zeros(len(T), bool)
    sel[idx[lab == big]] = True
    stray = sel0 & ~sel
    total = int(sel.sum())
    by = {int(d): int(n) for d, n in zip(*np.unique(dom[sel], return_counts=True))}
    if not set(by) <= set(layer_ids):
        sys.exit(f"some of these cells are in domains {sorted(set(by) - set(layer_ids))}, not fast-layer domains")
    moved = sorted(d for d, n in by.items() if n / total >= a.min_share)
    kept = sorted(d for d in by if d not in moved)
    free = [i for i in range(1, MAX_ID + 1) if i not in doms]
    if len(free) < len(moved):
        sys.exit(f"{len(moved)} new domains needed, only {len(free)} IDs free up to {MAX_ID} ({free}): raise --min-share")
    new_id = dict(zip(moved, free))
    dom2 = dom.copy()
    for d, nd in new_id.items():
        dom2[sel & (dom == d)] = nd
    slowed = np.isin(dom2, list(new_id.values()))
    lv_layer = fl == a.lv_layer
    say(f"\nLV-side septal layer (fast_layer {a.lv_layer}, region 2): {int(sel0.sum()):,} of the {int(lv_layer.sum()):,} "
        f"LV layer cells in {npc} piece(s) (cells sharing nodes)")
    if stray.any():
        pt = lambda k: vtk_to_numpy(gd.GetPointData().GetArray(k)).astype(float)
        zl_, rot_ = pt("uvc_longitudinal"), pt("uvc_rotational")
        cen = P[T[sel]].mean(1)
        from scipy.spatial import cKDTree
        for k in sorted(set(lab.tolist()) - {big}, key=lambda k: -np.sum(lab == k)):
            cs = idx[lab == k]
            dist = cKDTree(cen).query(P[T[cs]].mean(1))[0]
            nn = np.unique(T[cs])
            say(f"  left unchanged: a separate piece of {len(cs):,} cells, {np.median(dist):.0f} mm from the septum's piece (uvc z "
                f"{zl_[nn].min():.2f}-{zl_[nn].max():.2f}, rotational {np.degrees(np.arctan2(np.sin(rot_[nn]).mean(), np.cos(rot_[nn]).mean())):.0f} "
                f"deg; domains {', '.join(f'{d}: {n}' for d, n in zip(*np.unique(dom[cs], return_counts=True)))}): "
                f"region 2 cells away from the septum")
    say(f"  the septum's piece: {total:,} cells, {vol[sel].sum() / 1000:.1f} mL")
    for d in sorted(by):
        s = sel & (dom == d)
        say(f"  domain {d:2d}: {by[d]:6,} cells ({100 * by[d] / total:4.1f}%), {vol[s].sum() / 1000:4.2f} mL -> "
            + (f"new domain {new_id[d]}" if d in new_id else f"kept at {d_old:.6f} (under {100 * a.min_share:g}%)"))
    say(f"  slowed: {int(slowed.sum()):,} cells ({100 * slowed.sum() / total:.1f}%); kept: "
        f"{int((sel & ~slowed).sum()):,}")

    # ---- the conductivity
    pts, target0 = calibration(cal_path, dt)
    say(f"\nConductivity from {rel(cal_path)} (runs at dt {dt:g} ms, fibres along x):")
    for nm, D, v in pts:
        say(f"  {nm:16s} D {D:7.4f} mm2/ms  {v:6.3f} m/s")
    if len(pts) < 4 or target0 is None:
        sys.exit(f"{cal_path}: needs 4 or more layer runs at dt {dt:g} ms with fibres along x and its target speed")
    f, solve, deg, worst, coef = fit_runs([(D, v) for _, D, v in pts])
    d_fit, d_target0 = solve(a.speed), solve(target0)
    if d_fit is None or d_target0 is None:
        sys.exit("the calibration's fit does not reach the speed near its runs")
    d_new = round(float(a.conductivity), 6) if a.conductivity else round(d_fit, 6)
    say(f"  fit: log speed quadratic in log conductivity, largest misfit {100 * worst:.2f}%")
    say(f"  {a.speed:g} m/s: {d_fit:.6f} mm2/ms" + (f"; --conductivity {d_new:.6f} used instead" if a.conductivity
                                                 else f"; used: {d_new:.6f}"))
    say("\nChecks of the conductivity")
    check(f"the calibration is this layer's: its fit at its target {target0:g} m/s gives the present layer value",
          abs(d_target0 / d_old - 1) <= 1e-3, f"{d_target0:.6f} vs {d_old:.6f} mm2/ms ({100 * (d_target0 / d_old - 1):+.3f}%)")
    Ds = [p[1] for p in pts]
    check("no extrapolation", min(Ds) <= d_fit <= max(Ds), f"{d_fit:.4f} within the runs' {min(Ds):g}-{max(Ds):g}")
    check("fit misfit under 1%", worst < 0.01, f"{100 * worst:.2f}%")

    # ---- XML
    new = raw
    vtxt = lambda m: f"{int(m.sum()):,} tets, {vol[m].sum() / 1000:.1f} mL"
    add = []
    for d, nd in new_id.items():
        blk = doms[d]["text"]
        c_old = re.search(r"<!--(.*?)-->", blk, flags=re.S).group(1).strip()
        b_src, k1 = re.subn(COUNT, vtxt(dom2 == d), blk, count=1)
        lab = f"fast endocardial layer on the LV side of the septum ({a.speed:g} m/s; cells from domain {d})"
        c_core = re.sub(COUNT, vtxt(dom2 == nd), c_old, count=1)
        c_new = c_core.replace("fast endocardial layer", lab, 1) if c_core.startswith("fast endocardial layer") \
            else f"{lab}: {c_core}"
        b = blk.replace(f'<Domain id="{d}">', f'<Domain id="{nd}">', 1).replace(c_old, c_new, 1)
        b, k2 = re.subn(ISO, rf"\g<1> {d_new:.6f} \g<2>", b)
        if k1 != 1 or k2 != 1 or new.count(blk) != 1 or "--" in c_new:
            sys.exit(f"could not edit domain {d} of {xml_path}")
        new = new.replace(blk, b_src, 1)
        add.append(b)
    k = new.rfind("</Domain>")
    k = new.index("\n", k) + 1
    new = new[:k] + "".join(add) + new[k:]
    sb = stim_blocks(new)
    new_t = {kk: want.get(kk, t) for kk, (_, _, t) in sb.items()}
    lv = [t for kk, t in new_t.items() if kk.startswith("LV")]
    onset = min(lv) if lv else min(new_t.values())
    for kk, (did, blk, t_old) in sb.items():
        b2 = blk
        if kk in want:
            b2, nrep = re.subn(r"(<Start_time>)\s*[-+0-9.eE]+\s*(</Start_time>)", rf"\g<1> {new_t[kk]:.1f} \g<2>", b2)
            if nrep != 1:
                sys.exit(f"site {kk}: not one <Start_time>")
        if a.amp is not None:
            b2, nrep = re.subn(AMP, rf"\g<1> {amp_txt(a.amp)} \g<2>", b2)
            if nrep != 1:
                sys.exit(f"site {kk}: not one <Amplitude>")
        b2 = re.sub(r"fires [-+0-9.]+ ms after LV onset", f"fires {new_t[kk] - onset:g} ms after LV onset", b2)
        if b2 != blk:
            if new.count(blk) != 1:
                sys.exit(f"site {kk}: its block is not unique in the XML")
            new = new.replace(blk, b2)
    new, nm = re.subn(r"(<(Mesh|Fiber_direction|Domain)_file_path>)\s*[^<\s]+\s*(</\2_file_path>)",
                      rf"\g<1> {out_mesh} \g<3>", new)
    if nm != 3:
        sys.exit(f"{xml_path}: expected 3 mesh file paths, found {nm}")
    new = new.replace(f"Needs in the run folder: {mesh_name}", f"Needs in the run folder: {out_mesh}", 1)
    rng_txt = lambda ids: ", ".join(map(str, ids))
    note = (f"Fast layer on the LV side of the septum at {a.speed:g} m/s (make_septal_layer.py, from "
            f"{os.path.normpath(a.src)}): mesh {out_mesh} = {mesh_name} with its {int(slowed.sum()):,} cells of that "
            f"layer (fast_layer {a.lv_layer} and region 2 of {os.path.basename(diag)}) in domains {rng_txt(moved)} moved "
            f"to domains {rng_txt(new_id.values())} (same APD bands and TP06 files), isotropic {d_new:.6f} mm2/ms "
            + (f"(given with the conductivity option; the layer slab calibration gives {d_fit:.6f}; slab check in "
                f"{CHECK_DIR}/)"
               if a.conductivity else f"(layer slab calibration, dt {dt:g} ms; slab check in {CHECK_DIR}/)")
            + (f"; its {int((sel & ~slowed).sum()):,} cells in domains {rng_txt(kept)} keep {d_old:.6f}" if kept else "")
            + (f"; {int(stray.sum()):,} region 2 cells away from the septum (separate piece) are not changed"
               if stray.any() else "")
            + "." + (" Site timing: " + ", ".join(f"{kk} {blocks[kk][2]:g} -> {new_t[kk]:g} ms" for kk in want) + "."
                     if want else "")
            + (f" Stimulus pulse amplitude {old_amps} -> {amp_txt(a.amp)} in the {len(blocks)} blocks (duration "
               f"unchanged; capture check in {CAPTURE_DIR}/)." if a.amp is not None else "") + " Nothing else changed.")
    note = "".join("     " + ln + "\n" for ln in textwrap.wrap(note, 112, break_on_hyphens=False,
                                                                 break_long_words=False))
    if "--" in note:
        sys.exit("internal error: '--' in the header note")
    m = list(re.finditer(r"\n[ \t]*=+[ \t]*-->", new))
    if not m:
        sys.exit("no header comment ending '===== -->' to add the note to")
    k0 = m[0].start() + 1
    new = new[:k0] + note + new[k0:]
    os.makedirs(a.dst, exist_ok=True)
    out_xml = os.path.join(a.dst, out_xml_name)
    with open(out_xml, "w", encoding="utf-8") as fh:
        fh.write(new)

    # ---- mesh and inputs
    set_domain(g, dom2)
    save_vtu(g, os.path.join(a.dst, out_mesh))
    need = set()
    for tag in ("Include_xml", "X_coords_file_path", "Y_coords_file_path", "Z_coords_file_path"):
        need |= {e.text.strip() for e in root.iter(tag) if e.text and e.text.strip()}
    for fn in sorted(need):
        sp = os.path.join(a.src, fn)
        if not os.path.isfile(sp):
            sys.exit(f"{sp} is named in the XML but missing")
        shutil.copyfile(sp, os.path.join(a.dst, fn))

    # ---- slab check
    sdir = os.path.join(a.dst, CHECK_DIR)
    os.makedirs(sdir)
    sraw = open(os.path.join(slab, "solver_slab.xml"), encoding="utf-8").read()
    sroot = parse(sraw)
    sdom = {int(e.get("id")): e for e in sroot.find("Add_equation").findall("Domain")}
    if LAYER_DOMAIN not in sdom or float(sdom[LAYER_DOMAIN].findtext("Anisotropic_conductivity")) != 0.0 or \
            abs(float(sroot.find("GeneralSimulationParameters").findtext("Time_step_size")) - dt) > 1e-12:
        sys.exit(f"{slab}: not a layer slab run at dt {dt:g} ms (layer domain {LAYER_DOMAIN}, anisotropic 0)")
    sblk = re.search(rf'[ \t]*<Domain id="{LAYER_DOMAIN}">.*?</Domain>', sraw, flags=re.S).group(0)
    sb2, k3 = re.subn(ISO, rf"\g<1> {d_new:.6f} \g<2>", sblk)
    if k3 != 1:
        sys.exit(f"{slab}: could not set the layer conductivity")
    snew = sraw.replace(sblk, sb2, 1)
    snote = (f"     make_septal_layer.py: {rel(slab)} with the layer (domain {LAYER_DOMAIN}) at {d_new:.6f} "
             f"mm2/ms\n     for {a.speed:g} m/s; nothing else changed (the lines below give the original's values).\n")
    if "--" in snote:
        sys.exit("internal error: '--' in the slab XML note")
    k4 = snew.index("<!--")
    k4 = snew.index("\n", k4) + 1
    snew = snew[:k4] + snote + snew[k4:]
    with open(os.path.join(sdir, "solver_slab.xml"), "w", encoding="utf-8") as fh:
        fh.write(snew)
    sneed = set()
    for tag in ("Mesh_file_path", "Fiber_direction_file_path", "Domain_file_path", "Include_xml"):
        sneed |= {e.text.strip() for e in sroot.iter(tag) if e.text and e.text.strip()}
    for fn in sorted(sneed):
        if not os.path.isfile(os.path.join(slab, fn)):
            sys.exit(f"{os.path.join(slab, fn)} is named in the slab XML but missing")
        shutil.copyfile(os.path.join(slab, fn), os.path.join(sdir, fn))
    sh = os.path.join(sdir, "run_slab_check.sh")
    with open(sh, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_septal_layer.py: runs the slab check of the septal layer's "
                 "conductivity, then measures its speed\n")
        fh.write('cd "$(dirname "$0")" || exit 1\necho "== slab check: layer at '
                 f'{d_new:.6f} mm2/ms, target {a.speed:g} m/s"\n')
        fh.write(f"mpiexec -n {a.np} {a.solver} solver_slab.xml > solver.log 2>&1 || "
                 '{ echo "   slab run failed: see $(pwd)/solver.log"; exit 1; }\n')
        fh.write(f'"{sys.executable}" "{os.path.abspath(__file__)}" --measure-slab ..\n')
    os.chmod(sh, 0o755)

    # ---- capture check: the run's XML for the first CAPTURE_MS ms, a frame every CAPTURE_FRAME_MS ms
    cdir = os.path.join(a.dst, CAPTURE_DIR)
    os.makedirs(cdir)
    n_steps, every = int(round(CAPTURE_MS / dt)), int(round(CAPTURE_FRAME_MS / dt))
    craw = open(out_xml, encoding="utf-8").read()
    craw, k5 = re.subn(r"(<Number_of_time_steps>)\s*\d+\s*(</Number_of_time_steps>)", rf"\g<1> {n_steps} \g<2>",
                       craw)
    craw, k6 = re.subn(r"(<Increment_in_saving_VTK_files>)\s*\d+\s*(</Increment_in_saving_VTK_files>)",
                       rf"\g<1> {every} \g<2>", craw)
    craw, k7 = re.subn(PATHS, lambda m_: f"{m_.group(1)} ../{m_.group(3)} {m_.group(4)}", craw)
    n_paths = sum(1 for e in parse(craw).iter() if e.tag in ("Mesh_file_path", "Fiber_direction_file_path",
                                                             "Domain_file_path", "Include_xml", "X_coords_file_path",
                                                             "Y_coords_file_path", "Z_coords_file_path"))
    if k5 != 1 or k6 != 1 or k7 != n_paths:
        sys.exit(f"capture check: could not edit the run length, frame interval or file paths ({k5}, {k6}, {k7}/{n_paths})")
    cnote = (f"     make_septal_layer.py: capture check of the stimulus blocks. This run's XML for {CAPTURE_MS:g} ms "
             f"({n_steps} steps)\n     with a frame every {every} steps, the mesh and input files read from the run "
             f"folder (../); nothing else\n     changed. run_checks.sh in the run folder runs it and measures it.\n")
    if "--" in cnote:
        sys.exit("internal error: '--' in the capture XML note")
    k8 = craw.index("<!--")
    k8 = craw.index("\n", k8) + 1
    craw = craw[:k8] + cnote + craw[k8:]
    with open(os.path.join(cdir, "solver_capture.xml"), "w", encoding="utf-8") as fh:
        fh.write(craw)
    rc = os.path.join(a.dst, "run_checks.sh")
    with open(rc, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/bash\n# written by make_septal_layer.py: the slab check of the septal layer's speed and the "
                 "capture check of the\n# stimulus blocks (the heart's first "
                 f"{CAPTURE_MS:g} ms), then both measured; run the heart only if both pass\n")
        fh.write('cd "$(dirname "$0")" || exit 1\n')
        fh.write(f'echo "== $(pwd): slab check (layer at {d_new:.6f} mm2/ms, target {a.speed:g} m/s, {a.np} processes)"\n')
        fh.write(f"(cd {CHECK_DIR} && mpiexec -n {a.np} {a.solver} solver_slab.xml > solver.log 2>&1) || "
                 f'{{ echo "   slab run failed: see $(pwd)/{CHECK_DIR}/solver.log"; exit 1; }}\n')
        fh.write(f'echo "== capture check: the heart\'s first {CAPTURE_MS:g} ms on {a.np_heart} processes"\n')
        fh.write(f"(cd {CAPTURE_DIR} && mpiexec -n {a.np_heart} {a.solver} solver_capture.xml > solver.log 2>&1) || "
                 f'{{ echo "   capture run failed: see $(pwd)/{CAPTURE_DIR}/solver.log"; exit 1; }}\n')
        fh.write(f'"{sys.executable}" "{os.path.abspath(__file__)}" --measure .\n')
    os.chmod(rc, 0o755)

    # ---- checks
    say("\nChecks of the run folder")
    r_old, r_new = parse(raw), parse(open(out_xml, encoding="utf-8").read())
    check("general settings unchanged", canon(r_old.find("GeneralSimulationParameters")) ==
          canon(r_new.find("GeneralSimulationParameters")), "GeneralSimulationParameters")
    mo, mn = r_old.find("Add_mesh"), r_new.find("Add_mesh")
    check("mesh paths: only the mesh name changed", [(e.tag, e.attrib) for e in mo.iter()] ==
          [(e.tag, e.attrib) for e in mn.iter()] and all((e.text or "").strip() == out_mesh for e in mn) and
          all((e.text or "").strip() == mesh_name for e in mo), f"{mesh_name} -> {out_mesh} (3 paths)")
    eo, en = r_old.find("Add_equation"), r_new.find("Add_equation")
    others = lambda e: [canon(c) for c in e if c.tag != "Domain"]
    check("equation settings, output, linear solver and ECG leads unchanged", others(eo) == others(en),
          f"{len(others(eo))} elements")
    do = {int(e.get("id")): e for e in eo.findall("Domain")}
    dn = {int(e.get("id")): e for e in en.findall("Domain")}
    check("domains: the old ones plus the new ones", sorted(dn) == sorted(set(do) | set(new_id.values())) and
          not set(do) & set(new_id.values()), f"{len(do)} + {len(new_id)} = {len(dn)}")
    site_of = {v[0]: kk for kk, v in blocks.items()}
    bad = []
    for i in do:
        co, cn = canon(do[i]), canon(dn[i])
        if i in site_of:
            kk = site_of[i]
            exp = {}
            if kk in want and blocks[kk][2] != want[kk]:
                exp["Start_time"] = want[kk]
            if a.amp is not None and amp_old[kk] != a.amp:
                exp["Amplitude"] = a.amp
            diff = [(x, y) for x, y in zip(co, cn) if x != y]
            if not (len(co) == len(cn) and len(diff) == len(exp) and
                    all(x[0] == y[0] and x[0] in exp and abs(float(y[1]) - exp[x[0]]) < 1e-9 for x, y in diff)):
                bad.append(i)
        elif co != cn:
            bad.append(i)
    check("old domains unchanged but the --start times and the --amp pulse", not bad, f"changed: {bad}" if bad else
          f"{len(do)} domains" + (f"; start times {', '.join(f'{kk} {want[kk]:g} ms' for kk in want)}" if want else "")
          + (f"; pulse amplitude {amp_txt(a.amp)}" if a.amp is not None else ""))
    bad = []
    for d, nd in new_id.items():
        co, cn = canon(do[d]), canon(dn[nd])
        diff = [(x, y) for x, y in zip(co, cn) if x != y]
        if not (len(co) == len(cn) and len(diff) == 2 and diff[0][0][0] == "Domain" and
                diff[0][1][2] == [("id", str(nd))] and diff[1][0][0] == "Isotropic_conductivity" and
                abs(float(diff[1][1][1]) - d_new) < 5e-7):
            bad.append(nd)
    check("new domains = their source domain with the new conductivity", not bad,
          ", ".join(f"{nd} from {d}" for d, nd in new_id.items()) + f", isotropic {d_new:.6f}")
    sb3 = stim_blocks(open(out_xml, encoding="utf-8").read())
    check("start times read back", all(abs(sb3[kk][2] - new_t[kk]) < 1e-9 for kk in blocks),
          ", ".join(f"{kk} {sb3[kk][2]:g}" for kk in sb3))
    amp3 = {kk: float(re.search(r"<Amplitude>\s*([-+0-9.eE]+)\s*</Amplitude>", sb3[kk][1]).group(1)) for kk in sb3}
    amp_want = {kk: (a.amp if a.amp is not None else amp_old[kk]) for kk in blocks}
    check("pulse amplitudes read back", all(abs(amp3[kk] - amp_want[kk]) < 1e-9 for kk in blocks),
          ", ".join(f"{kk} {amp_txt(amp3[kk])}" for kk in sb3))
    g2 = read_vtu(os.path.join(a.dst, out_mesh))
    d2 = vtk_to_numpy(g2.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)
    g0 = read_vtu(os.path.join(a.src, mesh_name))
    same_geo = (np.array_equal(vtk_to_numpy(g2.GetPoints().GetData()), vtk_to_numpy(g0.GetPoints().GetData())) and
                np.array_equal(tets_of(g2), T) and np.array_equal(vtk_to_numpy(g2.GetCellData().GetArray("FIB_DIR")),
                                                                 vtk_to_numpy(g0.GetCellData().GetArray("FIB_DIR"))))
    check("mesh: nodes, tetrahedra and fibres unchanged", same_geo, f"{len(P):,} nodes, {len(T):,} tetrahedra")
    ch = d2 != dom
    check("mesh: only the LV-side septal layer cells changed domain", np.array_equal(d2, dom2) and
          np.array_equal(ch, sel & np.isin(dom, moved)) and bool(np.all(chamber[ch] == 1)),
          f"{int(ch.sum()):,} cells, all LV-labelled, all fast_layer {a.lv_layer} and region 2")
    check("the slowed cells form one piece (cells sharing nodes)", node_pieces(T, np.flatnonzero(slowed), len(P))[0] == 1,
          f"{int(slowed.sum()):,} cells")
    check(f"domain IDs of the mesh = those of the XML, at most {MAX_ID}",set(np.unique(d2).tolist()) == set(dn) and
          max(dn) <= MAX_ID, f"{sorted(dn)}")
    same = all(md5(os.path.join(a.src, fn)) == md5(os.path.join(a.dst, fn)) for fn in need)
    check("TP06 and electrode files copied byte for byte", same, f"{len(need)} files")
    s_old, s_new = parse(sraw), parse(open(os.path.join(sdir, "solver_slab.xml"), encoding="utf-8").read())
    diff = [(x, y) for x, y in zip(canon(s_old), canon(s_new)) if x != y]
    check("slab check: the calibration's check run with only the layer conductivity changed",
          len(canon(s_old)) == len(canon(s_new)) and len(diff) == 1 and diff[0][0][0] == "Isotropic_conductivity" and
          abs(float(diff[0][1][1]) - d_new) < 5e-7 and all(md5(os.path.join(slab, fn)) == md5(os.path.join(sdir, fn))
                                                            for fn in sneed),
          f"{rel(slab)} -> {rel(sdir)}, layer {float(sdom[LAYER_DOMAIN].findtext('Isotropic_conductivity')):.6f} -> "
          f"{d_new:.6f}; {', '.join(sorted(sneed))} copied")
    c_run, c_cap = parse(open(out_xml, encoding="utf-8").read()), parse(open(os.path.join(cdir, "solver_capture.xml"),
                                                                          encoding="utf-8").read())
    pt_tags = ("Mesh_file_path", "Fiber_direction_file_path", "Domain_file_path", "Include_xml", "X_coords_file_path",
               "Y_coords_file_path", "Z_coords_file_path")
    cdiff = [(x, y) for x, y in zip(canon(c_run), canon(c_cap)) if x != y]
    ok_c = len(canon(c_run)) == len(canon(c_cap)) and all(
        (x[0] == y[0] == "Number_of_time_steps" and y[1] == str(n_steps)) or
        (x[0] == y[0] == "Increment_in_saving_VTK_files" and y[1] == str(every)) or
        (x[0] == y[0] and x[0] in pt_tags and y[1] == "../" + x[1] and os.path.isfile(os.path.join(cdir, y[1])))
        for x, y in cdiff)
    check("capture check: the run's XML with only the run length, the frame interval and the file paths changed",
          ok_c, f"{CAPTURE_DIR}/solver_capture.xml: {n_steps} steps ({CAPTURE_MS:g} ms), a frame every {every} steps, "
                f"{n_paths} file paths to ../ (all found)")

    # ---- record, figure, report
    meta = dict(script="make_septal_layer.py", src=os.path.normpath(a.src), dst=os.path.normpath(a.dst),
                xml=out_xml_name, mesh=out_mesh, speed=a.speed, conductivity=d_new, conductivity_fit=d_fit,
                old_conductivity=d_old, calibration=rel(cal_path), calibration_points=pts,
                calibration_target=target0, slab_template=rel(slab), tolerance=a.tolerance,
                lv_layer=a.lv_layer, min_share=a.min_share, cells=by, new_domains=new_id, kept_domains=kept,
                slowed=int(slowed.sum()), kept_cells=int((sel & ~slowed).sum()), stray_cells=int(stray.sum()),
                start=want, start_times=new_t, amp=a.amp, amp_old=amp_old,
                capture=dict(dir=CAPTURE_DIR, ms=CAPTURE_MS, frame_ms=CAPTURE_FRAME_MS, limit_ms=CAPTURE_LIMIT_MS,
                             np=a.np_heart), failed=list(FAILED))
    with open(os.path.join(a.dst, META), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    fd = gd.GetFieldData()
    sites = {}
    if fd.GetAbstractArray("site_names") is not None and fd.GetArray("site_domains") is not None:
        nms = fd.GetAbstractArray("site_names")
        sites = {str(nms.GetValue(i)): int(v) for i, v in enumerate(vtk_to_numpy(fd.GetArray("site_domains")))}
    try:
        draw_map(os.path.join(a.dst, "septal_layer_map.png"), T, gd, fl, a.lv_layer, sel, stray, slowed,
                 list(new_id.values()), sites, dom)
        say(f"\nwrote {rel(os.path.join(a.dst, 'septal_layer_map.png'))}")
    except Exception as exc:
        say(f"\nfigure not drawn: {exc}")
    say(f"wrote {rel(a.dst)}: {out_xml_name}, {out_mesh}, {len(need)} input files, {CHECK_DIR}/, {CAPTURE_DIR}/, "
        f"run_checks.sh, {META}")
    if FAILED:
        say("\nFAILED: " + ", ".join(FAILED) + " -- do not run this folder")
    else:
        say(f"\nNext: bash {rel(rc)}  (slab check about 20 s, the layer within {100 * a.tolerance:g}% of {a.speed:g} m/s; "
            f"capture check: the heart's first {CAPTURE_MS:g} ms on {a.np_heart} processes, every block firing within "
            f"{CAPTURE_LIMIT_MS:g} ms of its start)")
        say(f"then, if both pass: cd {rel(a.dst)} && mpiexec -n {a.np_heart} {a.solver} {out_xml_name}")
    with open(os.path.join(a.dst, REPORT), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    if FAILED:
        sys.exit(1)


def measure_check(run):
    """The slab check of a run folder made by this script."""
    del LINES[:]
    meta = json.load(open(os.path.join(run, META), encoding="utf-8"))
    sdir = os.path.join(run, CHECK_DIR)
    r = measure(sdir, SimpleNamespace(threshold=-20.0, window=(8.0, 4.0)))
    say(f"Slab check of {meta['dst']} ({meta['dst']}/{CHECK_DIR}): layer at {meta['conductivity']:.6f} mm2/ms, "
        f"target {meta['speed']:g} m/s, tolerance {100 * meta['tolerance']:g}%")
    ok = bool(r["ok"])
    if not ok:
        say(f"  no speed: {r['note']}")
    else:
        e = r["v"] / meta["speed"] - 1
        ok = abs(e) <= meta["tolerance"]
        say(f"  layer speed {r['v']:.3f} m/s ({100 * e:+.1f}%; halves {r['halves'][0]:.3f} / {r['halves'][1]:.3f}, "
            f"scatter {r['sd']:.2f} ms over {r['n']} nodes)" + (f"; note: {r['note']}" if r["note"] else ""))
        pts = [(D, v) for _, D, v in meta["calibration_points"]] + [(meta["conductivity"], r["v"])]
        refined = fit_runs(pts)[1](meta["speed"])
        if ok:
            say(f"  PASS: the layer runs at {meta['speed']:g} m/s within {100 * meta['tolerance']:g}%" +
                (f"; the capture check too must pass ({CAPTURE_DIR}/)" if os.path.isdir(os.path.join(run, CAPTURE_DIR))
                 else f"; run the heart: cd {meta['dst']} && mpiexec -n 8 "
                      f"/opt/svmultiphysics/2026-10-20/bin/svmultiphysics {meta['xml']}"))
        else:
            say(f"  FAIL: do not run {meta['dst']}. With this check in the fit, {meta['speed']:g} m/s needs "
                f"{refined:.6f} mm2/ms: build a new folder with make_septal_layer.py ... --conductivity {refined:.6f}")
    with open(os.path.join(sdir, "slab_check_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    with open(os.path.join(run, REPORT), "a", encoding="utf-8") as fh:
        fh.write("\n" + "\n".join(LINES) + "\n")
    return ok


def capture_frames(cdir):
    """The capture run's frames: the <N>-procs folder (svMultiPhysics' output) with the most result_*.vtu."""
    best = []
    for d in sorted(glob.glob(os.path.join(cdir, "*-procs"))):
        fs = glob.glob(os.path.join(d, "result_*.vtu"))
        if len(fs) > len(best):
            best = fs
    return sorted(best, key=lambda f: int(re.search(r"result_(\d+)\.vtu$", f).group(1)))


def measure_capture(run):
    """The capture check of a run folder made by this script: each stimulus block's median node must cross -20 mV
    within CAPTURE_LIMIT_MS of the block's start time in the capture run's frames."""
    del LINES[:]
    meta = json.load(open(os.path.join(run, META), encoding="utf-8"))
    cdir = os.path.join(run, CAPTURE_DIR)
    raw = open(os.path.join(run, meta["xml"]), encoding="utf-8").read()
    dt = float(parse(raw).find("GeneralSimulationParameters").findtext("Time_step_size"))
    blocks = stim_blocks(raw)
    amp = {k: float(re.search(r"<Amplitude>\s*([-+0-9.eE]+)\s*</Amplitude>", b).group(1)) for k, (_, b, _) in blocks.items()}
    limit = meta.get("capture", {}).get("limit_ms", CAPTURE_LIMIT_MS)
    say(f"Capture check of {meta['dst']} ({meta['dst']}/{CAPTURE_DIR}): pulse amplitude "
        f"{', '.join(format(v, '.10g') for v in sorted(set(amp.values())))}; each block's median node must cross -20 mV "
        f"within {limit:g} ms of its start")
    files = capture_frames(cdir)
    if not files:
        say(f"  not run yet: no result_*.vtu in {cdir}/<N>-procs (bash {meta['dst']}/run_checks.sh)")
        ok = False
    else:
        g = read_vtu(os.path.join(run, meta["mesh"]))
        T, dom = tets_of(g), vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)
        P0 = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
        nodes = {k: np.unique(T[dom == did]) for k, (did, _, _) in blocks.items()}
        t, V = [], []
        for f in files:
            m = read_vtu(f)
            arr = m.GetPointData().GetArray("Membrane_potential")
            if arr is None or m.GetNumberOfPoints() != len(P0):
                sys.exit(f"{f}: no Membrane_potential or not the run's mesh")
            if np.abs(vtk_to_numpy(m.GetPoints().GetData()) - P0).max() > 1e-3:
                sys.exit(f"{f}: node coordinates differ from {meta['mesh']}")
            t.append(int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt)
            V.append({k: vtk_to_numpy(arr)[n].astype(float) for k, n in nodes.items()})
        t = np.array(t)
        say(f"  {len(files)} frames, {t[0]:g}-{t[-1]:g} ms ({os.path.relpath(os.path.dirname(files[0]), run)})")
        ok = True
        for k, (did, _, st) in blocks.items():
            med = np.array([np.median(v[k]) for v in V])
            frac = lambda i: float(np.mean(V[i][k] > -20.0))
            up = np.flatnonzero((t > st) & (med >= -20.0))
            if len(up):
                i = up[0]                                      # first frame after the start with the median above
                tc = t[i] if i == 0 or med[i - 1] >= -20.0 else \
                    t[i - 1] + (-20.0 - med[i - 1]) / (med[i] - med[i - 1]) * (t[i] - t[i - 1])
                late = max(tc - st, 0.0)
                j = max(int(np.searchsorted(t, st + limit, side="right") - 1), 0)
                good = late <= limit + 1e-9
                say(f"  [{'PASS' if good else 'FAIL'}] {k:8s} (domain {did}, {len(nodes[k])} nodes) starts at {st:g} ms: "
                    f"median node at -20 mV {late:.1f} ms after the start; {100 * frac(j):.0f}% of its nodes above "
                    f"-20 mV at {t[j]:g} ms")
            else:
                good = False
                say(f"  [FAIL] {k:8s} (domain {did}, {len(nodes[k])} nodes) starts at {st:g} ms: its median node does "
                    f"not reach -20 mV by {t[-1]:g} ms")
            ok &= good
        say(f"  {'PASS: every block fires within ' + format(limit, 'g') + ' ms of its start' if ok else 'FAIL: do not run this folder; a stronger pulse is needed (--amp)'}")
    with open(os.path.join(cdir, "capture_check_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    with open(os.path.join(run, REPORT), "a", encoding="utf-8") as fh:
        fh.write("\n" + "\n".join(LINES) + "\n")
    return ok


def measure_all(runs):
    """Both checks of each run folder (the capture check only where the folder has one)."""
    verdict = []
    for run in runs:
        if not os.path.isfile(os.path.join(run, META)):
            sys.exit(f"{run}: no {META} (not a folder made by this script)")
        if os.path.isfile(os.path.join(run, CHECK_DIR, "solver_slab.xml")):
            ok_s = measure_check(run)
        else:
            print(f"Slab check of {run}: no {CHECK_DIR}/solver_slab.xml")
            ok_s = False
        print()
        ok_c = measure_capture(run) if os.path.isdir(os.path.join(run, CAPTURE_DIR)) else None
        print()
        verdict.append((run, ok_s, ok_c))
    print("Summary")
    for run, ok_s, ok_c in verdict:
        meta = json.load(open(os.path.join(run, META), encoding="utf-8"))
        both = ok_s and ok_c is not False
        ran_s = bool(glob.glob(os.path.join(run, CHECK_DIR, "*-procs", "*.vtu")))
        ran_c = bool(capture_frames(os.path.join(run, CAPTURE_DIR)))
        st_s = "pass" if ok_s else "FAIL" if ran_s else "not run"
        st_c = "none in this folder" if ok_c is None else "pass" if ok_c else "FAIL" if ran_c else "not run"
        print(f"  {'PASS' if both else 'FAIL'} {os.path.normpath(run)}: slab check {st_s}, capture check {st_c}" +
              (f"; run: cd {os.path.normpath(run)} && mpiexec -n {meta.get('capture', {}).get('np', 8)} "
               f"/opt/svmultiphysics/2026-10-20/bin/svmultiphysics {meta['xml']}" if both else ""))
    return all(ok_s and ok_c is not False for _, ok_s, ok_c in verdict)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--from", dest="src", help="existing run folder (its solver_*.xml, mesh, diag mesh and inputs)")
    ap.add_argument("--to", dest="dst", help="new run folder")
    ap.add_argument("--speed", type=float, help="speed of the LV-side septal layer, m/s (e.g. 1.5)")
    ap.add_argument("--start", nargs="+", metavar="SITE=MS", help="new start times as in retime_sites.py, e.g. LV_sept=6")
    ap.add_argument("--name", default="healthy01_5pt_sept", help="mesh and XML name (default healthy01_5pt_sept)")
    ap.add_argument("--diag", help="the diag mesh with fast_layer and region (default: <from>/<mesh>_diag.vtu)")
    ap.add_argument("--calibration", help="layer_cv_report.txt (default: slab_layer/ next to the --from folder)")
    ap.add_argument("--slab", help="the slab run to copy for the check (default: slab_layer/check_x next to --from)")
    ap.add_argument("--conductivity", type=float, help="use this conductivity instead of the calibration's value")
    ap.add_argument("--min-share", type=float, default=0.01, help="smallest share of the cells that gets a new domain "
                                                                  "(default 0.01)")
    ap.add_argument("--lv-layer", type=int, default=12, help="fast_layer value of the LV layer (default 12)")
    ap.add_argument("--tolerance", type=float, default=0.02, help="accepted miss of the slab check (default 0.02)")
    ap.add_argument("--solver", default="/opt/svmultiphysics/2026-10-20/bin/svmultiphysics")
    ap.add_argument("--np", type=int, default=4, help="processes for the slab check (default 4)")
    ap.add_argument("--amp", type=float, help="pulse amplitude of every stimulus block, e.g. -142.856 (default: "
                                               "unchanged)")
    ap.add_argument("--np-heart", type=int, default=8, help="processes for the capture check and the printed run "
                                                            "command (default 8)")
    ap.add_argument("--measure", nargs="+", metavar="RUN_FOLDER",
                    help="measure the slab check and the capture check of folders made by this script")
    ap.add_argument("--measure-slab", metavar="RUN_FOLDER", help="measure the slab check alone (run_slab_check.sh)")
    a = ap.parse_args()
    if a.measure_slab:
        sys.exit(0 if measure_check(a.measure_slab) else 1)
    if a.measure:
        sys.exit(0 if measure_all(a.measure) else 1)
    if not (a.src and a.dst):
        ap.error("--from and --to are needed (or --measure)")
    build(a)


if __name__ == "__main__":
    main()
