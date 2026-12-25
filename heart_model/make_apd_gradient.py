#!/usr/bin/env python3
"""
make_apd_gradient.py -- a run folder for the heart with an APD gradient: the endo/mid/epi TP06 files are replaced by
                        bands of action-potential duration (APD) that grow from apex to base, from epicardium to
                        endocardium and from LV to RV, each band a domain with its own TP06 file (the base file with
                        G_Ks set from the slab calibration of measure_apd_slab.py).

Why
  In R21 (run_fast2) repolarization followed activation: the endocardium, activated first, also repolarized first,
  which inverts the T wave in the leads facing the LV. A healthy, upright T wave needs the epicardium to repolarize
  before the endocardium, the apex before the base and the LV before the RV (MedalCare-XL, Gillette et al. 2023;
  Kloosterman et al. 2023), i.e. APD gradients. TP06 has its parameters per domain only, so the gradient is a set of
  band domains.

The map (per tetrahedron, APD in the slab of measure_apd_slab.py, ms)
  APD = mean + A_ab (z - 0.5) + A_tm (0.5 - depth) + A_v (RV - 0.5) + offset
    z      uvc_longitudinal, mean of the four nodes (0 apex, 1 base)          A_ab --base-apex, default 30
    depth  'depth' of ventricles_layers.vtu (make_cell_layers.py): 0 at the    A_tm --endo-epi,  default 45
           endocardium, 1 at the epicardium; in the septum 0 at both cavity
           surfaces and 1 in its core
    RV     1 in the RV free wall (region 3 of ventricles_layers.vtu, the RV-   A_v --rv-lv,     default 10
           labelled tetrahedra), 0 in the LV free wall and the septum
  The offset makes the volume mean equal --mean: by default (r21) the volume mean APD of the set-up it replaces, each
  template domain's TP06 file at its slab APD (measure_apd_slab.py's references), so the QT stays about where R21's
  was and only the order of repolarization changes. The defaults were chosen with a virtual T-wave test on R21's
  frames (all 9 normal-T checks); coupling in tissue narrows the gradients, which the test allowed for.
Bands
  --band ms wide (default 7.5) from the shortest APD; every cell takes its band's centre. Muscle cells (template domains
  without stimulus and with fibres) and fast-layer cells (anisotropic conductivity 0) get one domain per band; the
  stimulus blocks keep their domains and stimulus and take the band of their mean APD. Domain IDs: stimulus blocks
  unchanged (7-11), muscle bands from 12 upward, layer bands in the IDs left (1-6, then above the muscle bands); at
  most 30 (the solver keeps a node's domains as bits of an int). The XML header lists them.
  Each band's file ttp_apd_bNN.xml is the base file (the calibration's, default ttp_endocardium_parameters.xml) with
  G_Ks times the factor that gives the band's APD in the slab (PCHIP through the calibration runs; an APD outside
  them stops the script). At nodes shared by two domains the solver averages the two models, which smooths the steps.

Writes, in --outdir (a new run folder)
  <--name>.vtu             the mesh with DOMAIN_ID by band (nodes, tetrahedra, fibres unchanged)
  <--name>_diag.vtu        the same with the map: cell apd_target (before banding), apd_cell (band centre), apd_band,
                           gks_factor, depth, DOMAIN_ID and DOMAIN_ID_template; the UVCs and node averages
  ttp_apd_bNN.xml          one TP06 file per band
  solver_<--name>.xml      the template XML with the new mesh and domains; everything else unchanged
  x/y/z_coords.dat         the electrodes, copied from the template's folder
  apd_gradient_report.txt, apd_gradient_map.png

Usage (from SimVascular_project_files)
  python output/pipeline/make_apd_gradient.py --mesh healthy_01_5pt/run_fast2/healthy01_5pt_fast.vtu \\
         --diag healthy_01_5pt/healthy01_5pt_fast_diag.vtu --layers healthy_01_5pt/ventricles_layers.vtu \\
         --template healthy_01_5pt/run_fast2/solver_healthy01_5pt_fast.xml \\
         --calibration healthy_01_5pt/slab_apd/apd_calibration.json --outdir healthy_01_5pt/run_apd1
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_apd_slab import ttp_scaled, ttp_value  # noqa: E402
from make_fast_layer import read_vtu, save_vtu, set_domain, tets_of  # noqa: E402
from measure_apd_slab import apd_for_scale, scale_for_apd  # noqa: E402

LINES, FAILED = [], []
MAX_ID = 30


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def strip_comments(raw):
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def template_domains(raw):
    """Domains of the template XML: id -> dict(iso, aniso, cell, stim, text = the raw block with its comment)."""
    root = ET.fromstring(strip_comments(raw).encode("utf-8"))
    eq = root.find("Add_equation")
    blocks = re.findall(r'[ \t]*<Domain id="(\d+)">.*?</Domain>[ \t]*\n', raw, flags=re.S)
    texts = {int(m.group(1)): m.group(0) for m in re.finditer(r'[ \t]*<Domain id="(\d+)">.*?</Domain>[ \t]*\n', raw,
                                                               flags=re.S)}
    doms = {}
    for d in eq.findall("Domain"):
        i = int(d.get("id"))
        doms[i] = dict(iso=float(d.findtext("Isotropic_conductivity")),
                       aniso=float(d.findtext("Anisotropic_conductivity")), cell=d.findtext("Include_xml").strip(),
                       stim=d.find("Stimulus") is not None, model=d.findtext("Electrophysiology_model").strip(),
                       ode=d.findtext("ODE_solver").strip(), text=texts.get(i))
    if len(blocks) != len(doms) or any(v["text"] is None for v in doms.values()):
        sys.exit("could not match every <Domain> block of the template in its text")
    return root, doms


def cell_mean_of_nodes(T, f):
    return f[T].mean(axis=1)


def band_label(lo, w, k):
    return f"{lo + k * w:.1f}-{lo + (k + 1) * w:.1f}"


def figure(path, a, tgt, cen_ms, band, vol, kind, zc, depth, rv, region, nb, lo, factors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    # A: volume per band
    x = np.arange(nb)
    bottom = np.zeros(nb)
    for lab, sel, col in (("myocardium", kind == 0, "C0"), ("fast layer", kind == 1, "C1"),
                          ("stimulus blocks", kind == 2, "C3")):
        v = np.bincount(band[sel], weights=vol[sel], minlength=nb) / 1000
        ax[0].bar(x, v, bottom=bottom, color=col, label=lab)
        bottom += v
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{lo + (k + 0.5) * a.band:.0f}\nx{factors[k]:.2f}" if np.isfinite(factors[k]) else ""
                           for k in range(nb)], fontsize=7)
    ax[0].set_xlabel("band: slab APD at its centre (ms) and G_Ks factor")
    ax[0].set_ylabel("volume, mL")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Volume per APD band")
    # B: APD against z at the endocardium and the epicardium (free walls)
    zb = np.linspace(0, 1, 21)
    for lab, sel, ls in (("LV endocardium", (region == 1) & (depth < 0.15), "-"),
                         ("LV epicardium", (region == 1) & (depth > 0.85), "--"),
                         ("RV endocardium", (region == 3) & (depth < 0.15), "-"),
                         ("RV epicardium", (region == 3) & (depth > 0.85), "--")):
        med = [np.median(cen_ms[sel & (zc >= zb[i]) & (zc < zb[i + 1])]) if (sel & (zc >= zb[i]) & (zc < zb[i + 1])).any()
               else np.nan for i in range(20)]
        ax[1].plot(0.5 * (zb[1:] + zb[:-1]), med, ls, color="C0" if lab.startswith("LV") else "C3", label=lab)
    ax[1].set_xlabel("uvc_longitudinal (0 apex, 1 base)")
    ax[1].set_ylabel("APD of the cell's band, ms (median)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    ax[1].set_title("Apex to base")
    # C: APD against depth at mid height
    db = np.linspace(0, 1, 11)
    for lab, sel, col, sty in (("LV free wall", region == 1, "C0", dict(lw=4, alpha=0.5)),
                               ("septum (depth 1 = its core; same map as the LV)", region == 2, "C2", dict(ls="--")),
                               ("RV free wall", region == 3, "C3", {})):
        s2 = sel & (zc > 0.4) & (zc < 0.6)
        med = [np.median(cen_ms[s2 & (depth >= db[i]) & (depth < db[i + 1] + (i == 9))])
               if (s2 & (depth >= db[i]) & (depth < db[i + 1] + (i == 9))).any() else np.nan for i in range(10)]
        ax[2].plot(0.5 * (db[1:] + db[:-1]), med, marker="o", color=col, label=lab, **sty)
    ax[2].set_xlabel("depth (0 endocardium, 1 epicardium)")
    ax[2].set_ylabel("APD of the cell's band, ms (median)")
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=8)
    ax[2].set_title("Through the wall, uvc z 0.4-0.6")
    fig.suptitle(f"APD map: {a.base_apex:g} ms apex to base, {a.endo_epi:g} ms epicardium to endocardium, "
                 f"{a.rv_lv:g} ms LV to RV; bands of {a.band:g} ms", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--mesh", required=True, help="the heart mesh of the template run (healthy01_5pt_fast.vtu)")
    ap.add_argument("--diag", required=True, help="its diag file with the UVCs (healthy01_5pt_fast_diag.vtu)")
    ap.add_argument("--layers", required=True, help="ventricles_layers.vtu (make_cell_layers.py): cell depth, region")
    ap.add_argument("--template", required=True, help="the heart XML to start from (run_fast2's); its TP06 files and "
                                                      "electrode files sit next to it")
    ap.add_argument("--calibration", required=True, help="apd_calibration.json from measure_apd_slab.py")
    ap.add_argument("--outdir", required=True, help="the new run folder")
    ap.add_argument("--name", default="healthy01_5pt_apd", help="mesh and XML name (default healthy01_5pt_apd)")
    ap.add_argument("--base-apex", type=float, default=30.0, help="APD base minus apex, ms (default 30)")
    ap.add_argument("--endo-epi", type=float, default=45.0, help="APD endocardium minus epicardium, ms (default 45)")
    ap.add_argument("--rv-lv", type=float, default=10.0, help="APD RV minus LV, ms (default 10)")
    ap.add_argument("--mean", default="r21", help="volume mean APD of the map in the slab, ms, or r21 (default): the "
                                                  "volume mean of the template's TP06 files")
    ap.add_argument("--band", type=float, default=7.5, help="band width, ms (default 7.5)")
    a = ap.parse_args()

    for p in (a.mesh, a.diag, a.layers, a.template, a.calibration):
        if not os.path.isfile(p):
            sys.exit(f"{p} not found")
    if os.path.isdir(a.outdir) and os.listdir(a.outdir):
        sys.exit(f"{a.outdir} exists and is not empty: give a new run folder")
    cal = json.load(open(a.calibration, encoding="utf-8"))
    if not cal.get("ok"):
        sys.exit(f"{a.calibration} is not a usable calibration (measure_apd_slab.py listed: {cal.get('problems')})")
    tdir = os.path.dirname(os.path.abspath(a.template))
    raw = open(a.template, encoding="utf-8").read()
    root, doms = template_domains(raw)
    gsp = root.find("GeneralSimulationParameters")
    dt = float(gsp.findtext("Time_step_size"))
    steps = int(gsp.findtext("Number_of_time_steps"))
    save_every = int(gsp.findtext("Increment_in_saving_VTK_files"))
    base_path = os.path.join(tdir, cal["base_file"])

    say("make_apd_gradient.py: APD bands for the heart")
    say(f"  template {a.template}: {len(doms)} domains, dt {dt:g} ms x {steps} steps")
    say(f"  calibration {a.calibration}: {cal['base_file']} with {cal['param']} scaled, slab APD "
        f"{cal['apd_range'][0]:.1f}-{cal['apd_range'][1]:.1f} ms")
    say("\nInputs")
    check("calibration made with this template's base TP06 file", os.path.isfile(base_path) and
          md5(base_path) == cal["base_md5"], f"{cal['base_file']} md5 {md5(base_path)[:12] if os.path.isfile(base_path) else '-'}"
          f" (calibration {cal['base_md5'][:12]})")
    muscle_ids = sorted(i for i, d in doms.items() if not d["stim"] and d["aniso"] > 0)
    layer_ids = sorted(i for i, d in doms.items() if not d["stim"] and d["aniso"] == 0)
    block_ids = sorted(i for i, d in doms.items() if d["stim"])
    d0 = doms[muscle_ids[0]]
    check("calibration made at this template's time step and myocardial conductivity",
          abs(cal["dt"] - dt) < 1e-12 and abs(cal["iso"] - d0["iso"]) < 1e-9 and abs(cal["aniso"] - d0["aniso"]) < 1e-9,
          f"dt {cal['dt']:g} / {dt:g} ms, isotropic {cal['iso']:.6f} / {d0['iso']:.6f}, anisotropic "
          f"{cal['aniso']:.6f} / {d0['aniso']:.6f}")
    say(f"  template domains: myocardium {muscle_ids}, fast layer {layer_ids}, stimulus blocks {block_ids}")
    if FAILED:
        sys.exit("stopped: the calibration does not belong to this template")

    g = read_vtu(a.mesh)
    T = tets_of(g)
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    gd, gl = read_vtu(a.diag), read_vtu(a.layers)
    same = lambda h: (np.array_equal(vtk_to_numpy(h.GetPoints().GetData()), vtk_to_numpy(g.GetPoints().GetData()))
                      and np.array_equal(tets_of(h), T))
    check("diag file has the mesh's nodes and tetrahedra", same(gd), a.diag)
    check("layers file has the mesh's nodes and tetrahedra", same(gl), a.layers)
    check("mesh domains are the template's", set(np.unique(dom)) == set(doms),
          f"mesh {sorted(set(np.unique(dom).tolist()))}, XML {sorted(doms)}")
    if FAILED:
        sys.exit("stopped: inputs do not match")
    zl = vtk_to_numpy(gd.GetPointData().GetArray("uvc_longitudinal")).astype(float)
    iv = vtk_to_numpy(gd.GetPointData().GetArray("uvc_intraventricular")).astype(float)
    depth = vtk_to_numpy(gl.GetCellData().GetArray("depth")).astype(float)
    region = vtk_to_numpy(gl.GetCellData().GetArray("region")).astype(int)
    X = P[T]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
    zc = cell_mean_of_nodes(T, zl)
    rv = (region == 3).astype(float)
    kind = np.select([np.isin(dom, layer_ids), np.isin(dom, block_ids)], [1, 2], 0)
    chamber = vtk_to_numpy(gd.GetCellData().GetArray("chamber")).astype(int) \
        if gd.GetCellData().GetArray("chamber") is not None else None
    iv_c = cell_mean_of_nodes(T, (iv > 0).astype(float))
    check("RV = the RV free wall of the layers file = the RV chamber of the diag file",
          chamber is None or np.array_equal(region == 3, chamber == 2),
          f"{int((region == 3).sum()):,} tetrahedra, {vol[region == 3].sum() / 1000:.1f} mL; uvc_intraventricular > 0 "
          f"at all four nodes of {100 * np.mean(iv_c[region == 3] == 1):.1f}% of them and at none of "
          f"{100 * np.mean(iv_c[region != 3] == 0):.1f}% of the others")

    # ---- the map
    if a.mean == "r21":
        ref = dict(cal.get("reference_apd", {}))
        if cal["base_file"] not in ref:
            ref[cal["base_file"]] = apd_for_scale(cal, 1.0)
        files = sorted({d["cell"] for d in doms.values()})
        miss = [f for f in files if f not in ref]
        if miss:
            sys.exit(f"--mean r21 needs the slab APD of {miss}: run them as references (make_apd_slab.py "
                     f"--references) or give --mean in ms")
        cell_apd = np.zeros(len(T))
        for i, d in doms.items():
            cell_apd[dom == i] = ref[d["cell"]]
        mean = float(np.sum(cell_apd * vol) / vol.sum())
        say("\nMean APD of the template's set-up (slab APD of each file, volume-weighted):")
        for f in files:
            sel = np.isin(dom, [i for i, d in doms.items() if d["cell"] == f])
            say(f"  {f:36s} {ref[f]:6.1f} ms  x {vol[sel].sum() / 1000:6.1f} mL ({100 * vol[sel].sum() / vol.sum():4.1f}%)")
        say(f"  volume mean {mean:.1f} ms")
    else:
        mean = float(a.mean)
        say(f"\nMean APD of the map: {mean:.1f} ms (--mean)")
    raw_map = a.base_apex * (zc - 0.5) + a.endo_epi * (0.5 - depth) + a.rv_lv * (rv - 0.5)
    tgt = mean + raw_map - np.sum(raw_map * vol) / vol.sum()
    say(f"\nMap: APD = {mean:.1f} + {a.base_apex:g} (z - 0.5) + {a.endo_epi:g} (0.5 - depth) + {a.rv_lv:g} (RV - 0.5) "
        f"{-np.sum(raw_map * vol) / vol.sum():+.2f} ms (offset for the volume mean)")
    say(f"  APD per cell {tgt.min():.1f}-{tgt.max():.1f} ms (5-95% {np.percentile(tgt, 5):.1f}-"
        f"{np.percentile(tgt, 95):.1f}); by region (volume mean): " + ", ".join(
            f"{nm} {np.sum((tgt * vol)[region == r]) / vol[region == r].sum():.1f}"
            for r, nm in ((1, "LV free wall"), (2, "septum"), (3, "RV free wall"))))

    # ---- bands
    lo = float(np.floor(tgt.min() * 10) / 10)
    band = np.floor((tgt - lo) / a.band).astype(int)
    nb = int(band.max()) + 1
    cen = lo + (np.arange(nb) + 0.5) * a.band
    try:
        factors_all = np.array(scale_for_apd(cal, cen))
    except ValueError as e:
        sys.exit(f"stopped: band centres {cen.min():.1f}-{cen.max():.1f} ms are outside the calibration ({e}); run "
                 f"make_apd_slab.py with more --scales")
    block_band = {}
    for i in block_ids:
        s = dom == i
        block_band[i] = int(np.floor((np.sum(tgt[s] * vol[s]) / vol[s].sum() - lo) / a.band))
    used_m = sorted(set(band[kind == 0].tolist()))
    used_l = sorted(set(band[kind == 1].tolist()))
    used = sorted(set(used_m) | set(used_l) | set(block_band.values()))
    if block_ids:
        free_low = list(range(1, min(block_ids)))
        free_high = [i for i in range(min(block_ids), MAX_ID + 1) if i not in block_ids and i > max(block_ids)]
        free_mid = [i for i in range(min(block_ids), max(block_ids)) if i not in block_ids]
    else:
        free_low, free_high, free_mid = [], list(range(1, MAX_ID + 1)), []
    if len(used_l) + len(used_m) > len(free_low) + len(free_high) + len(free_mid):
        sys.exit(f"stopped: {len(used_l)} layer and {len(used_m)} muscle bands need more domain IDs than the "
                 f"{len(free_low) + len(free_high) + len(free_mid)} free ones up to {MAX_ID}: use a wider --band")
    ids_muscle = (free_high + free_mid + free_low)[:len(used_m)]
    ids_layer = [i for i in free_low + free_mid + free_high if i not in ids_muscle][:len(used_l)]
    lid = dict(zip(used_l, ids_layer))
    mid = dict(zip(used_m, ids_muscle))
    new = dom.copy()
    for k in used_m:
        new[(kind == 0) & (band == k)] = mid[k]
    for k in used_l:
        new[(kind == 1) & (band == k)] = lid[k]
    fname = {k: f"ttp_apd_b{k + 1:02d}.xml" for k in used}
    factors = np.full(nb, np.nan)
    factors[used] = factors_all[used]

    # ---- TP06 files
    os.makedirs(a.outdir, exist_ok=True)
    base_text = open(base_path, encoding="utf-8").read()
    base_val = ttp_value(base_text, cal["param"])
    gks = {}
    for k in used:
        note = (f"make_apd_gradient.py: APD band {k + 1} ({band_label(lo, a.band, k)} ms, centre {cen[k]:.2f} ms in the "
                f"slab); {cal['base_file']} with {cal['param']} x{factors[k]:.4f} ({base_val:g} to "
                f"{base_val * factors[k]:.6g}), from {os.path.basename(a.calibration)}; every other line unchanged")
        text, val = ttp_scaled(base_text, float(f"{factors[k]:.6g}"), note, cal["param"])
        gks[k] = val
        with open(os.path.join(a.outdir, fname[k]), "w", encoding="utf-8") as fh:
            fh.write(text)

    # ---- band table
    say(f"\nBands of {a.band:g} ms from {lo:.1f} ms ({nb} bands; G_Ks factor from the calibration at the band centre):")
    say(f"  {'band':>4s} {'slab APD ms':>13s} {'centre':>7s} {'G_Ks x':>7s} {'G_Ks':>8s}  {'myocardium':>26s}  "
        f"{'fast layer':>24s}  file")
    for k in range(nb):
        sm, sl = (kind == 0) & (band == k), (kind == 1) & (band == k)
        blk = [i for i in block_ids if block_band[i] == k]
        ms = f"domain {mid[k]:2d}: {sm.sum():9,d} tets {vol[sm].sum() / 1000:5.1f} mL" if k in mid else "-"
        ls = f"domain {lid[k]:2d}: {sl.sum():7,d} tets {vol[sl].sum() / 1000:4.1f} mL" if k in lid else "-"
        say(f"  {k + 1:4d} {band_label(lo, a.band, k):>13s} {cen[k]:7.1f} "
            + (f"{factors[k]:7.3f} {gks[k]:8.4g}" if k in gks else f"{'-':>7s} {'-':>8s}")
            + f"  {ms:>26s}  {ls:>24s}  " + (fname[k] if k in fname else "-")
            + (f"  + blocks {blk}" if blk else ""))

    # ---- XML
    mesh_name = a.name + ".vtu"
    xml_name = f"solver_{a.name}.xml"
    blocks_xml = []
    model, ode = d0["model"], d0["ode"]
    dl = doms[layer_ids[0]] if layer_ids else None

    def dom_xml(i, what, iso, aniso, cell):
        return (f'  <Domain id="{i}">   <!-- {what} -->\n'
                f"    <Electrophysiology_model> {model} </Electrophysiology_model>\n"
                f"    <Isotropic_conductivity> {iso:.6f} </Isotropic_conductivity>\n"
                f"    <Anisotropic_conductivity> {aniso:.6f} </Anisotropic_conductivity>\n"
                f"    <Include_xml> {cell} </Include_xml>\n"
                f"    <ODE_solver> {ode} </ODE_solver>\n  </Domain>\n")
    for k in used_l:
        s = (kind == 1) & (band == k)
        blocks_xml.append((lid[k], dom_xml(lid[k], f"fast endocardial layer, APD band {k + 1}: {band_label(lo, a.band, k)} ms, "
                                          f"G_Ks x{factors[k]:.3f}, {s.sum():,} tets, {vol[s].sum() / 1000:.1f} mL",
                                  dl["iso"], dl["aniso"], fname[k])))
    for i in block_ids:
        t_ = doms[i]["text"]
        k = block_band[i]
        t2, n1 = re.subn(r"(<Include_xml>)\s*[^<\s]+\s*(</Include_xml>)", rf"\g<1> {fname[k]} \g<2>", t_)
        t2, n2 = re.subn(r"\s*-->", f"; APD band {k + 1} ({fname[k]}) -->", t2, count=1)
        if n1 != 1 or n2 != 1:
            sys.exit(f"could not edit the template's domain {i}")
        blocks_xml.append((i, t2))
    for k in used_m:
        s = (kind == 0) & (band == k)
        blocks_xml.append((mid[k], dom_xml(mid[k], f"myocardium, APD band {k + 1}: {band_label(lo, a.band, k)} ms, "
                                          f"G_Ks x{factors[k]:.3f}, {s.sum():,} tets, {vol[s].sum() / 1000:.1f} mL",
                                  d0["iso"], d0["aniso"], fname[k])))
    blocks_xml = [t for _, t in sorted(blocks_xml)]
    new_xml = raw
    first = True
    for i in sorted(doms, key=lambda i: raw.index(doms[i]["text"])):
        new_xml = new_xml.replace(doms[i]["text"], "".join(blocks_xml) if first else "", 1)
        first = False
    new_xml, nm = re.subn(r"(<(Mesh|Fiber_direction|Domain)_file_path>)\s*[^<\s]+\s*(</\2_file_path>)",
                          rf"\g<1> {mesh_name} \g<3>", new_xml)
    if nm != 3:
        sys.exit(f"{a.template}: expected 3 mesh file paths, found {nm}")
    ecg = root.find("Add_equation").find("ECGLeads")
    ecg_files = [ecg.findtext(k).strip() for k in ("X_coords_file_path", "Y_coords_file_path", "Z_coords_file_path")] \
        if ecg is not None else []
    note_dt = re.search(r"Layer conductivity calibrated[^\n]*", raw)
    def rng(ids):
        ids, out, i = sorted(ids), [], 0
        while i < len(ids):
            j = i
            while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
                j += 1
            out.append(f"{ids[i]}-{ids[j]}" if j > i else f"{ids[i]}")
            i = j + 1
        return ", ".join(out)
    mean_src = "that of the template's TP06 files in the slab" if a.mean == "r21" else "set with the mean option"
    names = [re.search(r"<!--\s*(\S+)", doms[i]["text"]).group(1) for i in block_ids]
    header = (
        "<!-- =====================================================================\n"
        f"     svMultiPhysics EP + pseudo-ECG with an APD gradient (make_apd_gradient.py), made from\n"
        f"     {os.path.basename(a.template)}: same settings, stimulus blocks, fast layer and electrodes; its endo/mid/epi\n"
        f"     TP06 files are replaced by APD bands.\n"
        f"     Mesh {mesh_name}: {os.path.basename(a.mesh)} with DOMAIN_ID by APD band (nodes, tetrahedra, fibres unchanged):\n"
        + (f"       {rng(lid.values())}: fast endocardial layer bands (isotropic {dl['iso']:.6f} mm2/ms, "
           f"anisotropic {dl['aniso']:g})\n" if lid else "")
        + f"       {rng(block_ids)}: stimulus blocks {', '.join(names)} (unchanged; TP06 file of their band)\n"
        f"       {rng(mid.values())}: myocardium bands (isotropic {d0['iso']:.6f}, anisotropic {d0['aniso']:.6f} mm2/ms)\n"
        f"     APD map (slab APD, -20 mV up to -40 mV down): {mean:.1f} + {a.base_apex:g} (z - 0.5) + {a.endo_epi:g} (0.5 - depth)\n"
        f"     + {a.rv_lv:g} (RV - 0.5) ms, volume mean {mean:.1f} ms ({mean_src});\n"
        f"     z = uvc_longitudinal, depth from ventricles_layers.vtu (septum: 1 in its core), RV = 1 in the RV.\n"
        f"     Bands of {a.band:g} ms from {lo:.1f} ms; ttp_apd_bNN.xml = {cal['base_file']} with {cal['param']} scaled for the\n"
        f"     band's APD ({os.path.basename(a.calibration)}).\n"
        f"     Needs in the run folder: {mesh_name}, the {len(used)} ttp_apd_b*.xml files"
        + (f", {', '.join(ecg_files)}" if ecg_files else "") + ".\n"
        f"     Time_step_size {dt:g} ms x Number_of_time_steps {steps}, a frame every {save_every} steps.\n"
        + (f"     {note_dt.group(0)}\n" if note_dt else "")
        + "     ===================================================================== -->\n")
    m0 = re.search(r"<!--\s*=+.*?=+\s*-->\n", new_xml, flags=re.S)
    if m0 is None:
        sys.exit(f"{a.template}: no header comment to replace")
    new_xml = new_xml[:m0.start()] + header + new_xml[m0.end():]
    if "--" in re.sub(r"<!--|-->", "", header):
        sys.exit("internal error: '--' inside the header comment")
    with open(os.path.join(a.outdir, xml_name), "w", encoding="utf-8") as fh:
        fh.write(new_xml)
    for f in ecg_files:
        shutil.copyfile(os.path.join(tdir, f), os.path.join(a.outdir, f))

    # ---- meshes
    set_domain(g, new)
    save_vtu(g, os.path.join(a.outdir, mesh_name))
    wsum = np.zeros(len(P))
    for k in range(4):
        np.add.at(wsum, T[:, k], vol)
    node_avg = lambda c: sum(np.bincount(T[:, k], weights=vol * c, minlength=len(P)) for k in range(4)) / wsum
    cen_ms = cen[band]
    fac_c = factors_all[band]
    for i in block_ids:
        cen_ms[dom == i] = cen[block_band[i]]
        fac_c[dom == i] = factors_all[block_band[i]]
    band_c = band.copy()
    for i in block_ids:
        band_c[dom == i] = block_band[i]
    cd = gd.GetCellData()
    for nm_, arr, typ in (("DOMAIN_ID", new, np.int32), ("DOMAIN_ID_template", dom, np.int32),
                          ("apd_target", tgt, np.float64), ("apd_cell", cen_ms, np.float64),
                          ("apd_band", band_c + 1, np.int32), ("gks_factor", fac_c, np.float64),
                          ("depth", depth, np.float64), ("region", region, np.int32)):
        va = numpy_to_vtk(np.ascontiguousarray(arr, dtype=typ), deep=True)
        va.SetName(nm_)
        cd.RemoveArray(nm_)
        cd.AddArray(va)
    for nm_, arr in (("apd_target_node", node_avg(tgt)), ("apd_cell_node", node_avg(cen_ms))):
        va = numpy_to_vtk(np.ascontiguousarray(arr, dtype=np.float64), deep=True)
        va.SetName(nm_)
        gd.GetPointData().AddArray(va)
    save_vtu(gd, os.path.join(a.outdir, a.name + "_diag.vtu"))

    # ---- checks
    say("\nChecks")
    out_g = read_vtu(os.path.join(a.outdir, mesh_name))
    od = vtk_to_numpy(out_g.GetCellData().GetArray("DOMAIN_ID")).astype(int)
    check("mesh written: same nodes, tetrahedra and fibres, DOMAIN_ID as assigned",
          np.array_equal(tets_of(out_g), T) and np.array_equal(vtk_to_numpy(out_g.GetPoints().GetData()),
                                                                vtk_to_numpy(read_vtu(a.mesh).GetPoints().GetData()))
          and np.array_equal(vtk_to_numpy(out_g.GetCellData().GetArray("FIB_DIR")),
                             vtk_to_numpy(read_vtu(a.mesh).GetCellData().GetArray("FIB_DIR")))
          and np.array_equal(od, new), f"{len(T):,} tetrahedra")
    check("every cell keeps its kind (myocardium, layer, block) and blocks keep their domains",
          np.array_equal(np.isin(od, list(mid.values())), kind == 0) and
          np.array_equal(np.isin(od, list(lid.values())), kind == 1) and
          np.array_equal(od[kind == 2], dom[kind == 2]),
          f"myocardium {vol[kind == 0].sum() / 1000:.1f} mL, layer {vol[kind == 1].sum() / 1000:.1f} mL, blocks "
          f"{vol[kind == 2].sum():.1f} mm3")
    ids = sorted(set(od.tolist()))
    check(f"domain IDs unique per band and at most {MAX_ID}", max(ids) <= MAX_ID and len(set(mid.values()) |
          set(lid.values()) | set(block_ids)) == len(mid) + len(lid) + len(block_ids), f"{ids}")
    err = np.abs(cen_ms - tgt)[kind != 2]
    check("every myocardium and layer cell within half a band of its target", err.max() <= a.band / 2 + 1e-9,
          f"largest difference {err.max():.2f} ms (half band {a.band / 2:g})")
    bm = float(np.sum(cen_ms * vol) / vol.sum())
    check("volume mean of the banded map at the target mean", abs(bm - mean) < 1.0,
          f"{bm:.2f} ms (target {mean:.2f})")
    r2 = ET.fromstring(strip_comments(open(os.path.join(a.outdir, xml_name), encoding="utf-8").read()).encode("utf-8"))
    dd = {int(d.get("id")): d for d in r2.find("Add_equation").findall("Domain")}
    want = {**{mid[k]: (d0["iso"], d0["aniso"], fname[k], False) for k in used_m},
            **{lid[k]: (dl["iso"], dl["aniso"], fname[k], False) for k in used_l},
            **{i: (doms[i]["iso"], doms[i]["aniso"], fname[block_band[i]], True) for i in block_ids}}
    ok = sorted(dd) == sorted(want) and all(
        abs(float(dd[i].findtext("Isotropic_conductivity")) - w[0]) < 5e-7 and
        abs(float(dd[i].findtext("Anisotropic_conductivity")) - w[1]) < 5e-7 and
        dd[i].findtext("Include_xml").strip() == w[2] and (dd[i].find("Stimulus") is not None) == w[3]
        for i, w in want.items())
    stim_same = all(ET.tostring(dd[i].find("Stimulus")) == ET.tostring(
        ET.fromstring(strip_comments(doms[i]["text"])).find("Stimulus")) for i in block_ids)
    g2 = r2.find("GeneralSimulationParameters")
    same_gsp = all(g2.findtext(e.tag).strip() == e.text.strip() for e in gsp)
    check("XML reads back: domains, conductivities, TP06 files, stimuli; settings and mesh path",
          ok and stim_same and same_gsp and r2.find("Add_mesh").findtext("Mesh_file_path").strip() == mesh_name and
          ET.tostring(r2.find("Add_equation").find("LS")) == ET.tostring(root.find("Add_equation").find("LS")),
          f"{len(dd)} domains in {xml_name}; general settings, linear solver and stimuli as in the template")
    tp_ok = True
    for k in used:
        t_ = open(os.path.join(a.outdir, fname[k]), encoding="utf-8").read()
        body = re.sub(r"\n<!--.*?-->", "", t_, count=1, flags=re.S)
        base_body = re.sub(rf"(<{cal['param']}>)\s*[-+0-9.eE]+\s*(</{cal['param']}>)", rf"\g<1> {gks[k]:.6g} \g<2>",
                           base_text)
        tp_ok &= (body == base_body and ttp_value(t_, cal["param"]) == gks[k] and
                  abs(gks[k] / (base_val * factors[k]) - 1) < 1e-5)
    check("TP06 files: the base file with only G_Ks changed", tp_ok, f"{len(used)} files")
    check("electrode files copied", all(os.path.isfile(os.path.join(a.outdir, f)) for f in ecg_files),
          ", ".join(ecg_files) or "none in the template")
    say("\nStimulus blocks (unchanged domains and stimuli; TP06 file of their band): " + ", ".join(
        f"{i} {names[j]} band {block_band[i] + 1}" for j, i in enumerate(block_ids)))
    figure(os.path.join(a.outdir, "apd_gradient_map.png"), a, tgt, cen_ms, band_c, vol, kind, zc, depth, rv, region,
           nb, lo, factors)
    say(f"\nWrote {a.outdir}: {mesh_name}, {a.name}_diag.vtu, {xml_name}, {len(used)} TP06 files, "
        f"{len(ecg_files)} electrode files, apd_gradient_map.png")
    if FAILED:
        say("\nFAILED checks: " + ", ".join(FAILED) + " -- do not run this folder")
    with open(os.path.join(a.outdir, "apd_gradient_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(a.outdir, 'apd_gradient_report.txt')}")
    if FAILED:
        sys.exit(1)


if __name__ == "__main__":
    main()
