#!/usr/bin/env python3
"""
place_stimuli_5pt.py -- five stimulus points for the svMultiPhysics pseudo-ECG pipeline: the five fascicular sites
                        of MedalCare-XL (Durrer's earliest endocardial areas plus the RV septum), each a small
                        volumetric block of tetrahedra under the cavity surface, as in Cranford et al. 2018.
                        No fast layer, no Purkinje network, no timed sweep. Step 3 of the pipeline, after
                        build_ventricles.py and make_cell_layers.py.

Reads   ventricles_layers.vtu (or --in), from make_cell_layers.py:
          point data  uvc_longitudinal, uvc_rotational, uvc_transmural, uvc_intraventricular, septum_rv_face
          cell data   elemTag (1 LV, 2 RV), fiber, cell_type (1 endo, 2 mid, 3 epi)
        A mesh without cell_type gets two tissue domains (1 LV, 2 RV); without septum_rv_face the septum's RV face is
        found from the surface normals instead.
Writes  (to --outdir; NAME = --out without .vtu)
  NAME.vtu            solver mesh: DOMAIN_ID (int32) + FIB_DIR (float64), nothing else
  NAME_diag.vtu       for ParaView and check_activation.py: site_id, pulse_weight, start_time_ms per node; UVC;
                      septum_rv_face; chamber, cell_type, DOMAIN_ID per cell; field data site_names, site_domains,
                      rotational_anterior_sign
  NAME_sites.csv      one row per point: position, UVC, tetrahedra, volumes, depth, the MedalCare-XL ranges
  NAME_report.txt     everything printed below, with PASS/FAIL checks
  NAME_uvc_map.png    the points on the LV cavity surface, the septum's RV face and the RV cavity surface in UVC,
                      with the MedalCare-XL ranges drawn as boxes
  NAME_domains.xml    the <Domain> blocks of the CEP equation         } only with --d-iso and --d-aniso: the
  solver_NAME.xml     --template with these Domain blocks and paths  } conductivity must be set for this mesh

The five points [basis]
  MedalCare-XL (Gillette et al. 2023, Sci Data 10:531, Table 1) models the His-Purkinje system by five fascicular
  sites, "Durrer-based": three in the LV (septal, anterior, posterior), two in the RV (moderator band, septum).
  Table 1 gives each site as UVC sampling ranges: angle phi, apico-basal z and transmural rho. Their angles use
  anterior = + (their Table 3 puts the LAD territory at phi 0..2). This script finds which sign of the mesh's
  uvc_rotational is anterior from the anatomy: the anterior LV-RV junction (anterior interventricular sulcus) lies
  above and in front of the inferior one in the CT patient frame. Both Rodero 2021 case 01 and Strocchi 2020 case 01
  have anterior = +; all angles are reported as anterior = +. Each point is placed by Durrer's description inside
  the MedalCare-XL range (a blocking check):
    LV_sept  x_lv,sept  LV face of the septum, midway between the LV-RV junctions, z 0.50
             Durrer 1970: "central on the left surface of the interventricular septum".     MC: phi -1.5..1.5, z 0.3-0.7
    LV_ant   x_lv,ant   LV anterior wall, 3.5 mm lateral to the anterior LV-RV junction, z 0.775
             Durrer: "high on the anterior paraseptal wall just below the attachment of the mitral valve".
                                                                                           MC: phi 1.0..pi, z 0.2-0.8
    LV_post  x_lv,post  LV inferior (Durrer: posterior) wall, 3.5 mm lateral to the inferior junction, z 0.33
             Durrer: "posterior paraseptal about one third of the distance from apex to base".
                                                                                         MC: phi -pi..-1.0, z 0.2-0.7
    RV_mod   x_rv,mod   RV free wall, RV angle pi/6 anterior of the mid free wall, z 0.35
             Durrer: RV activation starts "near the insertion of the anterior papillary muscle" (the mesh has no
             papillary muscles or moderator band).                                       MC: phi 0..1.0, z 0.1-0.6
    RV_sept  x_rv,sept  septum's RV face (LV-labelled septal tissue), midway between the junctions, z 0.30, the
             middle of MedalCare-XL's range.                                    MC: phi -1.5..1.5, z 0.2-0.4, rho 0.8
  The LV sites, z 0.50 / 0.775 / 0.33 and the 3.5 mm paraseptal offset are the rules of place_stimuli_cranford.py
  (the four Durrer seeds), unchanged; --site-z NAME=Z moves a site along the long axis (still checked against the
  ranges).
  Timing: LV sites at 0 ms, RV sites 5 ms later (Durrer: RV 5-10 ms after LV onset; Cranford et al. 2018: 5 ms)
    -> Start_time 1.0 ms (LV) and 6.0 ms (RV) with the production offset of 1.0 ms.
  Block: the tetrahedra around the site node under the cavity surface, grown to about 8 mm3 of stimulated volume
    (Cranford et al. 2018: "8 mm3" per stimulus, placed subendocardially). svMultiPhysics integrates a node once per
    domain of its cells and keeps the average (cep_ion.cpp), so a node whose cells are all in the block gets the full
    pulse and a block-edge node 1/k (k = number of domains among its cells). Counted that way (lumped nodal volume x
    pulse fraction), the block starts as the site node's 1-ring and adds the 1-rings of the nearest nodes of the same
    tissue within 1.2 mm of the cavity surface (within 3 mm of the site node) while it stimulates less than the target.
    On the 1 mm dataset meshes this gives a block of about 50 tetrahedra, 2 mm radius, 1-2 mm deep. The site node is
    the nearest candidate (within 2 mm of the target point) whose block stimulates 6-12 mm3; 4-20 mm3 is accepted.
  Pulse: --amp (default -71.428) for --dur 2.0 ms, Cycle_length 10000 ms (one beat). -71.428 x 2 ms is the pulse of
    the latest runs; Cranford used 72 uA/uF for 1 ms. Check capture with a short run before the full beat.
  Domains: tissue 1-6 (LV endo, mid, epi; RV endo, mid, epi) or, with --merge-chambers, 1-3 (endo, mid, epi); each
    includes its own TP06 file (--endo-xml, --mid-xml, --epi-xml). The five blocks take the next IDs, in the order
    above, with the endocardial file (--patch-xml). One conductivity in every domain (no fast layer).

Any failed check stops the solver mesh and XML from being written; the report, diagnostics and map are still
written so the numbers can be inspected.

Usage
  python place_stimuli_5pt.py --in ventricles_layers.vtu --out healthy01_5pt.vtu --outdir healthy01_5pt
  python place_stimuli_5pt.py --in ventricles_layers.vtu --out healthy01_5pt.vtu --outdir healthy01_5pt \\
         --d-iso D_ISO --d-aniso D_ANISO --template solver_ventricles_coarse_v2_B_layers.xml --dt 0.1 --steps 5000
  (after the run)  python check_activation.py 8-procs --diag healthy01_5pt_diag.vtu --dt 0.1 --t-max 250
"""
import argparse
import os
import re
import sys

import numpy as np
import pyvista as pv
import vtk
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

PI = np.pi

# ----------------------------------------------------------------------------- layout and defaults
SITES = [  # name, chamber pool, default uvc z, MedalCare-XL label, Durrer area, rule
    ("LV_sept", "LV", 0.50, "x_lv,sept", "S", "LV septal face, midway between the junctions"),
    ("LV_ant", "LV", 0.775, "x_lv,ant", "LASW", "LV anterior wall, paraseptal"),
    ("LV_post", "LV", 0.33, "x_lv,post", "LPIW", "LV inferior wall, paraseptal"),
    ("RV_mod", "RV", 0.35, "x_rv,mod", "RAIW", "RV free wall, anterior of its middle"),
    ("RV_sept", "RVS", 0.30, "x_rv,sept", "-", "septum's RV face, midway between the junctions"),
]
# MedalCare-XL (Gillette et al. 2023, Table 1): angle range (anterior = +), z range, rho
MEDALCARE = {
    "LV_sept": ((-1.5, 1.5), (0.3, 0.7), 0.2),
    "LV_ant": ((1.0, PI), (0.2, 0.8), 0.2),
    "LV_post": ((-PI, -1.0), (0.2, 0.7), 0.2),
    "RV_mod": ((0.0, 1.0), (0.1, 0.6), 0.2),
    "RV_sept": ((-1.5, 1.5), (0.2, 0.4), 0.8),
}
COLORS = {"LV_sept": "#1f77b4", "LV_ant": "#ff7f0e", "LV_post": "#2ca02c", "RV_mod": "#d62728",
          "RV_sept": "#9467bd"}
PARASEPTAL_MM = 3.5        # LV_ant / LV_post: arc length from the junction into the free wall
RVM_ANGLE = PI / 6.0       # RV_mod: RV angle toward anterior from the mid free wall (MedalCare: 0..1.0 rad)
RV_DELAY = 5.0             # ms                                                  [Cranford 2018; Durrer 1970]
START_OFFSET = 1.0         # ms, production convention (first stimulus at 1.0 ms)
AMP, DUR, CYC = -71.428, 2.0, 10000.0
TARGET_VOL = 8.0           # mm3 per stimulus                                    [Cranford 2018]
VOL_PREF = (6.0, 12.0)     # mm3: site node = the nearest candidate whose block stimulates this much
VOL_ACCEPT = (4.0, 20.0)   # mm3: accepted
GROW_RADIUS_MM = 3.0       # block growth: added nodes lie within this distance of the site node ...
GROW_DEPTH_MM = 1.2        # ... and within this distance of the site's cavity surface
SEED_RADIUS_MM = 2.0       # site nodes: candidates within this distance of the target point
ENDO_TM_MAX = 0.10         # LV / RV site nodes: uvc_transmural <= this
FACING_MIN = 0.30          # LV / RV site nodes: surface normal must point into the cavity
SEPTAL_MARGIN_MM = 5.0     # septal sites: at least this far (along the wall) inside the septal arc
HIS_Z = 0.75               # septal sites stay below the His region (Durrer: the septum starts mid-way)
Z_LIMITS = (0.05, 0.95)    # all sites: away from the apex point and the base rim
MAX_DOMAIN_ID = 30         # DOMAIN_ID is a bit position in svMultiPhysics (read_msh.cpp); keep <= 30
LAYER_XML = {1: "ttp_endocardium_parameters.xml", 2: "ttp_midmyocardium_parameters.xml",
             3: "ttp_epicardium_parameters.xml"}
LAYER_NAMES = {1: "endocardial", 2: "mid-myocardial", 3: "epicardial"}


# ----------------------------------------------------------------------------- helpers
class Report:
    def __init__(self):
        self.lines, self.checks, self.blocking = [], [], []

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)

    def check(self, name, ok, detail, blocking=True):
        ok = bool(ok)
        self.checks.append((name, ok, detail, blocking))
        if not ok and blocking:
            self.blocking.append(name)
        tag = "PASS" if ok else ("FAIL" if blocking else "WARN")
        self(f"  [{tag}] {name}: {detail}")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines) + "\n")


def save_vtu(grid, path):
    """VTU with 32-bit ids, zlib compression and the data inline (base64 in each DataArray). Files with an
    <AppendedData> section, raw or base64, cannot be read by ParaView builds older than VTK 9.4 that use the
    system libexpat (Ubuntu's paraview package)."""
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(grid)
    w.SetIdTypeToInt32()
    w.SetHeaderTypeToUInt32()
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    if not w.Write():
        sys.exit(f"could not write {path}")


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def unit(v):
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length vector")
    return v / n


def circmean(*angles):
    a = np.asarray(angles, float)
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))


def xml_comment(text):
    """Text safe inside an XML comment: svMultiPhysics' parser rejects '--' there."""
    while "--" in text:
        text = text.replace("--", "-")
    return text


def domain_template(xml_text):
    """Lines of Domain id="1" of the template's CEP equation, without comments and stimulus."""
    mt = re.search(r"<Domain\s+id=\"1\"\s*>(.*?)</Domain>", xml_text, re.S)
    if not mt:
        return None
    body = re.sub(r"<!--.*?-->", "", mt.group(1), flags=re.S)
    body = re.sub(r"<Stimulus\b.*?</Stimulus>", "", body, flags=re.S)
    return [ln.strip() for ln in body.splitlines() if ln.strip()]


def default_domain_lines():
    return ["<Electrophysiology_model> TTP </Electrophysiology_model>",
            "<Isotropic_conductivity> 0 </Isotropic_conductivity>",
            "<Anisotropic_conductivity> 0 </Anisotropic_conductivity>",
            "<Include_xml> ttp_endocardium_parameters.xml </Include_xml>",
            "<ODE_solver> FE </ODE_solver>"]


def set_tag(body, tag, value):
    return re.sub(rf"<{tag}>\s*[^<]*</{tag}>", f"<{tag}> {value} </{tag}>", body)


def with_include(lines, xml_file):
    """The domain lines with their Include_xml set to xml_file (added before ODE_solver if missing)."""
    inc = f"<Include_xml> {xml_file} </Include_xml>"
    if any(ln.startswith("<Include_xml") for ln in lines):
        return [inc if ln.startswith("<Include_xml") else ln for ln in lines]
    out, placed = [], False
    for ln in lines:
        if not placed and ln.startswith("<ODE_solver"):
            out.append(inc)
            placed = True
        out.append(ln)
    return out if placed else out + [inc]


def domain_block(lines, did, comment, start=None, amp=AMP, dur=DUR, cyc=CYC):
    out = [f'  <Domain id="{did}">   <!-- {xml_comment(comment)} -->']
    stim = ['    <Stimulus type="Istim">',
            f"      <Amplitude> {amp} </Amplitude> <Start_time> {start:.1f} </Start_time>",
            f"      <Duration> {dur} </Duration> <Cycle_length> {cyc} </Cycle_length>",
            "    </Stimulus>"] if start is not None else []
    placed = False
    for ln in lines:
        if stim and not placed and ln.startswith("<ODE_solver"):
            out += stim
            placed = True
        out.append("    " + ln)
    if stim and not placed:
        out += stim
    out.append("  </Domain>")
    return "\n".join(out)


DOMAIN_RE = re.compile(r"[ \t]*<Domain\s+id=\"\d+\"\s*>.*?</Domain>[ \t]*\n?", re.S)


def splice_domains(body, blocks):
    doms = list(DOMAIN_RE.finditer(body))
    if not doms:
        return None
    return body[:doms[0].start()] + blocks + "\n" + body[doms[-1].end():]


def parse_site_z(items):
    out = {}
    names = [s[0] for s in SITES]
    for it in items or []:
        if "=" not in it:
            sys.exit(f"--site-z expects NAME=Z, got {it!r}")
        k, v = it.split("=", 1)
        if k not in names:
            sys.exit(f"--site-z: unknown site {k!r}; sites are {names}")
        out[k] = float(v)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--in", dest="inp", default="ventricles_layers.vtu")
    ap.add_argument("--out", default="ventricles_5pt.vtu", help="solver mesh file name")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--site-z", action="append", metavar="NAME=Z",
                    help="move a site along the long axis, e.g. --site-z LV_ant=0.70 (repeatable)")
    ap.add_argument("--rv-delay", type=float, default=RV_DELAY, help="ms, RV sites after the LV sites")
    ap.add_argument("--target-vol", type=float, default=TARGET_VOL, help="mm3 of stimulated volume per block")
    ap.add_argument("--amp", type=float, default=AMP)
    ap.add_argument("--dur", type=float, default=DUR)
    ap.add_argument("--cycle", type=float, default=CYC)
    ap.add_argument("--d-iso", type=float, default=None,
                    help="isotropic conductivity (mm2/ms) for every domain; with --d-aniso needed for the XML")
    ap.add_argument("--d-aniso", type=float, default=None, help="anisotropic conductivity (mm2/ms), every domain")
    ap.add_argument("--template", default=None, help="solver XML to copy everything except the Domain blocks from")
    ap.add_argument("--endo-xml", default=LAYER_XML[1], help="TP06 parameter file of endocardial domains")
    ap.add_argument("--mid-xml", default=LAYER_XML[2], help="TP06 parameter file of mid-myocardial domains")
    ap.add_argument("--epi-xml", default=LAYER_XML[3], help="TP06 parameter file of epicardial domains")
    ap.add_argument("--patch-xml", default=None, help="parameter file of the five blocks (default --endo-xml)")
    ap.add_argument("--merge-chambers", action="store_true",
                    help="one tissue domain per cell type (1-3) instead of one per chamber and cell type (1-6)")
    ap.add_argument("--dt", type=float, default=None, help="ms; sets Time_step_size in the solver XML")
    ap.add_argument("--steps", type=int, default=None, help="sets Number_of_time_steps in the solver XML")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    site_z = parse_site_z(a.site_z)
    layer_xml = {1: a.endo_xml, 2: a.mid_xml, 3: a.epi_xml}
    patch_xml = a.patch_xml or a.endo_xml
    target_vol = float(a.target_vol)
    vol_pref = (VOL_PREF[0] * target_vol / TARGET_VOL, VOL_PREF[1] * target_vol / TARGET_VOL)
    vol_accept = (VOL_ACCEPT[0] * target_vol / TARGET_VOL, VOL_ACCEPT[1] * target_vol / TARGET_VOL)
    name = os.path.splitext(os.path.basename(a.out))[0]
    os.makedirs(a.outdir, exist_ok=True)
    p_rep = os.path.join(a.outdir, name + "_report.txt")
    rep = Report()

    def fatal(msg):
        rep("")
        rep(f"STOPPED: {msg}")
        rep.save(p_rep)
        sys.exit(2)

    rep("place_stimuli_5pt.py -- five stimulus points: the MedalCare-XL fascicular sites (Durrer's early areas + RV "
        "septum) as subendocardial blocks (Cranford 2018), no fast layer")
    rep(f"input {a.inp} | block {target_vol:g} mm3 | RV delay {a.rv_delay:g} ms | pulse {a.amp} x {a.dur} ms, cycle "
        f"{a.cycle}" + (f" | site z overrides {site_z}" if site_z else ""))

    # --------------------------------------------------------------- read and validate
    if not os.path.exists(a.inp):
        fatal(f"{a.inp} not found (pass the mesh from make_cell_layers.py with --in)")
    m = pv.read(a.inp)
    if isinstance(m, pv.MultiBlock):
        m = m[0]
    if not isinstance(m, pv.UnstructuredGrid):
        m = m.cast_to_unstructured_grid()
    if not np.all(np.asarray(m.celltypes) == 10):
        fatal(f"expected a pure tetrahedral mesh; cell types {np.unique(m.celltypes)}")
    tets = np.asarray(m.cells).reshape(-1, 5)[:, 1:].astype(np.int64)
    P = np.asarray(m.points, dtype=float)
    npt, ncell = len(P), len(tets)
    need = ["uvc_longitudinal", "uvc_rotational", "uvc_transmural", "uvc_intraventricular"]
    miss = [f for f in need if f not in m.point_data]
    if miss:
        fatal(f"point fields missing: {miss}. Use the mesh that carries the UVC.")
    z = np.asarray(m.point_data["uvc_longitudinal"], float).ravel()
    rot = np.asarray(m.point_data["uvc_rotational"], float).ravel()
    tm = np.asarray(m.point_data["uvc_transmural"], float).ravel()
    itv = np.asarray(m.point_data["uvc_intraventricular"], float).ravel()
    lab = None
    for key in ("elemTag", "tags"):
        if key in m.cell_data:
            lab = np.asarray(m.cell_data[key]).astype(int).ravel()
            if not set(np.unique(lab).tolist()) <= {1, 2}:
                fatal(f"cell field {key} has values {np.unique(lab)}; expected 1 (LV), 2 (RV)")
            break
    if lab is None:
        fatal("cell field elemTag (1 LV, 2 RV) missing")
    fib_key = "fiber" if "fiber" in m.cell_data else ("FIB_DIR" if "FIB_DIR" in m.cell_data else None)
    if fib_key is None:
        fatal("cell field 'fiber' (or FIB_DIR) missing; the solver XML reads fibres from the mesh")
    fib = np.asarray(m.cell_data[fib_key], dtype=np.float64)
    if "DOMAIN_ID" in m.cell_data:
        rep("note: the input already has DOMAIN_ID; ignored, every domain is rebuilt from elemTag and cell_type")
    if "cell_type" in m.cell_data:
        ctype = np.asarray(m.cell_data["cell_type"]).astype(int).ravel()
        if not set(np.unique(ctype).tolist()) <= {1, 2, 3}:
            fatal(f"cell field cell_type has values {np.unique(ctype)}; expected 1 endo, 2 mid, 3 epi")
        if a.merge_chambers:
            tdom = ctype.astype(np.int32)
            tissue = {k: (f"{LAYER_NAMES[k]} myocardium (LV and RV)", layer_xml[k]) for k in (1, 2, 3)}
        else:
            tdom = ((lab - 1) * 3 + ctype).astype(np.int32)
            tissue = {(c - 1) * 3 + k: (f"{'LV' if c == 1 else 'RV'} {LAYER_NAMES[k]}", layer_xml[k])
                      for c in (1, 2) for k in (1, 2, 3)}
        rep("tissue domains from cell_type: " + ", ".join(f"{d} {nm}" for d, (nm, _) in tissue.items()))
    else:
        ctype = None
        tdom = lab.astype(np.int32)
        tissue = {1: ("LV myocardium", a.epi_xml), 2: ("RV myocardium", a.epi_xml)}
        patch_xml = a.patch_xml or a.epi_xml
        rep("no cell_type in the input: tissue domains 1 LV, 2 RV and the blocks all with --epi-xml (run "
            "make_cell_layers.py first for endo / mid / epi domains)")
    tissue = {d: v for d, v in tissue.items() if np.any(tdom == d)}
    n_tissue = max(tissue)

    valid = (np.isfinite(z) & np.isfinite(rot) & np.isfinite(tm) & np.isfinite(itv)
             & (z > -0.01) & (z < 1.01) & (tm > -0.01) & (tm < 1.01) & (np.abs(itv) > 0.5))
    a0, b0, c0, d0 = (P[tets[:, k]] for k in range(4))
    vol = np.abs(np.einsum("ij,ij->i", np.cross(b0 - a0, c0 - a0), d0 - a0)) / 6.0
    vnode = np.zeros(npt)
    np.add.at(vnode, tets.ravel(), np.repeat(vol / 4.0, 4))       # lumped (nodal) volume
    ed = np.unique(np.sort(np.vstack([tets[:, [i, j]] for i, j in
                                      ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]), axis=1), axis=0)
    el = np.linalg.norm(P[ed[:, 0]] - P[ed[:, 1]], axis=1)
    rep(f"mesh: {npt:,} nodes, {ncell:,} tets (LV {int((lab == 1).sum()):,}, RV {int((lab == 2).sum()):,}) | "
        f"edge mean {el.mean():.2f} mm | tet volume median {np.median(vol):.3f} mm3 | fibres from {fib_key}")
    rep(f"nodes with invalid UVC: {int((~valid).sum())}")

    inc = csr_matrix((np.ones(4 * ncell), (tets.ravel(), np.repeat(np.arange(ncell), 4))),
                     shape=(npt, ncell)).tocsr()
    n_lv = inc @ (lab == 1).astype(float)
    n_rv = inc @ (lab == 2).astype(float)
    has_lv, has_rv = n_lv > 0, n_rv > 0
    only_lv, only_rv = has_lv & ~has_rv, has_rv & ~has_lv

    # boundary faces, outward normals (out of the tissue), area-weighted node normals
    fl = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    opp = np.concatenate([tets[:, 3], tets[:, 2], tets[:, 1], tets[:, 0]])
    _, inv, cnt = np.unique(np.sort(fl, axis=1), axis=0, return_inverse=True, return_counts=True)
    bm = cnt[inv.reshape(-1)] == 1
    BF, BX = fl[bm], opp[bm]
    A, B, C = P[BF[:, 0]], P[BF[:, 1]], P[BF[:, 2]]
    fn = np.cross(B - A, C - A)
    fn[np.einsum("ij,ij->i", fn, P[BX] - A) > 0] *= -1
    nn = np.zeros((npt, 3))
    for k in range(3):
        np.add.at(nn, BF[:, k], fn)
    isb = np.linalg.norm(nn, axis=1) > 0
    nn[isb] /= np.linalg.norm(nn[isb], axis=1)[:, None]

    # --------------------------------------------------------------- 1. patient frame and UVC convention
    rep("\n1. Patient frame and UVC convention")
    lvn, rvn = valid & (itv < 0), valid & (itv > 0)
    sup = unit(P[valid & (z > 0.85)].mean(0) - P[valid & (z < 0.15)].mean(0))     # apex -> base
    lv_c, rv_c = P[lvn].mean(0), P[rvn].mean(0)
    d_rv = rv_c - lv_c
    rep.check("patient frame LPS (x left, y posterior, z superior): RV right of and in front of the LV",
              d_rv[0] < 0 and d_rv[1] < 0, f"RV centroid {-d_rv[0]:.0f} mm right, {-d_rv[1]:.0f} mm anterior of the LV's")
    rep.check("patient frame LPS: the apex points left and down", -sup[0] > 0 and -sup[2] < 0,
              f"apex direction {np.round(-sup, 2).tolist()}")
    if rep.blocking:
        fatal("the mesh is not in the CT patient frame LPS that this script assumes")
    # Which sign of uvc_rotational is anterior. The anterior LV-RV junction (anterior interventricular sulcus, which
    # starts beside the pulmonary trunk) lies on the sternocostal surface, above and in front of the inferior junction
    # (posterior sulcus, on the diaphragmatic surface). So the junction whose nodes sit higher and further forward in the
    # patient frame is anterior. (The earlier scripts took 'anterior' as the RV side of the septal-lateral axis; that
    # rule fails on Rodero case 01, where it named the inferior junction anterior.)
    ant_sup = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)      # anterior + superior in LPS
    jn_both = valid & has_lv & has_rv
    near_both = (inc @ ((inc.T @ jn_both.astype(float)) > 0).astype(float)) > 0
    signs, jcen = {}, {}
    for ch, mask in (("LV", jn_both & lvn), ("RV", near_both & rvn)):
        band = mask & (z >= 0.3) & (z <= 0.9)
        gp, gm = band & (rot > 0.3), band & (rot < -0.3)
        if gp.sum() < 10 or gm.sum() < 10:
            rep.check(f"anterior sign of uvc_rotational ({ch})", False, f"too few junction nodes (+{gp.sum()}, -{gm.sum()})")
            continue
        cp, cm = P[gp].mean(0), P[gm].mean(0)
        sep = float((cp - cm) @ ant_sup)
        signs[ch] = 1.0 if sep > 0 else -1.0
        jcen[ch] = (cp, cm) if sep > 0 else (cm, cp)          # (anterior junction, inferior junction)
        rep.check(f"anterior sign of uvc_rotational ({ch})", abs(sep) >= 15.0,
                  f"junction on the + side {cp.round(0).tolist()}, - side {cm.round(0).tolist()} mm; the + side is "
                  f"{sep:+.0f} mm along anterior-superior -> anterior is {'+' if sep > 0 else '-'}uvc_rotational")
    if rep.blocking or len(signs) < 2:
        fatal("the anterior side of uvc_rotational could not be told from the anatomy")
    s_lv, s_rv = signs["LV"], signs["RV"]
    if s_lv != s_rv:
        rep("  note: LV and RV use opposite rotational directions in this mesh")
    ant = unit((jcen["LV"][0] - jcen["LV"][1]) - ((jcen["LV"][0] - jcen["LV"][1]) @ sup) * sup)
    fw = lvn & (np.abs(rot) > 0.6 * PI)
    old_left = unit((P[fw].mean(0) - lv_c) - ((P[fw].mean(0) - lv_c) @ sup) * sup)
    rep(f"  heart axes in the patient frame: apex->base {np.round(sup, 2).tolist()}, anterior (inferior -> anterior "
        f"junction) {np.round(ant, 2).tolist()}, LV centre -> lateral wall {np.round(old_left, 2).tolist()}")
    old_ant = unit(np.cross(sup, old_left))
    old_ant = old_ant if old_ant @ d_rv > 0 else -old_ant
    band = lvn & (z >= 0.4) & (z <= 0.6)
    old_sign = 1.0 if ((P[band & (rot > 0.3 * PI) & (rot < 0.7 * PI)].mean(0)
                        - P[band & (rot < -0.3 * PI) & (rot > -0.7 * PI)].mean(0)) @ old_ant) > 0 else -1.0
    rep(f"  (the RV-centroid rule of the earlier scripts gives anterior = {'+' if old_sign > 0 else '-'}; "
        f"{'the same' if old_sign == s_lv else 'NOT the same, and not used'})")
    sign_of = {"LV": s_lv, "RV": s_rv, "RVS": s_lv}      # the septum's RV face carries LV angles

    zg = np.round(np.arange(0.0, 1.0001, 0.01), 2)

    def level_table(mask):
        cen = np.full((len(zg), 3), np.nan)
        rad = np.full(len(zg), np.nan)
        for i, zz in enumerate(zg):
            sel = mask & (np.abs(z - zz) <= 0.03)
            if sel.sum() >= 6:
                q = P[sel]
                c = q.mean(0)
                d = q - c
                d -= np.outer(d @ sup, sup)
                cen[i], rad[i] = c, np.median(np.linalg.norm(d, axis=1))
        ok = np.isfinite(rad)
        idx = np.where(ok)[0]
        for i in np.where(~ok)[0]:
            j = idx[np.argmin(np.abs(idx - i))]
            cen[i], rad[i] = cen[j], rad[j]
        return cen, rad

    lv_raw = valid & isb & lvn & (tm <= 0.05)
    rv_raw = valid & isb & rvn & (tm <= 0.05)
    if lv_raw.sum() < 100 or rv_raw.sum() < 100:
        fatal(f"too few cavity-surface nodes (LV {lv_raw.sum()}, RV {rv_raw.sum()}); is uvc_transmural 0 at the "
              "endocardium?")
    lv_cen, lv_rad = level_table(lv_raw)
    rv_cen, rv_rad = level_table(rv_raw)

    def gi(zq):
        return np.clip(np.rint(np.asarray(zq) * 100).astype(int), 0, len(zg) - 1)

    def perp(v):
        return v - np.outer(v @ sup, sup) if v.ndim == 2 else v - (v @ sup) * sup

    # facing: does the surface normal point toward the LV axis (into the cavity)? LV endocardium (septum's LV face
    # included) and RV free-wall endocardium: yes; epicardium and the septum's RV face: no.
    facing = np.full(npt, np.nan)
    bi = np.where(isb & valid)[0]
    rvec = perp(lv_cen[gi(z[bi])] - P[bi])
    rvec /= np.maximum(np.linalg.norm(rvec, axis=1), 1e-9)[:, None]
    facing[bi] = np.einsum("ij,ij->i", nn[bi], rvec)
    # distance of each node from the LV long axis at its level (for arc lengths on the septum's RV face)
    r_axis = np.linalg.norm(perp(P - lv_cen[gi(z)]), axis=1)

    # --------------------------------------------------------------- 2. junctions and the septum's RV face
    rep("\n2. LV-RV junctions (nodes shared by LV and RV cells) and the septum's RV face")
    jn_lv = jn_both & lvn
    jn_rv = near_both & rvn

    def junctions(zt, mask, s):
        """Lateral edge (90th percentile away from the septum) of the anterior and inferior LV-RV attachment at
        level zt, as an angle of the chamber whose junction nodes are passed (mask)."""
        for half in (0.02, 0.03, 0.05, 0.08):
            sel = np.where(mask & (np.abs(z - zt) <= half))[0]
            pr = s * rot[sel]                       # anterior junction on the anterior side of the septum (angle 0)
            ra, ri = rot[sel][pr > 0], rot[sel][pr < 0]
            if len(ra) >= 3 and len(ri) >= 3:
                return dict(ant=s * np.percentile(s * ra, 90), inf=-s * np.percentile(-s * ri, 90),
                            ant_med=float(np.median(ra)), inf_med=float(np.median(ri)), half=half,
                            n=(len(ra), len(ri)))
        return None

    def radius(ch, zq):
        return (rv_rad if ch == "RV" else lv_rad)[gi(zq)]

    rep("  z      LV angle: anterior edge (median)  inferior edge (median) | septal mid | LV radius mm")
    for zz in (0.2, 0.3, 0.33, 0.4, 0.5, 0.6, 0.7, 0.775, 0.85):
        j = junctions(zz, jn_lv, s_lv)
        if j is None:
            rep(f"  {zz:5.3f}  no junction nodes")
            continue
        rep(f"  {zz:5.3f}  {j['ant']:+.2f} ({j['ant_med']:+.2f})                {j['inf']:+.2f} ({j['inf_med']:+.2f})"
            f"            | {circmean(j['ant'], j['inf']):+.2f}      | {radius('LV', zz):.1f}")

    def septal_position(phi, zt):
        """Signed arc (mm, on the LV cavity radius) inside the septal arc at level zt (+ inside, - outside) and
        the side (+1 anterior, -1 inferior)."""
        j = junctions(zt, jn_lv, s_lv)
        if j is None:
            return np.nan, 0
        mid = circmean(j["ant"], j["inf"])
        side = 1 if s_lv * wrap(phi - mid) > 0 else -1
        half = abs(wrap((j["ant"] if side > 0 else j["inf"]) - mid))
        return (half - abs(wrap(phi - mid))) * float(radius("LV", zt)), side

    je = np.full((len(zg), 2), np.nan)
    for i, zz in enumerate(zg):
        j = junctions(zz, jn_lv, s_lv)
        if j is not None:
            je[i] = j["ant"], j["inf"]
    okj = np.where(np.isfinite(je[:, 0]))[0]
    for i in np.where(~np.isfinite(je[:, 0]))[0]:
        je[i] = je[okj[np.argmin(np.abs(okj - i))]]
    gz = gi(z)
    jmid = np.arctan2(np.sin(je[gz, 0]) + np.sin(je[gz, 1]), np.cos(je[gz, 0]) + np.cos(je[gz, 1]))
    jhalf = np.where(s_lv * wrap(rot - jmid) > 0, np.abs(wrap(je[gz, 0] - jmid)), np.abs(wrap(je[gz, 1] - jmid)))
    in_sept_arc = np.abs(wrap(rot - jmid)) < jhalf
    face_normals = valid & isb & lvn & only_lv & (facing < -0.3) & in_sept_arc & (z <= 0.95)
    if "septum_rv_face" in m.point_data:
        rvface_src = "septum_rv_face from make_cell_layers.py (ray casting)"
        sept_rv_face = valid & isb & only_lv & (np.asarray(m.point_data["septum_rv_face"]).ravel() > 0)
        agree = (sept_rv_face & face_normals).sum() / max(1, sept_rv_face.sum())
        rep(f"  septum's RV face: {int(sept_rv_face.sum()):,} nodes ({rvface_src}); {100 * agree:.0f}% of them also "
            "face away from the LV between the junctions")
    else:
        rvface_src = "surface normals (LV-labelled surface facing away from the LV, between the junctions)"
        sept_rv_face = face_normals
        rep(f"  septum's RV face: {int(sept_rv_face.sum()):,} nodes ({rvface_src})")
    if sept_rv_face.sum() < 100:
        fatal("septum's RV face not found (fewer than 100 nodes)")

    pools = {"LV": valid & isb & lvn & only_lv & (tm <= ENDO_TM_MAX) & (facing >= FACING_MIN),
             "RV": valid & isb & rvn & only_rv & (tm <= ENDO_TM_MAX) & (facing >= FACING_MIN),
             "RVS": sept_rv_face & (z <= 0.95)}
    rep(f"  candidate site nodes: LV cavity surface {pools['LV'].sum():,}, RV cavity surface {pools['RV'].sum():,}, "
        f"septum's RV face {pools['RVS'].sum():,}")

    # --------------------------------------------------------------- 3. targets
    rep("\n3. Sites (Durrer 1970 early areas as MedalCare-XL fascicular sites)")
    zt_of = {nm: site_z.get(nm, zd) for nm, _, zd, *_ in SITES}
    targets = {}
    for nm, ch, _, _, _, _ in SITES:
        zt = zt_of[nm]
        if ch in ("LV", "RVS"):
            j = junctions(zt, jn_lv, s_lv)
            if j is None:
                fatal(f"no LV-RV junction nodes near z {zt} (needed for {nm})")
            if nm in ("LV_sept", "RV_sept"):
                targets[nm] = circmean(j["ant"], j["inf"])
            elif nm == "LV_ant":
                targets[nm] = wrap(j["ant"] + s_lv * PARASEPTAL_MM / float(radius("LV", zt)))
            else:
                targets[nm] = wrap(j["inf"] - s_lv * PARASEPTAL_MM / float(radius("LV", zt)))
        else:
            targets[nm] = s_rv * RVM_ANGLE
    # the septal midline must face the RV
    sel = np.where(lv_raw & (np.abs(z - 0.5) <= 0.03))[0]
    dvec = perp(P[sel] - lv_cen[gi(z[sel])])
    dvec /= np.linalg.norm(dvec, axis=1)[:, None]
    to_rv = unit(perp(rv_c - lv_c))
    sept_dir = float(np.median(rot[sel[dvec @ to_rv >= 0.9]])) if np.any(dvec @ to_rv >= 0.9) else np.nan
    rep.check("septal midline faces the RV", np.isfinite(sept_dir) and abs(wrap(targets["LV_sept"] - sept_dir)) <= 0.5,
              f"midway between the junctions {targets['LV_sept']:+.2f} rad; LV surface toward the RV centroid "
              f"{sept_dir:+.2f} rad")

    # --------------------------------------------------------------- blocks
    ip_, ix_ = inc.indptr, inc.indices
    d_cav = {"LV": cKDTree(P[lv_raw]).query(P, workers=-1)[0], "RV": cKDTree(P[rv_raw]).query(P, workers=-1)[0],
             "RVS": cKDTree(P[sept_rv_face]).query(P, workers=-1)[0]}
    tissue_of = {"LV": only_lv, "RV": only_rv, "RVS": only_lv}     # the septum is LV-labelled
    node_tree = cKDTree(P)
    in_patch = np.zeros(ncell, bool)
    patch_cache = {}

    def patch_veff(cells):
        in_patch[cells] = True
        v = 0.0
        for q in np.unique(tets[cells]):
            cq = ix_[ip_[q]:ip_[q + 1]]
            v += vnode[q] / (1 + len(np.unique(tdom[cq[~in_patch[cq]]])))
        in_patch[cells] = False
        return v

    def grow(k0, ch):
        """Block of site node k0: its 1-ring, plus the 1-rings of the nearest nodes of the same tissue within
        GROW_DEPTH_MM of the site's cavity surface, one at a time, keeping the size whose stimulated volume is
        closest to the target. Returns (core nodes, cells, stimulated volume)."""
        key = (k0, ch)
        if key not in patch_cache:
            near = np.asarray(node_tree.query_ball_point(P[k0], GROW_RADIUS_MM), dtype=np.int64)
            near = near[tissue_of[ch][near] & (d_cav[ch][near] <= GROW_DEPTH_MM) & (near != k0)]
            near = near[np.argsort(np.linalg.norm(P[near] - P[k0], axis=1), kind="stable")]
            core, cells = [k0], ix_[ip_[k0]:ip_[k0 + 1]]
            v = patch_veff(cells)
            steps = [(list(core), cells, v)]
            for q in near:
                if v >= target_vol:
                    break
                core.append(int(q))
                cells = np.union1d(cells, ix_[ip_[q]:ip_[q + 1]])
                v = patch_veff(cells)
                steps.append((list(core), cells, v))
            patch_cache[key] = min(steps, key=lambda t: abs(np.log(t[2] / target_vol)))
        return patch_cache[key]

    def best_by_volume(cand, err, ch, max_eval=60):
        order = np.argsort(err, kind="stable")
        best, best_cost = int(order[0]), np.inf
        for j in order[:max_eval]:
            v = grow(int(cand[j]), ch)[2]
            if vol_pref[0] <= v <= vol_pref[1]:
                return int(j)
            cost = abs(np.log(v / target_vol))
            if cost < best_cost:
                best, best_cost = int(j), cost
        return best

    def arc_mm(ch, cand, phit, zt):
        dphi = np.abs(wrap(rot[cand] - phit))
        if ch == "RVS":                  # the RV face lies further out than the LV cavity: use each node's radius
            return dphi * r_axis[cand]
        return dphi * radius(ch, zt)

    def pick(ch, zt, phit):
        pool = pools[ch]
        for dz, arc in ((0.01, 1.5), (0.02, 3.0), (0.03, 4.5), (0.05, 6.0)):
            cand = np.where(pool & (np.abs(z - zt) <= dz))[0]
            cand = cand[arc_mm(ch, cand, phit, zt) <= arc]
            if len(cand) >= 3:
                T = P[cand].mean(0)
                near = np.where(pool)[0]
                dT = np.linalg.norm(P[near] - T, axis=1)
                near, dT = near[dT <= SEED_RADIUS_MM], dT[dT <= SEED_RADIUS_MM]
                if not len(near):
                    near, dT = cand, np.linalg.norm(P[cand] - T, axis=1)
                return int(near[best_by_volume(near, dT, ch)]), T
        return None, None

    sites = []
    for i, (nm, ch, _, mc, durrer, rule) in enumerate(SITES):
        k, T = pick(ch, zt_of[nm], targets[nm])
        if k is None:
            fatal(f"no candidate node near the {nm} target (z {zt_of[nm]}, angle {targets[nm]:+.2f})")
        rv = ch in ("RV", "RVS")
        s = dict(name=nm, ch=ch, chamber="RV" if rv else "LV", mc=mc, durrer=durrer, rule=rule, node=k,
                 target_z=zt_of[nm], target_phi=targets[nm], did=n_tissue + 1 + i,
                 t=float(a.rv_delay) if rv else 0.0)
        s["start"] = START_OFFSET + s["t"]
        sites.append(s)
        rep(f"  {nm:8s} {mc:9s} ({durrer:4s}) {rule:47s} target z {zt_of[nm]:.3f} angle {targets[nm]:+.3f} -> node "
            f"{k:6d}: z {z[k]:.3f} angle {rot[k]:+.3f} transmural {tm[k]:.2f} | {np.linalg.norm(P[k] - T):.1f} mm from "
            f"the target point | Start_time {s['start']:.1f} ms")
    rep(f"  domain IDs {sites[0]['did']}-{sites[-1]['did']}")

    # --------------------------------------------------------------- 4. position checks
    rep("\n4. Position checks")
    for s in sites:
        k, nm, ch = s["node"], s["name"], s["ch"]
        if ch == "RVS":
            rep.check(f"{nm} on the septum's RV face", pools["RVS"][k],
                      f"LV-labelled surface node, transmural {tm[k]:.2f}, facing {facing[k]:+.2f}")
        else:
            rep.check(f"{nm} on the {ch} cavity surface", pools[ch][k],
                      f"transmural {tm[k]:.2f}, facing {facing[k]:+.2f}, cells "
                      f"{'LV' if only_lv[k] else ('RV' if only_rv[k] else 'mixed')}")
        rep.check(f"{nm} z inside {Z_LIMITS}", Z_LIMITS[0] <= z[k] <= Z_LIMITS[1], f"z {z[k]:.3f}")
        inside, side = septal_position(rot[k], z[k])
        s["septal_mm"] = inside if ch != "RV" else np.nan
        if nm in ("LV_sept", "RV_sept"):
            rep.check(f"{nm} on the septum, away from the junctions", inside >= SEPTAL_MARGIN_MM,
                      f"{inside:.1f} mm inside the septal arc (min {SEPTAL_MARGIN_MM:g})")
            rep.check(f"{nm} below the His region", z[k] <= HIS_Z, f"z {z[k]:.3f} (max {HIS_Z})")
        elif nm in ("LV_ant", "LV_post"):
            want = 1 if nm == "LV_ant" else -1
            rep.check(f"{nm} on the {'anterior' if want > 0 else 'inferior'} free wall, next to the junction",
                      inside < 0 and side == want,
                      f"{-inside:.1f} mm lateral to the {'anterior' if side > 0 else 'inferior'} junction")
        else:
            j = junctions(z[k], jn_rv, s_rv)
            ok = j is not None and 0 < s_rv * rot[k] < s_rv * j["ant"]
            rep.check(f"{nm} on the anterior half of the RV free wall", ok,
                      f"RV angle {rot[k]:+.2f} between mid free wall 0 and the anterior junction "
                      f"{(j['ant'] if j else float('nan')):+.2f}")
    rep("\n  MedalCare-XL ranges (Gillette et al. 2023, Table 1; angle as anterior = +)")
    for s in sites:
        (p0, p1), (z0, z1), rho = MEDALCARE[s["name"]]
        phi = sign_of[s["ch"]] * rot[s["node"]]
        s["phi_ant"] = float(phi)
        rep.check(f"{s['name']} inside {s['mc']}", (p0 - 1e-9 <= phi <= p1 + 1e-9) and (z0 <= z[s["node"]] <= z1),
                  f"angle {phi:+.2f} in [{p0:+.2f}, {p1:+.2f}], z {z[s['node']]:.3f} in [{z0}, {z1}]")
    nodes_all = np.array([s["node"] for s in sites])
    pair = [(np.linalg.norm(P[nodes_all[i]] - P[nodes_all[j]]), sites[i]["name"], sites[j]["name"])
            for i in range(len(sites)) for j in range(i + 1, len(sites))]
    dmin = min(pair)
    rep(f"  closest pair of sites: {dmin[1]} - {dmin[2]} {dmin[0]:.1f} mm")
    rep.check("sites far enough apart to be separate stimuli", dmin[0] >= 10.0, f"{dmin[0]:.1f} mm (min 10)")

    # --------------------------------------------------------------- 5. blocks and domains
    rep("\n5. Blocks and domains")
    smp = np.where(pools["LV"] | pools["RV"])[0]
    smp = np.random.default_rng(0).choice(smp, min(400, len(smp)), replace=False)
    gv = np.array([patch_veff(ix_[ip_[k]:ip_[k + 1]]) for k in smp])
    rep(f"  one node's 1-ring on this mesh stimulates {np.percentile(gv, 5):.1f}-{np.percentile(gv, 95):.1f} mm3 "
        f"(5-95%, median {np.median(gv):.1f}); target {target_vol:g} mm3 (Cranford: 8). A block grows over the "
        f"1-rings of the nearest nodes within {GROW_DEPTH_MM:g} mm of the cavity surface; each site node is the "
        f"nearest candidate whose block gives {vol_pref[0]:g}-{vol_pref[1]:g} mm3")
    dom = tdom.copy()
    for s in sites:
        core, cells, _ = grow(s["node"], s["ch"])
        if np.any(dom[cells] > n_tissue):
            fatal(f"block of {s['name']} overlaps another block")
        dom[cells] = s["did"]
        s["cells"], s["core"] = cells, core
    dids = np.unique(dom)
    want_ids = sorted(tissue) + [s["did"] for s in sites]
    rep.check("domain IDs", dids.max() <= MAX_DOMAIN_ID and dids.tolist() == want_ids,
              f"{dids.tolist()} (bit positions in svMultiPhysics, max {MAX_DOMAIN_ID})")
    onehot = csr_matrix((np.ones(ncell), (np.arange(ncell), np.searchsorted(dids, dom))), shape=(ncell, len(dids)))
    present = (inc @ onehot).toarray() > 0
    ndom = present.sum(1)
    wfrac = present / np.maximum(ndom, 1)[:, None]
    col = {d: i for i, d in enumerate(dids)}
    pulse_weight = np.zeros(npt)
    first_start = np.full(npt, np.nan)
    site_id = np.zeros(npt, np.int32)
    lv_epi = valid & isb & lvn & only_lv & (facing < -0.3) & ~sept_rv_face   # LV outer surface
    rv_epi = valid & isb & rvn & (tm >= 0.9)                                 # RV outer surface
    lv_cav = lv_raw                                                          # LV cavity surface (septal LV face)
    for s in sites:
        w = wfrac[:, col[s["did"]]]
        s["veff"] = float((w * vnode).sum())
        s["tetvol"] = float(vol[s["cells"]].sum())
        s["w_site"] = float(w[s["node"]])
        pn = np.unique(tets[s["cells"]])
        s["pnodes"] = pn
        s["radius"] = float(np.max(np.linalg.norm(P[pn] - P[s["node"]], axis=1)))
        s["depth"] = float(np.max(d_cav[s["ch"]][pn]))
        s["tm_range"] = (float(tm[pn].min()), float(tm[pn].max()))
        if s["ch"] == "LV":
            s["n_out"] = int((lv_epi[pn] | sept_rv_face[pn]).sum())
            out_what = "on the LV epicardium or the septum's RV face"
        elif s["ch"] == "RVS":
            s["n_out"] = int((lv_epi[pn] | lv_cav[pn] | has_rv[pn]).sum())
            out_what = "on the LV cavity surface, the epicardium or RV free-wall tissue"
        else:
            s["n_out"] = int(rv_epi[pn].sum())
            out_what = "on the RV epicardium"
        s["out_what"] = out_what
        s["lv_frac"] = float(np.mean(lab[s["cells"]] == 1))
        if ctype is not None:
            cv_ = vol[s["cells"]]
            s["endo_frac"] = float(cv_[ctype[s["cells"]] == 1].sum() / cv_.sum())
        else:
            s["endo_frac"] = np.nan
        s["centroid"] = P[pn].mean(0)
        pulse_weight += w
        hit = w > 0
        first_start[hit] = np.fmin(first_start[hit], s["start"])
        site_id[s["node"]] = s["did"]
        rep(f"  {s['name']:8s} domain {s['did']:2d} | {len(s['core']):2d} core nodes, {len(s['cells']):3d} tets, "
            f"{len(pn):3d} nodes, {s['tetvol']:4.1f} mm3 of tets | stimulated {s['veff']:4.1f} mm3 | radius "
            f"{s['radius']:.1f} mm, depth {s['depth']:.1f} mm, transmural {s['tm_range'][0]:.2f}-{s['tm_range'][1]:.2f}"
            + (f" | {100 * s['endo_frac']:.0f}% endocardial cells" if ctype is not None else "")
            + f" | Start_time {s['start']:.1f} ms")
    for s in sites:
        rep.check(f"{s['name']} site node gets the full pulse", s["w_site"] == 1.0, f"pulse fraction {s['w_site']:.2f}")
        rep.check(f"{s['name']} stimulated volume ~{target_vol:g} mm3", vol_accept[0] <= s["veff"] <= vol_accept[1],
                  f"{s['veff']:.1f} mm3 (accepted {vol_accept[0]:g}-{vol_accept[1]:g})")
        rep.check(f"{s['name']} block stays under its own cavity surface", s["n_out"] == 0,
                  f"{s['n_out']} block nodes {s['out_what']}", blocking=(s["ch"] != "RV"))
        want_lab = 2 if s["ch"] == "RV" else 1
        rep.check(f"{s['name']} block lies in {'RV' if want_lab == 2 else 'LV-labelled'} tissue",
                  np.all(lab[s["cells"]] == want_lab), f"{100 * np.mean(lab[s['cells']] == want_lab):.0f}% of its tets")
    shared = (present[:, [col[s['did']] for s in sites]].sum(1) > 1).sum()
    rep.check("blocks do not share nodes", shared == 0, f"{shared} nodes in two blocks")
    rvs_ids = [s["did"] for s in sites if s["ch"] == "RVS"]
    rvs_w = wfrac[:, [col[d] for d in rvs_ids]].sum(1) if rvs_ids else np.zeros(npt)
    touched = lv_epi & (pulse_weight > 0)
    rep.check("no stimulus on the LV epicardium", touched.sum() == 0,
              f"{touched.sum()} LV outer-surface nodes receive a pulse")
    rvface_other = sept_rv_face & (pulse_weight - rvs_w > 1e-12)
    rep.check("only RV_sept stimulates the septum's RV face", rvface_other.sum() == 0,
              f"{rvface_other.sum()} RV-face nodes get a pulse from another block")

    # --------------------------------------------------------------- 6. literature summary
    rep("\n6. The five points against the literature")
    rep("  name     MedalCare-XL  Durrer  chamber  angle(ant+)  z      transmural   rho(MC)  Start_time")
    for s in sites:
        (p0, p1), (z0, z1), rho = MEDALCARE[s["name"]]
        rep(f"  {s['name']:8s} {s['mc']:12s}  {s['durrer']:6s}  {s['chamber']:7s}  {s['phi_ant']:+6.2f}       "
            f"{z[s['node']]:.3f}  {s['tm_range'][0]:.2f}-{s['tm_range'][1]:.2f}    {rho:.1f}      {s['start']:.1f} ms")
    rep("  Blocks lie under the cavity surface (Cranford: subendocardial). MedalCare-XL sets its discs at 20% of the wall "
        "from the cavity (rho 0.2; RV septum rho 0.8 = 20% from the RV face) on a fast endocardial layer, which this "
        "layout leaves out.")

    # --------------------------------------------------------------- 7. outputs
    rep("\n7. Outputs")
    diag = m.copy()
    diag.clear_data()
    for f in need:
        diag.point_data[f] = np.asarray(m.point_data[f], float)
    diag.point_data["site_id"] = site_id
    diag.point_data["pulse_weight"] = pulse_weight
    diag.point_data["start_time_ms"] = first_start
    diag.point_data["facing"] = facing
    diag.point_data["septum_rv_face"] = sept_rv_face.astype(np.int32)
    diag.field_data["site_names"] = np.array([s["name"] for s in sites])
    diag.field_data["site_domains"] = np.array([s["did"] for s in sites], np.int32)
    diag.field_data["rotational_anterior_sign"] = np.array([s_lv, s_rv], float)     # LV, RV
    diag.cell_data["DOMAIN_ID"] = dom.astype(np.int32)
    diag.cell_data["chamber"] = lab.astype(np.int32)
    if ctype is not None:
        diag.cell_data["cell_type"] = ctype.astype(np.int32)
    diag.cell_data["tissue_domain"] = tdom.astype(np.int32)
    p_diag = os.path.join(a.outdir, name + "_diag.vtu")
    save_vtu(diag, p_diag)
    rep(f"  {p_diag}")

    p_csv = os.path.join(a.outdir, name + "_sites.csv")
    with open(p_csv, "w", encoding="utf-8") as fh:
        fh.write("site,medalcare,durrer,chamber,domain_id,start_time_ms,node,x,y,z_mm,uvc_z,uvc_angle_rad,"
                 "angle_anterior_plus_rad,mc_angle_min,mc_angle_max,mc_z_min,mc_z_max,mc_rho,transmural_min,"
                 "transmural_max,septal_arc_mm,core_nodes,tets,block_nodes,tet_volume_mm3,stimulated_volume_mm3,"
                 "radius_mm,depth_mm,endo_cell_fraction,centroid_x,centroid_y,centroid_z\n")
        for s in sites:
            k = s["node"]
            (p0, p1), (z0, z1), rho = MEDALCARE[s["name"]]
            fh.write(f"{s['name']},{s['mc'].replace(',', ' ')},{s['durrer']},{s['chamber']},{s['did']},"
                     f"{s['start']:.1f},{k},{P[k, 0]:.3f},{P[k, 1]:.3f},{P[k, 2]:.3f},{z[k]:.4f},{rot[k]:.4f},"
                     f"{s['phi_ant']:.4f},{p0:.4f},{p1:.4f},{z0},{z1},{rho},{s['tm_range'][0]:.3f},"
                     f"{s['tm_range'][1]:.3f},{s['septal_mm']:.1f},{len(s['core'])},{len(s['cells'])},"
                     f"{len(s['pnodes'])},{s['tetvol']:.2f},{s['veff']:.2f},{s['radius']:.2f},{s['depth']:.2f},"
                     f"{s['endo_frac']:.3f},{s['centroid'][0]:.3f},{s['centroid'][1]:.3f},{s['centroid'][2]:.3f}\n")
    rep(f"  {p_csv}")

    if not a.no_png:
        try:
            p_png = os.path.join(a.outdir, name + "_uvc_map.png")
            draw_map(p_png, z, rot, pools, sites, jn_lv, jn_rv, s_lv, s_rv, junctions, a)
            rep(f"  {p_png}")
        except Exception as exc:  # the map is a convenience; never block on it
            rep(f"  map not drawn: {exc}")

    have_cond = a.d_iso is not None and a.d_aniso is not None
    snippet, blocks, used_xml, cond = None, [], [], ""
    if have_cond:
        tmpl_xml, lines = None, None
        if a.template:
            if not os.path.exists(a.template):
                fatal(f"template {a.template} not found")
            with open(a.template, encoding="utf-8") as fh:
                tmpl_xml = fh.read()
            lines = domain_template(tmpl_xml)
            if lines is None:
                fatal(f"no <Domain id=\"1\"> in {a.template}")
        if lines is None:
            lines = default_domain_lines()
        lines = [set_tag(ln, "Isotropic_conductivity", a.d_iso) for ln in lines]
        lines = [set_tag(ln, "Anisotropic_conductivity", a.d_aniso) for ln in lines]
        cond = f"isotropic {a.d_iso:g}, anisotropic {a.d_aniso:g} mm2/ms"
        rep(f"  every domain: {cond}")
        blocks = [domain_block(with_include(lines, f), d, f"{nm}, no stimulus") for d, (nm, f) in sorted(tissue.items())]
        for s in sites:
            blocks.append(domain_block(with_include(lines, patch_xml), s["did"],
                                       f"{s['name']} ({s['mc']}, {s['chamber']}), {len(s['cells'])} tets, "
                                       f"{s['veff']:.1f} mm3, fires {s['t']:.0f} ms after LV onset",
                                       start=s["start"], amp=a.amp, dur=a.dur, cyc=a.cycle))
        snippet = "\n".join(blocks) + "\n"
        used_xml = sorted({f for _, f in tissue.values()} | {patch_xml})
        rep("  parameter files: " + ", ".join(used_xml))
    else:
        tmpl_xml = None
        rep("  no --d-iso / --d-aniso: Domain blocks and solver XML not written (set the conductivity calibrated "
            "for this mesh)")

    rep("\nSummary")
    nfail = sum(1 for c in rep.checks if not c[1] and c[3])
    nwarn = sum(1 for c in rep.checks if not c[1] and not c[3])
    rep(f"  checks: {sum(1 for c in rep.checks if c[1])} passed, {nfail} failed, {nwarn} warnings")
    if rep.blocking:
        rep("  solver mesh and XML NOT written; failed: " + "; ".join(rep.blocking))
        rep.save(p_rep)
        sys.exit(1)
    clean = m.copy()
    clean.clear_data()
    clean.cell_data["DOMAIN_ID"] = np.asarray(dom, np.int32)
    clean.cell_data["FIB_DIR"] = np.asarray(fib, np.float64)
    p_out = os.path.join(a.outdir, a.out)
    clean.save(p_out)      # pyvista's default VTU (64-bit ids, zlib): the encoding svMultiPhysics already read
    rep(f"  {p_out} (DOMAIN_ID int32 + FIB_DIR float64)")
    if snippet is not None:
        p_dom = os.path.join(a.outdir, name + "_domains.xml")
        with open(p_dom, "w", encoding="utf-8") as fh:
            fh.write(snippet)
        rep(f"  {p_dom} ({len(blocks)} Domain blocks)")
    if snippet is not None and tmpl_xml is not None:
        body = tmpl_xml[tmpl_xml.find("<svMultiPhysicsFile"):]
        body = splice_domains(body, snippet.rstrip("\n"))
        if body is None:
            rep("  solver XML not written: no <Domain> blocks found in the template")
        else:
            for tag in ("Mesh_file_path", "Fiber_direction_file_path", "Domain_file_path"):
                body = set_tag(body, tag, a.out)
            if a.dt is not None:
                body = set_tag(body, "Time_step_size", a.dt)
            if a.steps is not None:
                body = set_tag(body, "Number_of_time_steps", a.steps)
            dt_s = re.search(r"<Time_step_size>\s*([^<\s]+)", body)
            n_s = re.search(r"<Number_of_time_steps>\s*([^<\s]+)", body)
            tdesc = ", ".join(f"{d} = {nm}" for d, (nm, _) in sorted(tissue.items()))
            head_lines = [
                "=" * 69,
                "svMultiPhysics EP + pseudo-ECG, five stimulus points (MedalCare-XL fascicular sites, Durrer 1970),",
                "no fast layer, no Purkinje network.",
                f"Mesh: {a.out} (place_stimuli_5pt.py; run settings from {os.path.basename(a.template)}).",
                f"DOMAIN_ID: {tdesc} (no stimulus);",
                f"{sites[0]['did']}-{sites[-1]['did']} = " + ", ".join(s["name"] for s in sites)
                + f" (~{target_vol:g} mm3 subendocardial blocks, {patch_xml}).",
                f"LV sites Start_time {START_OFFSET:.1f} ms, RV sites {START_OFFSET + a.rv_delay:.1f} ms; pulse "
                f"{a.amp} x {a.dur} ms.",
                f"One conductivity everywhere: {cond}",
                f"Time_step_size {dt_s.group(1) if dt_s else '?'} ms x Number_of_time_steps "
                f"{n_s.group(1) if n_s else '?'}.",
                f"Needs in the run folder: {', '.join(used_xml)}, x/y/z_coords.dat (electrodes in this mesh's "
                "coordinates).",
                "=" * 69]
            head = ('<?xml version="1.0" encoding="UTF-8" ?>\n<!-- '
                    + "\n     ".join(xml_comment(h) for h in head_lines) + " -->\n")
            p_xml = os.path.join(a.outdir, "solver_" + name + ".xml")
            with open(p_xml, "w", encoding="utf-8") as fh:
                fh.write(head + body)
            rep(f"  {p_xml}")
    rep.save(p_rep)


def draw_map(path, z, rot, pools, sites, jn_lv, jn_rv, s_lv, s_rv, junctions, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharey=True)
    zs = np.arange(0.15, 0.91, 0.025)
    panels = ((axes[0], "LV", s_lv, jn_lv, "LV cavity surface: septum around 0, lateral wall at +/-pi"),
              (axes[1], "RVS", s_lv, jn_lv, "septum's RV face (LV angles)"),
              (axes[2], "RV", s_rv, jn_rv, "RV cavity surface: mid free wall at 0"))
    for ax, ch, s_ch, jmask, title in panels:
        pm = pools[ch]
        ax.scatter(s_ch * rot[pm], z[pm], s=1, c="0.82", lw=0, rasterized=True)
        ja, ji = [], []
        for zz in zs:
            j = junctions(zz, jmask, s_ch)
            ja.append(s_ch * j["ant"] if j else np.nan)
            ji.append(s_ch * j["inf"] if j else np.nan)
        ax.plot(ja, zs, "k--", lw=1, label="LV-RV junction (lateral edge)")
        ax.plot(ji, zs, "k--", lw=1)
        for s in sites:
            if s["ch"] != ch:
                continue
            (p0, p1), (z0, z1), _ = MEDALCARE[s["name"]]
            ax.add_patch(Rectangle((p0, z0), p1 - p0, z1 - z0, fill=False, ec=COLORS[s["name"]], lw=1.2, ls=":"))
            k = s["node"]
            pn = s["pnodes"]
            ax.scatter(s_ch * rot[pn], z[pn], s=8, color=COLORS[s["name"]], alpha=0.45, lw=0)
            ax.scatter([s_ch * rot[k]], [z[k]], s=70, marker="o", color=COLORS[s["name"]], edgecolor="k", lw=0.8,
                       zorder=5)
            ax.annotate(f"{s['name']} ({s['did']}), {s['start']:.0f} ms", (s_ch * rot[k], z[k]), xytext=(6, 4),
                        textcoords="offset points", fontsize=9)
        ax.set_xlim(-PI, PI)
        ax.set_xlabel("uvc_rotational as anterior = + (rad)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("uvc_longitudinal (0 apex, 1 base)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Five stimulus points (dots: block nodes; dotted boxes: MedalCare-XL ranges, Gillette et al. 2023) | "
                 f"LV at {START_OFFSET:.1f} ms, RV at {START_OFFSET + a.rv_delay:.1f} ms", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
