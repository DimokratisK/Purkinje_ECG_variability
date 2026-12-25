#!/usr/bin/env python3
"""
build_ventricles.py -- step 1 of the pseudo-ECG mesh pipeline: cut the ventricles out of a dataset four-chamber mesh
                       and keep the dataset's own fibres, sheets and UVC (no resampling, no interpolation).

Reads one of
  Rodero et al. 2021 healthy cohort   NN.vtk   (cell ID, fibres, sheets; point RHO.dat PHI.dat Z.dat V.dat; -10 outside)
  Strocchi et al. 2020 HF cohort      NN.case  (cell tags, fiber, sheet; point uvc_*; -100 outside)
Writes (to --outdir)
  ventricles.vtu          cell data elemTag (1 LV, 2 RV), fiber, sheet (unit, float64)
                          point data uvc_longitudinal (0 apex, 1 base), uvc_transmural (0 endo, 1 epi),
                          uvc_rotational (rad), uvc_intraventricular (-1 LV, +1 RV)
  ventricles_report.txt   counts, resolution, UVC conventions as found, fibre helix-angle profile

Checks (PASS/FAIL; a FAIL stops the mesh from being written)
  every ventricular node has UVC (no outside-value), uvc_longitudinal 0 at the apex and 1 at the base,
  uvc_transmural 0 on the cavity surfaces and 1 on the outer surface, uvc_rotational 0 on the septum (its
  midline midway between the LV-RV junctions, within 0.5 rad), intraventricular -1 on LV cells and +1 on RV cells,
  unit fibres, positive tetrahedron volumes.
Reported (no pass/fail): which sign of uvc_rotational is anterior, fibre helix angle through the wall.

Usage
  python build_ventricles.py --in 01.vtk --outdir output/healthy_01
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
import vtk
from scipy.sparse import csr_matrix

NAMES = {  # standard name: candidates in the datasets
    "uvc_longitudinal": ("uvc_longitudinal", "Z.dat", "Z"),
    "uvc_transmural": ("uvc_transmural", "RHO.dat", "RHO", "rho"),
    "uvc_rotational": ("uvc_rotational", "PHI.dat", "PHI", "phi"),
    "uvc_intraventricular": ("uvc_intraventricular", "V.dat", "V"),
    "elemTag": ("elemTag", "tags", "ID"),
    "fiber": ("fiber", "fibres", "fibers"),
    "sheet": ("sheet", "sheets"),
}


class Report:
    def __init__(self):
        self.lines, self.failed = [], []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def check(self, name, ok, detail):
        if not ok:
            self.failed.append(name)
        self(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def find(data, key):
    for c in NAMES[key]:
        if c in data:
            return c
    return None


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


def tet_grad(P, T, f):
    x0 = P[T[:, 0]]
    A = np.stack([P[T[:, 1]] - x0, P[T[:, 2]] - x0, P[T[:, 3]] - x0], axis=1)
    b = np.stack([f[T[:, k]] - f[T[:, 0]] for k in (1, 2, 3)], axis=1)
    ok = np.abs(np.linalg.det(A)) > 1e-12
    g = np.full((len(T), 3), np.nan)
    g[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--tags", type=int, nargs=2, default=(1, 2), help="LV and RV myocardium tags")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rep = Report()
    rep(f"build_ventricles.py | input {a.inp}")

    src = pv.read(a.inp)
    if isinstance(src, pv.MultiBlock):
        src = src[0]
    keys = {k: find(src.cell_data if k in ("elemTag", "fiber", "sheet") else src.point_data, k) for k in NAMES}
    miss = [k for k, v in keys.items() if v is None and k != "sheet"]
    if miss:
        sys.exit(f"fields not found: {miss}; have point {list(src.point_data)} cell {list(src.cell_data)}")
    rep("  fields: " + ", ".join(f"{k} <- {v}" for k, v in keys.items()))
    tag_all = np.asarray(src.cell_data[keys["elemTag"]]).astype(int)
    keep = np.where(np.isin(tag_all, a.tags))[0]
    rep(f"  {src.n_points:,} nodes, {src.n_cells:,} cells in the input; ventricles (tags {a.tags[0]}, {a.tags[1]}): "
        f"{len(keep):,} cells")
    m = src.extract_cells(keep)
    if not np.all(np.asarray(m.celltypes) == 10):
        sys.exit("ventricles are not all tetrahedra")
    P = np.asarray(m.points, float)
    T = np.asarray(m.cells).reshape(-1, 5)[:, 1:].astype(np.int64)
    n, ne = len(P), len(T)
    lab = np.where(np.asarray(m.cell_data[keys["elemTag"]]).astype(int) == a.tags[0], 1, 2).astype(np.int32)
    z = np.asarray(m.point_data[keys["uvc_longitudinal"]], float)
    tm = np.asarray(m.point_data[keys["uvc_transmural"]], float)
    rot = np.asarray(m.point_data[keys["uvc_rotational"]], float)
    itv = np.asarray(m.point_data[keys["uvc_intraventricular"]], float)
    fib = np.asarray(m.cell_data[keys["fiber"]], float)
    she = np.asarray(m.cell_data[keys["sheet"]], float) if keys["sheet"] else None

    rep("\n1. Mesh")
    x0 = P[T[:, 0]]
    vol6 = np.einsum("ij,ij->i", np.cross(P[T[:, 1]] - x0, P[T[:, 2]] - x0), P[T[:, 3]] - x0)
    neg = vol6 < 0
    if neg.any():
        T[neg] = T[neg][:, [0, 2, 1, 3]]
        rep(f"  {int(neg.sum()):,} tetrahedra had negative orientation; node order fixed")
    vol = np.abs(vol6) / 6.0
    rep.check("no degenerate tetrahedra", vol.min() > 1e-6, f"smallest volume {vol.min():.2e} mm3")
    ed = np.unique(np.sort(np.vstack([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)]), 1), axis=0)
    el = np.linalg.norm(P[ed[:, 0]] - P[ed[:, 1]], axis=1)
    rep(f"  {n:,} nodes, {ne:,} tetrahedra (LV {int((lab == 1).sum()):,}, RV {int((lab == 2).sum()):,}); edge mean "
        f"{el.mean():.2f} mm (5-95% {np.percentile(el, 5):.2f}-{np.percentile(el, 95):.2f}); "
        f"volume {vol.sum() / 1000:.0f} mL of myocardium")

    rep("\n2. UVC conventions")
    for k, arr in (("uvc_longitudinal", z), ("uvc_transmural", tm), ("uvc_rotational", rot),
                   ("uvc_intraventricular", itv)):
        rep(f"  {k}: {arr.min():+.3f} to {arr.max():+.3f}")
    rep.check("every ventricular node has UVC", z.min() > -0.01 and tm.min() > -0.01 and rot.min() > -np.pi - 0.01
              and np.all(np.abs(np.abs(itv) - 1) < 1e-6), "no outside-value (-10 / -100) on the ventricles")
    inc = csr_matrix((np.ones(4 * ne), (T.ravel(), np.repeat(np.arange(ne), 4))), shape=(n, ne))
    lv_only = (inc @ (lab == 2).astype(float)) == 0
    rv_only = (inc @ (lab == 1).astype(float)) == 0
    rep.check("intraventricular -1 on LV, +1 on RV", np.all(itv[lv_only] < 0) and np.all(itv[rv_only] > 0),
              f"LV-only nodes {np.unique(itv[lv_only]).tolist()}, RV-only nodes {np.unique(itv[rv_only]).tolist()}")
    apex, base = P[z < 0.01], P[z > 0.99]
    spread = np.linalg.norm(apex - apex.mean(0), axis=1).max()
    sup = base.mean(0) - apex.mean(0)
    L = np.linalg.norm(sup)
    sup /= L
    rep.check("uvc_longitudinal 0 at the apex, 1 at the base", spread < 10 and L > 40,
              f"z < 0.01 within {spread:.1f} mm of a point; apex to base-centre {L:.0f} mm")
    mm = pv.UnstructuredGrid({pv.CellType.TETRA: T}, P)
    surf = mm.extract_surface()
    sid = np.asarray(surf.point_data["vtkOriginalPointIds"])
    surf = surf.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=True)
    nn = np.zeros((n, 3))
    nn[sid] = np.asarray(surf.point_data["Normals"])
    isb = np.zeros(n, bool)
    isb[sid] = True

    def toward_axis(sel):
        out = []
        idx = np.where(sel)[0]
        for zz in np.arange(0.2, 0.81, 0.1):
            s2 = idx[np.abs(z[idx] - zz) < 0.02]
            if len(s2) < 10:
                continue
            ring = isb & (np.abs(z - zz) < 0.02) & (itv < 0) & (tm < 0.05)
            cc = P[ring].mean(0)
            r = cc - P[s2]
            r -= np.outer(r @ sup, sup)
            r /= np.linalg.norm(r, axis=1)[:, None]
            out.append(np.einsum("ij,ij->i", nn[s2], r))
        return np.concatenate(out) if out else np.array([np.nan])

    f_endo = toward_axis(isb & (itv < 0) & (tm < 0.05))
    f_epi = toward_axis(isb & (itv < 0) & (tm > 0.95))
    rep.check("uvc_transmural 0 on the LV cavity surface, 1 outside", np.median(f_endo) > 0.5 and np.median(f_epi) < -0.5,
              f"surface normals point to the LV axis where transmural < 0.05 (median {np.median(f_endo):+.2f}) and away "
              f"where > 0.95 (median {np.median(f_epi):+.2f})")
    lv_c, rv_c = P[itv < 0].mean(0), P[itv > 0].mean(0)
    sel = isb & (np.abs(z - 0.5) < 0.03) & (itv < 0) & (tm < 0.05)
    d = P[sel] - P[sel].mean(0)
    d -= np.outer(d @ sup, sup)
    d /= np.linalg.norm(d, axis=1)[:, None]
    torv = (rv_c - lv_c) - ((rv_c - lv_c) @ sup) * sup
    torv /= np.linalg.norm(torv)
    to_rv_phi = float(np.median(rot[sel][d @ torv > 0.9]))
    lat_phi = float(np.median(np.abs(rot[sel][d @ torv < -0.9])))
    # The septum's midline: midway between the two LV-RV junctions (the lateral edges of the LV-side nodes shared by
    # LV and RV cells) at z 0.5, found as place_stimuli_5pt.py finds it for LV_sept. (Until 11 Nov 2026 this check
    # took the LV surface facing the RV centroid instead; that direction lies 0.30-0.38 rad anterior of the midline
    # in Rodero cases 01-03, and case 03's +0.63 rad failed the 0.5 rad limit with its midline at +0.25 rad.)
    jn = ~lv_only & ~rv_only & (itv < 0)
    jp = jm = np.array([])
    for half in (0.02, 0.03, 0.05, 0.08):
        js = jn & (np.abs(z - 0.5) <= half)
        jp, jm = rot[js & (rot > 0)], rot[js & (rot < 0)]
        if len(jp) >= 3 and len(jm) >= 3:
            break
    if len(jp) >= 3 and len(jm) >= 3:
        e_p, e_m = float(np.percentile(jp, 90)), float(np.percentile(jm, 10))
        sept_phi = float(np.arctan2(np.sin(e_p) + np.sin(e_m), np.cos(e_p) + np.cos(e_m)))
        sept_txt = f"septal midline (midway between the LV-RV junctions, z 0.5) {sept_phi:+.2f} rad, junctions " \
                   f"{e_p:+.2f} / {e_m:+.2f}"
    else:
        sept_phi = np.nan
        sept_txt = f"LV-RV junction nodes at z 0.5 not found on both sides of 0 ({len(jp)} +, {len(jm)} -)"
    rep.check("uvc_rotational 0 on the septum, +/-pi on the LV lateral wall", abs(sept_phi) < 0.5 and lat_phi > 2.0,
              f"{sept_txt}; LV cavity surface facing away from the RV: |{lat_phi:.2f}| rad")
    rep(f"  (LV cavity surface toward the RV centroid: {to_rv_phi:+.2f} rad; not checked, see the script)")
    fw = (itv < 0) & (np.abs(rot) > 0.6 * np.pi)
    left = P[fw].mean(0) - lv_c
    left -= (left @ sup) * sup
    left /= np.linalg.norm(left)
    ant = np.cross(sup, left)
    if ant @ (rv_c - lv_c) < 0:
        ant = -ant
    band = (itv < 0) & (z > 0.4) & (z < 0.6)
    cen = P[band].mean(0)
    gp = band & (rot > 0.3 * np.pi) & (rot < 0.7 * np.pi)
    gm = band & (rot < -0.3 * np.pi) & (rot > -0.7 * np.pi)
    op, om = (P[gp].mean(0) - cen) @ ant, (P[gm].mean(0) - cen) @ ant
    rep(f"  anterior is {'+' if op > om else '-'}uvc_rotational in this dataset (+ side {op:+.1f} mm, - side {om:+.1f} mm "
        "along the anterior direction); downstream scripts detect this themselves")
    rep(f"  long axis (apex to base) {np.round(sup, 2).tolist()}, anterior {np.round(ant, 2).tolist()}, "
        f"left {np.round(left, 2).tolist()} in the file's coordinates")

    rep("\n3. Fibres")
    nf = np.linalg.norm(fib, axis=1)
    rep.check("fibres are unit vectors", np.all(np.abs(nf - 1) < 1e-3), f"|f| {nf.min():.5f}-{nf.max():.5f}")
    fib /= nf[:, None]
    if she is not None:
        she /= np.maximum(np.linalg.norm(she, axis=1), 1e-12)[:, None]
        orth = np.abs(np.einsum("ij,ij->i", fib, she))
        rep(f"  sheets: |fibre . sheet| median {np.median(orth):.3f}, 99% {np.percentile(orth, 99):.3f} (0 = orthogonal)")
    with np.errstate(invalid="ignore", divide="ignore"):
        gt, gz = tet_grad(P, T, tm), tet_grad(P, T, z)
        et = gt / np.linalg.norm(gt, axis=1)[:, None]
        el_ = gz - np.einsum("ij,ij->i", gz, et)[:, None] * et
        el_ /= np.linalg.norm(el_, axis=1)[:, None]
    ec = np.cross(el_, et)
    fl, fc, ft = (np.einsum("ij,ij->i", fib, e) for e in (el_, ec, et))
    s = np.where(fc < 0, -1.0, 1.0)
    helix = np.degrees(np.arctan2(s * fl, s * fc))
    oow = np.degrees(np.arcsin(np.clip(np.abs(ft), 0, 1)))
    tmc, zc = tm[T].mean(1), z[T].mean(1)
    rc = np.arctan2(np.sin(rot[T]).mean(1), np.cos(rot[T]).mean(1))
    ic = np.sign(itv[T].sum(1))
    good = np.isfinite(helix) & (zc > 0.2) & (zc < 0.8) & (np.abs(itv[T].sum(1)) == 4)
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    rep("  helix angle (deg; + right-handed), uvc z 0.2-0.8:")
    rep("    region          " + "  ".join(f"tm {lo:.1f}-{min(hi, 1):.1f}" for lo, hi in zip(bins[:-1], bins[1:]))
        + "   out-of-wall")
    for rn, msk in (("LV free wall", good & (ic < 0) & (np.abs(rc) > 2.0)), ("septum", good & (ic < 0) & (np.abs(rc) < 0.6)),
                    ("RV free wall", good & (ic > 0) & (np.abs(rc) < 0.8))):
        row = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            q = msk & (tmc >= lo) & (tmc < hi)
            h2 = np.radians(2 * helix[q])
            row.append(0.5 * np.degrees(np.arctan2(np.sin(h2).mean(), np.cos(h2).mean())) if q.sum() >= 20 else np.nan)
        rep(f"    {rn:15s} " + "  ".join(f"{v:+10.0f}" for v in row) + f"   {np.median(oow[msk]):5.0f} deg")

    # the dataset's own values and precision: points and UVC copied unchanged, fibres and sheets only rescaled to
    # unit length, all in the dataset's dtype (float32 in both cohorts)
    out = pv.UnstructuredGrid({pv.CellType.TETRA: T}, np.asarray(m.points))
    for k in ("uvc_longitudinal", "uvc_transmural", "uvc_rotational", "uvc_intraventricular"):
        out.point_data[k] = np.asarray(m.point_data[keys[k]])
    out.cell_data["elemTag"] = lab
    fdt = np.asarray(m.cell_data[keys["fiber"]]).dtype
    out.cell_data["fiber"] = fib.astype(fdt)
    if she is not None:
        out.cell_data["sheet"] = she.astype(fdt)
    rep("\nSummary")
    if rep.failed:
        rep("  NOT written; failed: " + "; ".join(rep.failed))
    else:
        p = os.path.join(a.outdir, "ventricles.vtu")
        save_vtu(out, p)
        rep(f"  all checks passed; wrote {p}")
    with open(os.path.join(a.outdir, "ventricles_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep.lines) + "\n")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
