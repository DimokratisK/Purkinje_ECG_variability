#!/usr/bin/env python3
"""
make_cell_layers.py -- step 2 of the pseudo-ECG mesh pipeline: give every tetrahedron a cell type
                       (1 endocardial, 2 mid-myocardial, 3 epicardial) as a fraction of the local wall thickness.

Input   ventricles.vtu from build_ventricles.py (point uvc_*, cell elemTag 1 LV / 2 RV, fiber, sheet)
Output  ventricles_layers.vtu          the same mesh and fields plus cell data
                                         cell_type  1 endo, 2 mid, 3 epi
                                         region     1 LV free wall, 2 septum, 3 RV free wall
                                         depth      fraction of the wall thickness the type was read from (0-1)
                                       and point data septum_rv_face (1 on the septum's RV-cavity surface)
        ventricles_layers_report.txt   how the septum was found, volume of each type per region, layer thickness in mm
        ventricles_layers.png          short-axis and long-axis cuts coloured by cell type

Rules
  free walls (LV and RV)  depth = d_endo / (d_endo + d_epi), the distances from the tet to its chamber's endocardial
                          and epicardial surfaces (0 at the endocardium, 1 at the epicardium).
                          endo if depth < F_ENDO, mid if depth < F_ENDO + F_MID, epi otherwise.
                          Default 0.3 / 0.3 / 0.4 = the 3:3:4 split of the wall thickness used by Pueyo et al. 2010
                          (as listed by Bukhari et al. 2023, Front Physiol 14:1060919, with Gima & Rudy 2002 4:2:4
                          and Bueno-Orovio et al. 2008 5:3:2; Bukhari et al. simulate splits from 1:3:6 to 5:3:2,
                          3:3:4 being their case C334).
                          The split is defined on thickness, so the depth is a distance ratio: the datasets'
                          uvc_transmural is a Laplace solution and in the curved LV wall its 0.3 and 0.6 level sets sit
                          nearer the endocardium than 30% and 60% of the thickness (the report gives the agreement).
  septum                  The septum has no epicardium: both of its surfaces are endocardium and M cells lie in its
                          deep layers (Antzelevitch 2008, Cardiol J 15:100-121: "M cells are also present in the deep
                          cell layers of endocardial structures, including papillary muscles, trabeculae and the
                          interventricular septum"). The datasets' uvc_transmural runs from the LV cavity (0) to the
                          septum's RV-cavity surface (1) (Bayer et al. 2018 UVC), so read directly it would make the RV
                          side of the septum epicardial. Here depth = 2 min(d_lv, d_rv) / (d_lv + d_rv) (0 at either
                          surface, 1 in the core), endo if depth < F_ENDO / (F_ENDO + F_MID) (default 0.5), mid
                          otherwise, no epi.
  septum membership       LV-labelled tets nearer the septum's RV-cavity surface than the LV epicardium. That surface
                          is found by ray casting: from each LV-only surface node with uvc_transmural = 1, a ray along
                          the outward normal meets the ventricles again (it looks into the RV cavity) or escapes
                          (epicardium); the labels are then smoothed over surface neighbours.

Usage
  python make_cell_layers.py --in output/healthy_01/ventricles.vtu --outdir output/healthy_01
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
import vtk
from scipy.sparse import coo_matrix, csr_matrix

F_ENDO, F_MID = 0.30, 0.30
RAY_MM = 120.0
NAMES = {1: "endo", 2: "mid", 3: "epi"}
REGIONS = {1: "LV free wall", 2: "septum", 3: "RV free wall"}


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


def boundary(P, T):
    """Boundary triangles (outward winding), their owner tet, and unit area-weighted outward node normals."""
    fl = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    opp = np.concatenate([T[:, 3], T[:, 2], T[:, 1], T[:, 0]])
    own = np.tile(np.arange(len(T)), 4)
    _, inv, cnt = np.unique(np.sort(fl, axis=1), axis=0, return_inverse=True, return_counts=True)
    bm = cnt[inv.reshape(-1)] == 1
    BF, BX, BO = fl[bm].copy(), opp[bm], own[bm]
    A, B, C = P[BF[:, 0]], P[BF[:, 1]], P[BF[:, 2]]
    fn = np.cross(B - A, C - A)
    flip = np.einsum("ij,ij->i", fn, P[BX] - A) > 0
    fn[flip] *= -1
    BF[flip] = BF[flip][:, [0, 2, 1]]
    nn = np.zeros((len(P), 3))
    for k in range(3):
        np.add.at(nn, BF[:, k], fn)
    isb = np.linalg.norm(nn, axis=1) > 0
    nn[isb] /= np.linalg.norm(nn[isb], axis=1)[:, None]
    return BF, BO, nn, isb


def surface(P, faces):
    return pv.PolyData(P, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())


def ray_hits(P, BF, nodes, nn, length):
    """True where a ray from the node along its outward normal meets the boundary surface again."""
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(surface(P, BF))
    loc.BuildLocator()
    hit = np.zeros(len(nodes), bool)
    t, x, pc = vtk.reference(0.0), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    sub, cid, cell = vtk.reference(0), vtk.reference(0), vtk.vtkGenericCell()
    for i, k in enumerate(nodes):
        o = P[k] + 0.05 * nn[k]
        e = P[k] + length * nn[k]
        hit[i] = loc.IntersectWithLine(o.tolist(), e.tolist(), 1e-6, t, x, pc, sub, cid, cell) != 0
    return hit


def distance_to(P, faces):
    """Distance from every node to the triangle surface (exact point-to-triangle, not to the nearest node)."""
    cloud = pv.PolyData(P)
    return np.abs(np.asarray(cloud.compute_implicit_distance(surface(P, faces))["implicit_distance"], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--in", dest="inp", default="ventricles.vtu")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--endo", type=float, default=F_ENDO, help="free-wall endocardial fraction of the wall thickness")
    ap.add_argument("--mid", type=float, default=F_MID, help="free-wall mid-myocardial fraction of the wall thickness")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    if not (0 < a.endo and 0 < a.mid and a.endo + a.mid < 1):
        sys.exit("--endo and --mid must be positive and sum to less than 1")
    os.makedirs(a.outdir, exist_ok=True)
    rep = Report()
    cut = a.endo / (a.endo + a.mid)
    rep(f"make_cell_layers.py | input {a.inp} | free walls endo:mid:epi = {a.endo:.2f}:{a.mid:.2f}:"
        f"{1 - a.endo - a.mid:.2f} of the wall thickness | septum: endo for the outer {cut:.2f} of each half, "
        "mid in the core, no epi")

    m = pv.read(a.inp)
    P = np.asarray(m.points, float)
    T = np.asarray(m.cells).reshape(-1, 5)[:, 1:].astype(np.int64)
    n, ne = len(P), len(T)
    z = np.asarray(m.point_data["uvc_longitudinal"], float)
    tm = np.asarray(m.point_data["uvc_transmural"], float)
    itv = np.asarray(m.point_data["uvc_intraventricular"], float)
    lab = np.asarray(m.cell_data["elemTag"]).astype(int)
    x0 = P[T[:, 0]]
    vol = np.abs(np.einsum("ij,ij->i", np.cross(P[T[:, 1]] - x0, P[T[:, 2]] - x0), P[T[:, 3]] - x0)) / 6.0
    inc = csr_matrix((np.ones(4 * ne), (T.ravel(), np.repeat(np.arange(ne), 4))), shape=(n, ne))
    has_lv = (inc @ (lab == 1).astype(float)) > 0
    has_rv = (inc @ (lab == 2).astype(float)) > 0
    only_lv = has_lv & ~has_rv
    BF, BO, nn, isb = boundary(P, T)
    flab = lab[BO]

    # ------------------------------------------------------------------ 1. septum's RV-cavity surface
    rep("\n1. Septum: the LV-labelled surface with uvc_transmural = 1 that faces the RV cavity")
    zero = tm <= 1e-6
    one = tm >= 1 - 1e-6
    if zero.sum() < 100 or one.sum() < 100:
        zero, one = tm < 0.01, tm > 0.99
        rep("  uvc_transmural is not exactly 0 / 1 on the boundaries; using < 0.01 / > 0.99")
    S1 = np.where(isb & only_lv & one)[0]
    hit = ray_hits(P, BF, S1, nn, RAY_MM)
    rep(f"  {len(S1):,} LV-only surface nodes at uvc_transmural = 1; a ray along the outward normal meets the "
        f"ventricles again within {RAY_MM:g} mm for {int(hit.sum()):,} of them")
    e = np.vstack([BF[:, [0, 1]], BF[:, [1, 2]], BF[:, [2, 0]]])
    pos = -np.ones(n, np.int64)
    pos[S1] = np.arange(len(S1))
    e = e[(pos[e[:, 0]] >= 0) & (pos[e[:, 1]] >= 0)]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[pos[e[:, 0]], pos[e[:, 1]]], np.r_[pos[e[:, 1]], pos[e[:, 0]]])),
                   shape=(len(S1), len(S1))).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel() + 1
    lab_sf = hit.astype(float)
    for _ in range(5):          # majority of the node and its surface neighbours
        lab_sf = ((A @ lab_sf + lab_sf) / deg > 0.5).astype(float)
    sf = lab_sf > 0.5
    rep(f"  after smoothing: {int(sf.sum()):,} nodes on the septum's RV face, {int((~sf).sum()):,} on the epicardium "
        f"({int((sf != hit).sum())} relabelled)")
    node_sf = np.zeros(n, np.int8)       # +1 septal face, -1 LV epicardium, 0 neither
    node_sf[S1[sf]], node_sf[S1[~sf]] = 1, -1
    lv_c, rv_c = P[itv < 0].mean(0), P[itv > 0].mean(0)
    sup = P[z > 0.99].mean(0) - P[z < 0.01].mean(0)
    sup /= np.linalg.norm(sup)
    torv = (rv_c - lv_c) - ((rv_c - lv_c) @ sup) * sup
    torv /= np.linalg.norm(torv)
    side = (P[S1] - lv_c) @ torv
    rep.check("septal face lies on the RV side of the LV", sf.any() and np.median(side[sf]) > 0
              and np.median(side[sf]) > np.median(side[~sf]),
              f"median {np.median(side[sf]) if sf.any() else np.nan:+.1f} mm toward the RV "
              f"(epicardium {np.median(side[~sf]):+.1f} mm)")
    zr = z[S1[sf]] if sf.any() else np.array([np.nan])
    rep.check("septal face spans the long axis", np.percentile(zr, 5) < 0.3 and np.percentile(zr, 95) > 0.8,
              f"uvc_longitudinal 5-95% {np.percentile(zr, 5):.2f}-{np.percentile(zr, 95):.2f}")
    if rep.failed:
        finish(rep, a, None)

    # surfaces: endocardium and outer surface of each chamber, the septum's RV face (faces of LV-only nodes and
    # LV-RV junction nodes are split by the vote of their labelled nodes)
    all0, all1 = zero[BF].all(1), one[BF].all(1)
    vote = node_sf[BF].astype(int).sum(1)
    faces = {"LV endocardium": BF[(flab == 1) & all0],
             "LV epicardium": BF[(flab == 1) & all1 & (vote < 0)],
             "septum RV face": BF[(flab == 1) & all1 & (vote > 0)],
             "RV endocardium": BF[(flab == 2) & all0],
             "RV epicardium": BF[(flab == 2) & all1]}
    dist = {}
    for k, f in faces.items():
        dist[k] = distance_to(P, f)
        rep(f"  {k:15s}: {len(f):7,} triangles, {0.5 * np.linalg.norm(np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]), axis=1).sum() / 100:6.1f} cm2")
    dc = {k: v[T].mean(1) for k, v in dist.items()}       # per tet (mean of its nodes)

    # ------------------------------------------------------------------ 2. regions
    rep("\n2. Regions")
    region = np.where(lab == 2, 3, 1).astype(np.int32)
    region[(lab == 1) & (dc["septum RV face"] < dc["LV epicardium"])] = 2
    for r, nm in REGIONS.items():
        rep(f"  {nm:13s}: {int((region == r).sum()):9,} tets, {vol[region == r].sum() / 1000:6.1f} mL")

    # ------------------------------------------------------------------ 3. depth and cell types
    rep("\n3. Cell types")
    depth = np.zeros(ne)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = region == 1
        depth[s] = dc["LV endocardium"][s] / (dc["LV endocardium"][s] + dc["LV epicardium"][s])
        s = region == 3
        depth[s] = dc["RV endocardium"][s] / (dc["RV endocardium"][s] + dc["RV epicardium"][s])
        s = region == 2
        dl, dr = dc["LV endocardium"][s], dc["septum RV face"][s]
        depth[s] = 2 * np.minimum(dl, dr) / (dl + dr)
    depth = np.nan_to_num(np.clip(depth, 0, 1))
    sp = region == 2
    ct = np.full(ne, 3, np.int32)
    ct[~sp & (depth < a.endo + a.mid)] = 2
    ct[~sp & (depth < a.endo)] = 1
    ct[sp] = np.where(depth[sp] < cut, 1, 2)
    rep("  volume fraction      endo    mid    epi   (tets)")
    for r, nm in list(REGIONS.items()) + [(0, "all")]:
        s = np.ones(ne, bool) if r == 0 else region == r
        fr = [vol[s & (ct == k)].sum() / vol[s].sum() for k in (1, 2, 3)]
        rep(f"  {nm:13s}      {fr[0]:5.2f}  {fr[1]:5.2f}  {fr[2]:5.2f}   ({int(s.sum()):,})")
    zc = z[T].mean(1)
    mid_z = (zc > 0.3) & (zc < 0.7)
    rep("  wall thickness (mm, endocardium to outer surface through the tet; uvc z 0.3-0.7, median) and the "
        "thickness each type takes:")
    pairs = {1: ("LV endocardium", "LV epicardium"), 2: ("LV endocardium", "septum RV face"),
             3: ("RV endocardium", "RV epicardium")}
    thick = {}
    for r, nm in REGIONS.items():
        s = mid_z & (region == r)
        th = thick[r] = np.median(dc[pairs[r][0]][s] + dc[pairs[r][1]][s])
        lim = [a.endo, a.endo + a.mid] if r != 2 else [cut / 2, 1 - cut / 2]
        parts = (f"endo {lim[0] * th:4.1f}  mid {(lim[1] - lim[0]) * th:4.1f}  epi {(1 - lim[1]) * th:4.1f}"
                 if r != 2 else f"endo {lim[0] * th:4.1f} (LV side) + {lim[0] * th:4.1f} (RV side)  "
                                f"mid {(lim[1] - lim[0]) * th:4.1f}")
        rep(f"    {nm:13s} wall {th:4.1f}  |  {parts}")
    # agreement with thresholds read straight from uvc_transmural
    rho = tm[T].mean(1)
    ct_rho = np.where(rho < a.endo, 1, np.where(rho < a.endo + a.mid, 2, 3))
    for r in (1, 3):
        s = region == r
        rep(f"  {REGIONS[r]}: same type as uvc_transmural thresholds {a.endo:.1f} / {a.endo + a.mid:.1f} in "
            f"{100 * np.mean(ct[s] == ct_rho[s]):.0f}% of tets (Laplace volume split "
            + " ".join(f"{vol[s & (ct_rho == k)].sum() / vol[s].sum():.2f}" for k in (1, 2, 3)) + ")")
    rep.check("LV and RV free walls contain all three types",
              all(((region == r) & (ct == k)).sum() > 0 for r in (1, 3) for k in (1, 2, 3)), "")
    rep.check("septum has endo and mid, no epi", ((sp & (ct == 3)).sum() == 0) and ((sp & (ct == 1)).sum() > 0)
              and ((sp & (ct == 2)).sum() > 0), "")
    rep.check("wall thickness in the adult range (LV and septum 6-14 mm, RV 2-6 mm)",
              6 <= thick[1] <= 14 and 6 <= thick[2] <= 14 and 2 <= thick[3] <= 6,
              f"LV free wall {thick[1]:.1f}, septum {thick[2]:.1f}, RV free wall {thick[3]:.1f} mm; the distances that "
              "define depth measure the real wall")

    out = m.copy()
    out.cell_data["cell_type"] = ct
    out.cell_data["region"] = region
    out.cell_data["depth"] = depth.astype(np.float32)
    out.point_data["septum_rv_face"] = (node_sf == 1).astype(np.int32)
    finish(rep, a, (out, P, z, sup, torv))


def finish(rep, a, payload):
    rep("\nSummary")
    if rep.failed or payload is None:
        rep("  NOT written; failed: " + "; ".join(rep.failed))
    else:
        out, P, z, sup, torv = payload
        p = os.path.join(a.outdir, "ventricles_layers.vtu")
        save_vtu(out, p)
        rep(f"  all checks passed; wrote {p}")
        if not a.no_png:
            png = os.path.join(a.outdir, "ventricles_layers.png")
            draw(out, P, z, sup, torv, png)
            rep(f"  wrote {png}")
    with open(os.path.join(a.outdir, "ventricles_layers_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep.lines) + "\n")
    sys.exit(1 if rep.failed else 0)


def draw(mesh, P, z, sup, torv, path):
    pv.OFF_SCREEN = True
    cmap = ["#3b6fb6", "#f2efe6", "#c8463c"]
    lv_axis = {zz: P[(np.abs(z - zz) < 0.01)].mean(0) for zz in (0.25, 0.5, 0.75)}
    ant = np.cross(sup, torv)
    pl = pv.Plotter(off_screen=True, shape=(1, 4), window_size=(2400, 700), border=False)
    for i, zz in enumerate((0.25, 0.5, 0.75)):
        pl.subplot(0, i)
        sl = mesh.slice(normal=sup, origin=lv_axis[zz])
        pl.add_mesh(sl, scalars="cell_type", cmap=cmap, clim=(0.5, 3.5), show_scalar_bar=False)
        c = lv_axis[zz]
        pl.camera.position = (c + 200 * sup).tolist()
        pl.camera.focal_point = c.tolist()
        pl.camera.up = ant.tolist()
        pl.camera.parallel_projection = True
        pl.reset_camera()
        pl.add_text(f"short axis at uvc z {zz}\nseen from the base, RV right", font_size=11)
    pl.subplot(0, 3)
    c = lv_axis[0.5]
    sl = mesh.slice(normal=ant, origin=c)
    pl.add_mesh(sl, scalars="cell_type", cmap=cmap, clim=(0.5, 3.5), show_scalar_bar=False)
    pl.camera.position = (c - 200 * ant).tolist()
    pl.camera.focal_point = c.tolist()
    pl.camera.up = sup.tolist()
    pl.camera.parallel_projection = True
    pl.reset_camera()
    pl.add_text("long axis through both cavities, base up, RV right\nblue endo, white mid, red epi", font_size=11)
    pl.screenshot(path)


if __name__ == "__main__":
    main()
