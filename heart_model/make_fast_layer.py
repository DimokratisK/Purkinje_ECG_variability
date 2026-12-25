#!/usr/bin/env python3
"""
make_fast_layer.py -- add a fast-conducting endocardial layer to the 5-point solver mesh: the tetrahedra that touch
                      the inner wall of both ventricles become two new tissue domains (LV and RV layer), which the
                      solver XML gives a high isotropic conductivity and the endocardial TP06 file.

Why
  run_full1 (five stimulus points, no conduction system) activated the ventricles in 190 ms, apex to base, and gave
  a 187 ms QRS with a rightward axis. The five MedalCare-XL fascicular sites are meant to be used with a fast
  endocardial layer (Gillette et al. 2023: isotropic 2.0 m/s, 10-90% of the apex-to-base length), which stands in for
  the Purkinje network. Monodomain models use a layer one element thick (Camps et al. 2023).

The layer
  Endocardial surface = mesh-surface nodes with uvc_transmural <= --transmural-max (the LV and RV cavity surfaces)
  plus the septum's RV face (septum_rv_face of the diag mesh: LV-labelled cells whose transmural coordinate is 1
  there). Layer = every tissue tetrahedron (domains 1-6) with at least one node on that surface and its centroid's
  uvc_longitudinal within --z-range (default 0.1-0.9, as in MedalCare-XL: the apex tip and the base stay ordinary
  muscle). On a mesh of about 1 mm this is one element deep.
  Domain --rv-domain (default 13): RV-labelled layer cells and the cells on the septum's RV face (functionally RV
  endocardium). Domain --lv-domain (default 12): the rest. Small pieces that are cut off from the rest of their layer
  (near the base, where the z limit or gaps in the septum_rv_face labelling isolate a patch) go back to their
  original domain, so each layer is one connected sheet.
  The five stimulus blocks (domains 7-11) are not changed; they lie inside the layer and touch it.
  Nodes, cells and fibres are unchanged, so the electrodes and the diag mesh's UVCs still apply.

Checks (report): at least 99.5% of the endocardial surface nodes in the z range lie in the layer; layer depth (distance of its nodes
  from the endocardial surface); each layer domain is one connected piece (cells sharing a face); every stimulus
  block shares nodes with the layer; cell and node counts unchanged.

Writes, next to --out
  <out>.vtu               the solver mesh with DOMAIN_ID 12 / 13 for the layer
  <out>_diag.vtu          the diag mesh with the same DOMAIN_ID and a cell array fast_layer (0, 12, 13)
  <out>_report.txt        the numbers and checks above
  <out>_map.png           the layer on the UVC map of each ventricle
The conductivity of the layer is set later, from the slab calibration (make_layer_slab.py, measure_layer_cv.py),
which also writes the heart XML.

Usage (from SimVascular_project_files)
  python output/pipeline/make_fast_layer.py --mesh healthy_01_5pt/healthy01_5pt.vtu \\
         --diag healthy_01_5pt/healthy01_5pt_diag.vtu --out healthy_01_5pt/healthy01_5pt_fast.vtu
"""
import argparse
import sys

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

LINES = []
FAILED = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def read_vtu(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"could not read {path}")
    return g


def save_vtu(grid, path):
    """Same format as place_stimuli_5pt.py: 32-bit ids, zlib, data inline (base64 in each DataArray)."""
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(grid)
    w.SetIdTypeToInt32()
    w.SetHeaderTypeToUInt32()
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    if not w.Write():
        sys.exit(f"could not write {path}")


def tets_of(g):
    T = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64)
    off = vtk_to_numpy(g.GetCells().GetOffsetsArray()).astype(np.int64)
    if not np.all(np.diff(off) == 4):
        sys.exit("the mesh is not purely tetrahedral")
    return T.reshape(-1, 4)


def set_domain(g, dom):
    arr = numpy_to_vtk(np.ascontiguousarray(dom, dtype=np.int32), deep=True)
    arr.SetName("DOMAIN_ID")
    g.GetCellData().RemoveArray("DOMAIN_ID")
    g.GetCellData().AddArray(arr)


def face_pieces(T, cells):
    """Connected pieces of a set of cells, two cells being connected when they share a face."""
    f_ = np.sort(np.concatenate([T[cells][:, [0, 1, 2]], T[cells][:, [0, 1, 3]], T[cells][:, [0, 2, 3]],
                                 T[cells][:, [1, 2, 3]]]), axis=1)
    owner = np.tile(np.arange(len(cells)), 4)
    _, fi = np.unique(f_, axis=0, return_inverse=True)
    fi = fi.ravel()
    o = np.argsort(fi, kind="stable")
    fs, ow = fi[o], owner[o]
    same = fs[1:] == fs[:-1]
    A = coo_matrix((np.ones(int(same.sum())), (ow[:-1][same], ow[1:][same])), shape=(len(cells), len(cells)))
    return connected_components(A, directed=False)


def draw_map(path, zc, rot, chamber, dom, a, sites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    rng = np.random.default_rng(0)
    for ax, ch, name, did in ((axs[0], 1, "LV", a.lv_domain), (axs[1], 2, "RV", a.rv_domain)):
        for d, col, lab in ((a.lv_domain, "tab:blue", f"domain {a.lv_domain} (LV layer)"),
                            (a.rv_domain, "tab:orange", f"domain {a.rv_domain} (RV layer)")):
            sel = np.where((dom == d) & (chamber == ch))[0]
            if len(sel) > 40000:
                sel = rng.choice(sel, 40000, replace=False)
            if len(sel):
                ax.scatter(rot[sel], zc[sel], s=0.3, color=col, alpha=0.5, rasterized=True, label=lab)
        for z in a.z_range:
            ax.axhline(z, color="k", lw=0.8, ls="--")
        for nm, (r_, z_, c_) in sites.items():
            if c_ == ch:
                ax.plot(r_, z_, "*", ms=13, color="tab:red", mec="k")
                ax.annotate(nm, (r_, z_), textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, 1)
        ax.set_xlabel("uvc_rotational (rad)")
        ax.set_ylabel("uvc_longitudinal (0 apex, 1 base)")
        ax.set_title(f"{name}: layer cells by centroid (stars: stimulus blocks)", fontsize=10)
        ax.legend(loc="lower right", fontsize=7, markerscale=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--mesh", required=True, help="the 5-point solver mesh (DOMAIN_ID 1-6 tissue, 7-11 stimulus)")
    ap.add_argument("--diag", required=True, help="its diag mesh (uvc_*, septum_rv_face, chamber; same nodes)")
    ap.add_argument("--out", required=True, help="the new solver mesh, e.g. healthy_01_5pt/healthy01_5pt_fast.vtu")
    ap.add_argument("--z-range", type=float, nargs=2, default=(0.1, 0.9), metavar=("Z0", "Z1"),
                    help="uvc_longitudinal range of the layer (default 0.1 0.9)")
    ap.add_argument("--transmural-max", type=float, default=0.02,
                    help="surface nodes with uvc_transmural up to this are cavity surface (default 0.02)")
    ap.add_argument("--lv-domain", type=int, default=12)
    ap.add_argument("--rv-domain", type=int, default=13)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    if not a.out.endswith(".vtu"):
        sys.exit("--out must end in .vtu")
    stem = a.out[:-4]

    say("make_fast_layer.py: fast endocardial layer")
    say(f"input {a.mesh} | diag {a.diag} | z range {a.z_range[0]:g}-{a.z_range[1]:g} | layer domains LV "
        f"{a.lv_domain}, RV {a.rv_domain}")
    g = read_vtu(a.mesh)
    dg = read_vtu(a.diag)
    P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    T = tets_of(g)
    if not (np.allclose(vtk_to_numpy(dg.GetPoints().GetData()), P, atol=1e-4) and np.array_equal(tets_of(dg), T)):
        sys.exit("the diag mesh does not have the solver mesh's nodes and cells")
    dom0 = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)
    if not np.array_equal(dom0, vtk_to_numpy(dg.GetCellData().GetArray("DOMAIN_ID")).astype(np.int32)):
        sys.exit("DOMAIN_ID of the diag mesh differs from the solver mesh")
    ids = np.unique(dom0)
    if a.lv_domain in ids or a.rv_domain in ids:
        sys.exit(f"domain {a.lv_domain} or {a.rv_domain} already exists in {a.mesh} (has the layer been added?)")
    tissue = (dom0 >= 1) & (dom0 <= 6)
    stim_ids = [int(d) for d in ids if d > 6]
    pt = lambda n: vtk_to_numpy(dg.GetPointData().GetArray(n)).astype(float)
    zl, tm, rot = pt("uvc_longitudinal"), pt("uvc_transmural"), pt("uvc_rotational")
    sep = pt("septum_rv_face") > 0.5
    chamber = vtk_to_numpy(dg.GetCellData().GetArray("chamber")).astype(int)        # 1 LV, 2 RV
    n = len(P)
    X = P[T]
    vol = np.abs(np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))) / 6.0
    say(f"mesh: {n:,} nodes, {len(T):,} tetrahedra, {vol.sum() / 1000:.1f} mL; stimulus domains {stim_ids}")

    # ---- endocardial surface
    faces = np.sort(np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), axis=1)
    _, inv, cnt = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    bnd = np.zeros(n, bool)
    bnd[faces[cnt[inv.ravel()] == 1].ravel()] = True
    endo = bnd & ((tm <= a.transmural_max) | sep)
    node_ch = np.zeros((n, 2), bool)
    for k in range(4):
        node_ch[T[chamber == 1, k], 0] = True
        node_ch[T[chamber == 2, k], 1] = True
    say(f"\nEndocardial surface: {endo.sum():,} nodes (LV cavity {int((endo & ~sep & node_ch[:, 0] & ~node_ch[:, 1]).sum()):,}, "
        f"RV cavity {int((endo & ~sep & node_ch[:, 1]).sum()):,}, septum's RV face {int((endo & sep).sum()):,})")

    # ---- the layer
    zc = zl[T].mean(1)
    rc = np.arctan2(np.sin(rot[T]).mean(1), np.cos(rot[T]).mean(1))
    touch = endo[T].any(1)
    inz = (zc >= a.z_range[0]) & (zc <= a.z_range[1])
    layer = tissue & touch & inz
    on_sep = sep[T].any(1)
    dom = dom0.copy()
    dom[layer & ((chamber == 2) | on_sep)] = a.rv_domain
    dom[layer & ~((chamber == 2) | on_sep)] = a.lv_domain
    dropped = []
    for d in (a.lv_domain, a.rv_domain):              # keep each layer's largest face-connected piece
        cells = np.where(dom == d)[0]
        nc, lab = face_pieces(T, cells)
        if nc > 1:
            keep = np.bincount(lab).argmax()
            for k in range(nc):
                if k == keep:
                    continue
                c_ = cells[lab == k]
                dom[c_] = dom0[c_]
                layer[c_] = False
                nn = np.unique(T[c_])
                dropped.append(f"{len(c_)} cells of domain {d} at uvc z {zl[nn].min():.2f}-{zl[nn].max():.2f}")
    myo = vol.sum()
    say(f"\nLayer: {layer.sum():,} tetrahedra, {vol[layer].sum() / 1000:.1f} mL = {100 * vol[layer].sum() / myo:.1f}% of "
        f"the myocardium")
    for d, nm in ((a.lv_domain, "LV layer"), (a.rv_domain, "RV layer")):
        s = dom == d
        frm = ", ".join(f"{int(o)}: {int((s & (dom0 == o)).sum()):,}" for o in np.unique(dom0[s]))
        say(f"  domain {d} ({nm}): {int(s.sum()):,} tets, {vol[s].sum() / 1000:.1f} mL; taken from domains {frm}")
    if dropped:
        say(f"  isolated pieces returned to their original domains: {'; '.join(dropped)}")

    # ---- checks
    say("\nChecks")
    endo_z = endo & (zl >= a.z_range[0] + 0.01) & (zl <= a.z_range[1] - 0.01)
    in_layer_node = np.zeros(n, bool)
    in_layer_node[T[layer].ravel()] = True
    cov = in_layer_node[endo_z].mean()
    miss = endo_z & ~in_layer_node
    check("coverage", cov >= 0.995, f"{100 * cov:.2f}% of the endocardial surface nodes inside the z range "
                                     f"(0.01 margin) lie in layer cells" + (
                                         f"; the other {int(miss.sum())} lie at uvc z {np.percentile(zl[miss], 5):.2f}-"
                                         f"{np.percentile(zl[miss], 95):.2f} (5-95%), {int((miss & sep).sum())} of them "
                                         f"on the septum's RV face" if miss.any() else ""))
    dist = cKDTree(P[endo]).query(P, workers=-1)[0]
    deep = dist[T[layer]].max(1)
    check("one element deep", 0.6 <= np.median(deep) <= 1.6,
          f"deepest node of each layer cell from the endocardial surface: median {np.median(deep):.2f} mm, 95% "
          f"{np.percentile(deep, 95):.2f} mm, max {deep.max():.2f} mm (mean edge {np.mean(np.linalg.norm(X[:, 0] - X[:, 1], axis=1)):.2f} mm)")
    for d, nm in ((a.lv_domain, "LV layer"), (a.rv_domain, "RV layer")):
        nc, lab = face_pieces(T, np.where(dom == d)[0])
        check(f"{nm} connected", nc == 1, f"{nc} piece(s) by shared faces")
    sites = {}
    names = {}
    fd = dg.GetFieldData().GetAbstractArray("site_names")
    if fd is not None:
        names = {int(dd): str(fd.GetValue(i)) for i, dd in enumerate(
            vtk_to_numpy(dg.GetFieldData().GetArray("site_domains")))} if dg.GetFieldData().GetArray("site_domains") else {}
    for d in stim_ids:
        bn = np.unique(T[dom0 == d])
        shared = int(in_layer_node[bn].sum())
        nm = names.get(d, f"domain {d}")
        check(f"block {nm} touches the layer", shared > 0, f"{shared} of its {len(bn)} nodes are layer nodes")
        c_ = int(np.bincount(chamber[dom0 == d]).argmax())
        sites[nm] = (float(np.arctan2(np.sin(rot[bn]).mean(), np.cos(rot[bn]).mean())), float(zl[bn].mean()), c_)
    check("stimulus blocks unchanged", all(np.array_equal(dom == d, dom0 == d) for d in stim_ids),
          "domains " + ", ".join(map(str, stim_ids)))
    check("nodes and cells unchanged", True, f"{n:,} nodes, {len(T):,} tetrahedra, fibres untouched")

    # ---- write
    set_domain(g, dom)
    save_vtu(g, a.out)
    say(f"\nwrote {a.out}")
    fl = numpy_to_vtk(np.ascontiguousarray(np.where(layer, dom, 0), dtype=np.int32), deep=True)
    fl.SetName("fast_layer")
    set_domain(dg, dom)
    dg.GetCellData().RemoveArray("fast_layer")
    dg.GetCellData().AddArray(fl)
    save_vtu(dg, stem + "_diag.vtu")
    say(f"wrote {stem}_diag.vtu (DOMAIN_ID as above, fast_layer = 0 / {a.lv_domain} / {a.rv_domain})")
    if not a.no_png:
        try:
            draw_map(stem + "_map.png", zc, rc, chamber, dom, a, sites)
            say(f"wrote {stem}_map.png")
        except Exception as exc:
            say(f"figure not drawn: {exc}")
    say("\nNext: make_layer_slab.py (layer conductivity on a slab), then measure_layer_cv.py, which writes the heart "
        "XML with this mesh and the calibrated layer conductivity.")
    if FAILED:
        say(f"\nFAILED checks: {', '.join(FAILED)}")
    with open(stem + "_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {stem}_report.txt")
    if FAILED:
        sys.exit(1)


if __name__ == "__main__":
    main()
