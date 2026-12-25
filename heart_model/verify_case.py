#!/usr/bin/env python3
"""
verify_case.py -- independent check of the files made for one case, against the dataset itself.

It shares no code with build_ventricles.py, make_cell_layers.py, place_stimuli_5pt.py or make_standard_electrodes.py:
meshes are read with vtk's own readers, nodes are matched by exact coordinates, the mesh surface comes from
vtkDataSetSurfaceFilter, the septum's RV face from ray casting with vtkOBBTree, the stimulus blocks are found again from
DOMAIN_ID with a node union-find, and the anterior direction from the atria and great vessels of the four-chamber mesh.
Every section is optional except the first two inputs; give what you have.

Inputs
  --source NN.vtk                 the dataset's four-chamber mesh (Rodero et al. 2021, Zenodo 4590294)
  --ventricles ventricles.vtu     from build_ventricles.py
  --layers ventricles_layers.vtu  from make_cell_layers.py
  --solver-mesh NAME.vtu          from place_stimuli_5pt.py (DOMAIN_ID, FIB_DIR)
  --sites NAME_sites.csv          from place_stimuli_5pt.py (site names per stimulus domain)
  --xml solver_NAME.xml           the solver input
  --electrodes DIR                folder with x_coords.dat, y_coords.dat, z_coords.dat (RA, LA, LL, RL, V1-V6)
  --report verify_report.txt
Checks
  A  extraction: every LV/RV tet and node of the dataset is in ventricles.vtu and nothing else; UVC bit-identical;
     fibres and sheets the dataset's (rescaled only); tet orientation; connectivity and surface defects reported
  B  layers: same mesh as ventricles.vtu; cell types 1-3; the septum has no epicardial cells
  C  solver mesh: same mesh; FIB_DIR = the dataset fibres; tissue DOMAIN_ID = chamber x cell type; each stimulus
     domain one connected block under its own cavity surface, ~8 mm3 stimulated, inside its MedalCare-XL range
  D  solver XML: parses as XML (svMultiPhysics rejects '--' in comments), mesh paths, the domain list matches the mesh,
     the TP06 file of each tissue domain matches its cell type, stimulus times LV 1.0 / RV 6.0 ms, one conductivity
  E  electrodes: the frame is LPS from the anatomy (atria, veins, great vessels); limb-lead axes; chest-lead order,
     levels and distances
Exit status 1 if any check fails.

Usage
  python verify_case.py --source 01.vtk --ventricles ventricles.vtu --layers ventricles_layers.vtu \\
         --solver-mesh healthy01_5pt.vtu --sites healthy01_5pt_sites.csv --xml solver_healthy01_5pt.xml \\
         --electrodes electrodes_standard --report verify_report.txt
"""
import argparse
import csv
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

PI = np.pi
# MedalCare-XL (Gillette et al. 2023, Table 1), angles as anterior = +
MEDALCARE = {"LV_sept": ((-1.5, 1.5), (0.3, 0.7)), "LV_ant": ((1.0, PI), (0.2, 0.8)),
             "LV_post": ((-PI, -1.0), (0.2, 0.7)), "RV_mod": ((0.0, 1.0), (0.1, 0.6)),
             "RV_sept": ((-1.5, 1.5), (0.2, 0.4))}
UVC_SRC = {"uvc_longitudinal": "Z.dat", "uvc_transmural": "RHO.dat", "uvc_rotational": "PHI.dat",
           "uvc_intraventricular": "V.dat"}
LAYER_FILE = {1: "endocardium", 2: "midmyocardium", 3: "epicardium"}


class Rep:
    def __init__(self):
        self.lines, self.fails, self.n = [], [], 0

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)

    def check(self, name, ok, detail="", warn_only=False):
        self.n += 1
        ok = bool(ok)
        if not ok and not warn_only:
            self.fails.append(name)
        self(f"  [{'PASS' if ok else ('WARN' if warn_only else 'FAIL')}] {name}" + (f": {detail}" if detail else ""))


def read_ug(path):
    if path.lower().endswith(".vtk"):
        r = vtk.vtkUnstructuredGridReader()
        r.ReadAllScalarsOn()
        r.ReadAllVectorsOn()
        r.ReadAllFieldsOn()
        r.ReadAllNormalsOn()
        r.ReadAllTensorsOn()
    else:
        r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfCells() == 0:
        sys.exit(f"could not read {path}")
    Praw = vtk_to_numpy(g.GetPoints().GetData())
    conn = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64)
    off = vtk_to_numpy(g.GetCells().GetOffsetsArray()).astype(np.int64)
    types = np.array([g.GetCellType(i) for i in range(0, g.GetNumberOfCells(), max(1, g.GetNumberOfCells() // 2000))])
    if not (np.all(np.diff(off) == 4) and np.all(types == 10)):
        sys.exit(f"{path}: not a pure linear-tetrahedron mesh")
    cd = {g.GetCellData().GetArrayName(i): vtk_to_numpy(g.GetCellData().GetArray(i))
          for i in range(g.GetCellData().GetNumberOfArrays())}
    pd = {g.GetPointData().GetArrayName(i): vtk_to_numpy(g.GetPointData().GetArray(i))
          for i in range(g.GetPointData().GetNumberOfArrays())}
    return g, Praw, conn.reshape(-1, 4), cd, pd


def signed_vol(P, T):
    M = np.stack([P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]], P[T[:, 3]] - P[T[:, 0]]], axis=1)
    return np.linalg.det(M) / 6.0


def faces_of(T):
    return np.sort(np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), 1)


def face_components(T):
    F = faces_of(T)
    _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    ti = np.tile(np.arange(len(T)), 4)
    order = np.argsort(inv, kind="stable")
    fi, tt = inv[order], ti[order]
    same = np.where(fi[1:] == fi[:-1])[0]
    A = coo_matrix((np.ones(len(same)), (tt[same], tt[same + 1])), shape=(len(T), len(T)))
    nc, lab = connected_components(A, directed=False)
    return nc, lab, cnt, inv


def node_union_find(T, sel):
    parent = {}

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    for t in sel:
        for v in T[t]:
            parent.setdefault(int(v), int(v))
        r0 = find(int(T[t][0]))
        for v in T[t][1:]:
            rv = find(int(v))
            if rv != r0:
                parent[rv] = r0
    return np.array([find(int(T[t][0])) for t in sel])


def min_dihedral_deg(P, T, sample=200000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(T), min(sample, len(T)), replace=False)
    X = P[T[idx]]
    out = np.full(len(idx), 180.0)
    faces = [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)]
    nrm = []
    for a, b, c, d in faces:
        n = np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a])
        n /= np.linalg.norm(n, axis=1)[:, None]
        s = np.sign(np.einsum("ij,ij->i", n, X[:, d] - X[:, a]))
        nrm.append(n * -s[:, None])                     # outward
    for i in range(4):
        for j in range(i + 1, 4):
            ang = 180.0 - np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrm[i], nrm[j]), -1, 1)))
            out = np.minimum(out, ang)
    return out


def surface_nodes(g):
    f = vtk.vtkDataSetSurfaceFilter()
    f.SetInputData(g)
    f.PassThroughPointIdsOn()
    f.Update()
    s = f.GetOutput()
    ids = vtk_to_numpy(s.GetPointData().GetArray("vtkOriginalPointIds")).astype(np.int64)
    polys = vtk_to_numpy(s.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    return s, ids, ids[polys]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--source", required=True)
    ap.add_argument("--ventricles", required=True)
    ap.add_argument("--layers")
    ap.add_argument("--solver-mesh")
    ap.add_argument("--sites")
    ap.add_argument("--xml")
    ap.add_argument("--electrodes")
    ap.add_argument("--report", default="verify_report.txt")
    ap.add_argument("--tags", type=int, nargs=2, default=(1, 2), help="LV and RV tags of the source")
    a = ap.parse_args()
    rep = Rep()
    t0 = time.time()
    rep(f"verify_case.py | source {a.source} | ventricles {a.ventricles}")

    # ================================================================== A. extraction
    rep("\nA. Ventricles against the dataset")
    gs, Ps_raw, Ts, cds, pds = read_ug(a.source)
    gv, Pv_raw, Tv, cdv, pdv = read_ug(a.ventricles)
    tag_key = next((k for k in ("ID", "elemTag", "tags") if k in cds), None)
    if tag_key is None:
        sys.exit("source has no cell labels (ID / elemTag / tags)")
    tag_s = cds[tag_key].astype(int).ravel()
    vt = np.isin(tag_s, a.tags)
    Ts_v = Ts[vt]
    used_s = np.unique(Ts_v)
    rep(f"  source: {len(Ps_raw):,} nodes, {len(Ts):,} tets; LV/RV tags {a.tags}: {len(Ts_v):,} tets on {len(used_s):,} nodes "
        f"({time.time() - t0:.0f} s)")
    rep.check("tet count", len(Tv) == len(Ts_v), f"ventricles {len(Tv):,}, dataset LV+RV {len(Ts_v):,}")
    rep.check("node count", len(Pv_raw) == len(used_s), f"ventricles {len(Pv_raw):,}, dataset LV/RV nodes {len(used_s):,}")
    # exact coordinate match
    tree = cKDTree(Ps_raw.astype(np.float64)[used_s])
    d, j = tree.query(Pv_raw.astype(np.float64))
    nmap = used_s[j]
    rep.check("every node is a dataset node at exactly the same coordinates", np.all(d == 0.0),
              f"largest distance {d.max():.3g} mm")
    rep.check("node matching is one-to-one", len(np.unique(nmap)) == len(nmap))
    rep.check("coordinates bit-identical (same float type and values)",
              Pv_raw.dtype == Ps_raw.dtype and np.array_equal(Pv_raw, Ps_raw[nmap]),
              f"dtype {Pv_raw.dtype} vs {Ps_raw.dtype}")
    A1 = np.sort(nmap[Tv], 1)
    A2 = np.sort(Ts_v, 1)
    o1, o2 = np.lexsort(A1.T[::-1]), np.lexsort(A2.T[::-1])
    same_tets = np.array_equal(A1[o1], A2[o2])
    rep.check("tet by tet: the same node sets as the dataset's LV/RV tets", same_tets,
              "" if same_tets else f"{int((A1[o1] != A2[o2]).any(1).sum())} rows differ")
    lab_v = cdv["elemTag"].astype(int).ravel() if "elemTag" in cdv else None
    if same_tets:
        src_of = np.empty(len(Tv), np.int64)
        src_of[o1] = np.where(vt)[0][o2]                  # dataset cell index of each ventricle tet
        want = np.where(tag_s[src_of] == a.tags[0], 1, 2)
        rep.check("elemTag = dataset label (1 LV, 2 RV)", lab_v is not None and np.array_equal(lab_v, want),
                  f"LV {int((want == 1).sum()):,}, RV {int((want == 2).sum()):,}")
        for k_v, k_s in UVC_SRC.items():
            ok = k_v in pdv and k_s in pds and np.array_equal(pdv[k_v].ravel(), pds[k_s].ravel()[nmap])
            rep.check(f"{k_v} bit-identical to the dataset's {k_s}", ok)
        for k_v, k_s in (("fiber", "fibres"), ("sheet", "sheets")):
            if k_v not in cdv or k_s not in cds:
                rep.check(f"{k_v} present", False, "missing")
                continue
            fv = cdv[k_v].astype(np.float64)
            fs = cds[k_s].astype(np.float64)[src_of]
            nv, ns = np.linalg.norm(fv, axis=1), np.linalg.norm(fs, axis=1)
            cosang = np.einsum("ij,ij->i", fv, fs) / (nv * ns)
            ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            rep.check(f"{k_v}: the dataset's {k_s}, same direction and sign", ang.max() < 1e-3,
                      f"largest angle {ang.max():.2e} deg; |{k_v}| {nv.min():.5f}-{nv.max():.5f}")
    sv = signed_vol(Pv_raw.astype(np.float64), Tv)
    rep.check("all tets positively oriented, none degenerate", sv.min() > 0,
              f"smallest volume {sv.min():.3e} mm3; total {sv.sum() / 1000:.1f} mL")
    ss = signed_vol(Ps_raw.astype(np.float64), Ts_v)
    rep(f"  (dataset LV/RV tets with negative orientation, re-ordered by the extraction: {int((ss < 0).sum()):,})")
    P = Pv_raw.astype(np.float64)
    nc, flab, fcnt, finv = face_components(Tv)
    sizes = np.bincount(flab)
    main_c = int(np.argmax(sizes))
    loose = np.where(flab != main_c)[0]
    main_nodes = np.zeros(len(P), bool)
    main_nodes[Tv[flab == main_c].ravel()] = True
    rep.check("one connected mesh (cells sharing faces)", nc == 1,
              f"{nc} pieces; outside the main piece {len(loose)} tets", warn_only=True)
    if len(loose):
        src_nb = {}
        if same_tets:
            Fs = faces_of(Ts)
            _, invs = np.unique(Fs, axis=0, return_inverse=True)
            invs = invs.reshape(-1)
            cell_of_face = np.tile(np.arange(len(Ts)), 4)
            for t in loose[:20]:
                c = src_of[t]
                fids = invs[[c, c + len(Ts), c + 2 * len(Ts), c + 3 * len(Ts)]]
                nbr = [int(cell_of_face[q]) for q in np.where(np.isin(invs, fids))[0] if cell_of_face[q] != c]
                src_nb[t] = sorted(set(tag_s[nbr].tolist()))
        for t in loose[:20]:
            shared = int(main_nodes[Tv[t]].sum())
            rep(f"    tet {t}: label {lab_v[t] if lab_v is not None else '?'}, uvc z "
                f"{pdv['uvc_longitudinal'][Tv[t]].mean():.2f}, transmural {pdv['uvc_transmural'][Tv[t]].mean():.2f}, "
                f"{abs(sv[t]):.3f} mm3, joined to the main piece by {shared} node(s)"
                + (f"; in the dataset its faces touch labels {src_nb[t]}" if t in src_nb else ""))
    rep.check("no face shared by more than two tets", (fcnt > 2).sum() == 0, f"{int((fcnt > 2).sum())}")
    Bf = np.unique(faces_of(Tv), axis=0, return_counts=True)
    bfaces = Bf[0][Bf[1] == 1]
    E = np.sort(np.concatenate([bfaces[:, [0, 1]], bfaces[:, [0, 2]], bfaces[:, [1, 2]]]), 1)
    _, ecnt = np.unique(E, axis=0, return_counts=True)
    rep.check("outer surface is a closed manifold (each surface edge in two surface triangles)", (ecnt != 2).sum() == 0,
              f"{int((ecnt != 2).sum())} surface edges in more than two triangles (tets touching along an edge)",
              warn_only=True)
    _, dcnt = np.unique(Pv_raw, axis=0, return_counts=True)
    rep.check("no duplicate nodes (no cracks, LV and RV share their interface nodes)", (dcnt > 1).sum() == 0,
              f"{int((dcnt > 1).sum())} duplicated coordinates")
    n_lv = np.zeros(len(P), bool)
    n_rv = np.zeros(len(P), bool)
    if lab_v is not None:
        n_lv[Tv[lab_v == 1].ravel()] = True
        n_rv[Tv[lab_v == 2].ravel()] = True
        rep(f"  LV-RV interface: {int((n_lv & n_rv).sum()):,} shared nodes")
    dih = min_dihedral_deg(P, Tv)
    ed = np.concatenate([np.linalg.norm(P[Tv[:, i]] - P[Tv[:, j]], axis=1) for i in range(4) for j in range(i + 1, 4)])
    rep(f"  element size and quality: edge mean {ed.mean():.2f} mm (5-95% {np.percentile(ed, 5):.2f}-"
        f"{np.percentile(ed, 95):.2f}); smallest dihedral angle per tet (200k sample): 1st percentile "
        f"{np.percentile(dih, 1):.1f} deg, minimum {dih.min():.1f} deg")
    rep.check("no sliver tets (dihedral angle >= 3 deg)", dih.min() >= 3.0, f"minimum {dih.min():.1f} deg", warn_only=True)

    z = pdv["uvc_longitudinal"].astype(np.float64).ravel()
    tm = pdv["uvc_transmural"].astype(np.float64).ravel()
    rot = pdv["uvc_rotational"].astype(np.float64).ravel()
    itv = pdv["uvc_intraventricular"].astype(np.float64).ravel()

    # body frame from the four-chamber anatomy (used by C and E)
    cc_s = Ps_raw.astype(np.float64)[Ts].mean(1)
    cen = {k: cc_s[tag_s == k].mean(0) for k in np.unique(tag_s)}

    # ================================================================== B. layers
    ctype = None
    if a.layers:
        rep("\nB. Layers (make_cell_layers.py)")
        gl, Pl, Tl, cdl, pdl = read_ug(a.layers)
        rep.check("same nodes and tets as ventricles.vtu", np.array_equal(Pl, Pv_raw) and np.array_equal(Tl, Tv))
        for k in ("elemTag", "fiber"):
            rep.check(f"{k} unchanged", k in cdl and k in cdv and np.array_equal(cdl[k], cdv[k]))
        for k in UVC_SRC:
            rep.check(f"{k} unchanged", k in pdl and np.array_equal(pdl[k], pdv[k]))
        ctype = cdl["cell_type"].astype(int).ravel() if "cell_type" in cdl else None
        rep.check("cell_type present with values 1-3", ctype is not None and set(np.unique(ctype)) <= {1, 2, 3})
        if ctype is not None and "region" in cdl:
            reg = cdl["region"].astype(int).ravel()
            rep.check("septum has no epicardial cells", not np.any((reg == 2) & (ctype == 3)))
            vol_c = np.abs(sv)
            for rr, nm in ((1, "LV free wall"), (2, "septum"), (3, "RV free wall")):
                q = reg == rr
                fr = [vol_c[q & (ctype == k)].sum() / vol_c[q].sum() for k in (1, 2, 3)]
                rep(f"  {nm:12s} volume fractions endo {fr[0]:.2f}, mid {fr[1]:.2f}, epi {fr[2]:.2f}")
        rv_face_layers = pdl["septum_rv_face"].astype(bool).ravel() if "septum_rv_face" in pdl else None
    else:
        rv_face_layers = None

    # ================================================================== C. solver mesh and stimulus blocks
    stim_ids, site_of, chamber_of = [], {}, {}
    dom = None
    if a.solver_mesh:
        rep("\nC. Solver mesh and stimulus blocks")
        gm, Pm, Tm, cdm, pdm = read_ug(a.solver_mesh)
        rep.check("same nodes and tets as ventricles.vtu", np.array_equal(Pm.astype(np.float64), P) and np.array_equal(Tm, Tv))
        rep.check("cell arrays are exactly DOMAIN_ID and FIB_DIR", sorted(cdm) == ["DOMAIN_ID", "FIB_DIR"], f"{sorted(cdm)}")
        rep.check("FIB_DIR = the dataset fibres", "FIB_DIR" in cdm and
                  np.allclose(cdm["FIB_DIR"].astype(np.float64), cdv["fiber"].astype(np.float64), atol=1e-6))
        dom = cdm["DOMAIN_ID"].astype(int).ravel()
        ids = np.unique(dom)
        rep(f"  DOMAIN_ID values {ids.tolist()}")
        rep.check("DOMAIN_ID within 1-30 (bit positions in svMultiPhysics)", ids.min() >= 1 and ids.max() <= 30)
        if a.sites:
            with open(a.sites, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    site_of[int(r["domain_id"])] = r["site"]
                    chamber_of[int(r["domain_id"])] = r["chamber"]
        stim_ids = sorted(site_of) if site_of else [i for i in ids if i > 6]
        tissue_ids = [i for i in ids if i not in stim_ids]
        if ctype is not None and lab_v is not None:
            sel = ~np.isin(dom, stim_ids)
            merged = len(tissue_ids) <= 3
            want = ctype if merged else (lab_v - 1) * 3 + ctype
            rep.check("tissue DOMAIN_ID = " + ("cell type" if merged else "chamber x cell type (1-3 LV, 4-6 RV)"),
                      np.array_equal(dom[sel], want[sel]), f"{int((dom[sel] != want[sel]).sum())} tets differ")
        # surfaces, independently
        s_poly, sid, tri = surface_nodes(gv)
        isb = np.zeros(len(P), bool)
        isb[sid] = True
        cav_lv = isb & (tm <= 0.02) & (itv < 0)
        cav_rv = isb & (tm <= 0.02) & (itv > 0)
        # septum's RV face by ray casting: LV-only outer nodes whose outward normal meets RV tissue within 80 mm.
        # Outward normals from the boundary faces of the tets, each turned away from the tet's fourth node.
        F4 = np.concatenate([Tv[:, [0, 1, 2]], Tv[:, [0, 1, 3]], Tv[:, [0, 2, 3]], Tv[:, [1, 2, 3]]])
        opp = np.concatenate([Tv[:, 3], Tv[:, 2], Tv[:, 1], Tv[:, 0]])
        _, inv4, cnt4 = np.unique(np.sort(F4, 1), axis=0, return_inverse=True, return_counts=True)
        bnd = cnt4[inv4.reshape(-1)] == 1
        BF, BX = F4[bnd], opp[bnd]
        fn = np.cross(P[BF[:, 1]] - P[BF[:, 0]], P[BF[:, 2]] - P[BF[:, 0]])
        fn[np.einsum("ij,ij->i", fn, P[BX] - P[BF[:, 0]]) > 0] *= -1
        nrm_node = np.zeros((len(P), 3))
        for q in range(3):
            np.add.at(nrm_node, BF[:, q], fn)
        lens = np.linalg.norm(nrm_node, axis=1)
        nrm_node[lens > 0] /= lens[lens > 0][:, None]
        # march along each outward normal in 0.5 mm steps; the ray 'meets RV tissue' when a step comes within 0.8 mm
        # of a node that belongs to RV cells only (RV free wall)
        rv_tree = cKDTree(P[n_rv & ~n_lv])
        cand = np.where(isb & n_lv & ~n_rv & (tm >= 0.98))[0]
        steps = np.arange(1.5, 80.0, 0.5)
        hits = np.zeros(len(P), bool)
        for c0 in range(0, len(cand), 2000):
            kk = cand[c0:c0 + 2000]
            S = P[kk][:, None, :] + nrm_node[kk][:, None, :] * steps[None, :, None]
            dd, _ = rv_tree.query(S.reshape(-1, 3), distance_upper_bound=0.8)
            hits[kk] = np.isfinite(dd.reshape(len(kk), len(steps))).any(1)
        rv_face = hits
        epi = isb & (tm >= 0.98) & ~rv_face
        rep(f"  surfaces (independent): LV cavity {int(cav_lv.sum()):,} nodes, RV cavity {int(cav_rv.sum()):,}, septum's "
            f"RV face {int(rv_face.sum()):,} (ray casting), outer surface {int(epi.sum()):,}")
        if rv_face_layers is not None:
            agree = (rv_face & rv_face_layers).sum() / max(1, rv_face_layers.sum())
            rep(f"  septum's RV face: {100 * agree:.0f}% of make_cell_layers.py's face nodes are also found here")
        # anterior sign of uvc_rotational, two ways that do not use the placement script's rule:
        #  (1) the anterior interventricular sulcus starts beside the pulmonary trunk, the posterior one at the crux next
        #      to the inferior vena cava: the LV-RV junction nearer the pulmonary valve (dataset label 10) and further
        #      from the IVC inlet (label 17) is the anterior one;
        #  (2) patient frame LPS: of the LV walls at +-pi/2, the anterior one has the smaller y.
        signs = {}
        jn = n_lv & n_rv
        pvalve, ivc = cen.get(10), cen.get(17)
        for nm, msk in (("LV", itv < 0), ("RV", itv > 0)):
            near_j = jn if nm == "LV" else np.isin(np.arange(len(P)), np.unique(Tv[np.isin(Tv, np.where(jn)[0]).any(1)]))
            band = near_j & msk & (z > 0.3) & (z < 0.9)
            cp, cm = P[band & (rot > 0.3)].mean(0), P[band & (rot < -0.3)].mean(0)
            s1 = None
            if pvalve is not None and ivc is not None:
                dpv = (np.linalg.norm(cp - pvalve), np.linalg.norm(cm - pvalve))
                div = (np.linalg.norm(cp - ivc), np.linalg.norm(cm - ivc))
                s1 = 1.0 if (dpv[0] < dpv[1] and div[0] > div[1]) else (-1.0 if (dpv[0] > dpv[1] and div[0] < div[1])
                                                                       else 0.0)
                rep(f"  {nm} junction, + side: {dpv[0]:.0f} mm from the pulmonary valve, {div[0]:.0f} mm from the IVC inlet; "
                    f"- side: {dpv[1]:.0f} / {div[1]:.0f} mm")
            wb = msk & (z > 0.4) & (z < 0.6)
            lo, hi = (0.3 * PI, 0.7 * PI) if nm == "LV" else (0.15 * PI, 0.45 * PI)
            yp = P[wb & (rot > lo) & (rot < hi), 1].mean()
            ym = P[wb & (rot < -lo) & (rot > -hi), 1].mean()
            s2 = 1.0 if yp < ym else -1.0
            signs[nm] = s1 if s1 else s2
            rep.check(f"{nm}: anterior side of uvc_rotational from the anatomy",
                      (s1 is None or s1 == s2) and s1 != 0.0,
                      ("valves/IVC say " + ("+" if s1 and s1 > 0 else ("-" if s1 else "undecided")) + "; " if s1 is not None
                       else "") + f"wall y {yp:.0f} (+) vs {ym:.0f} (-) mm says {'+' if s2 > 0 else '-'}")
        # node volumes and pulse fractions (the solver averages a node's domains)
        vnode = np.zeros(len(P))
        np.add.at(vnode, Tv.ravel(), np.repeat(np.abs(sv) / 4.0, 4))
        inc_rows = np.repeat(np.arange(len(Tv)), 4)
        order = np.argsort(Tv.ravel(), kind="stable")
        tv_sorted = Tv.ravel()[order]
        starts = np.searchsorted(tv_sorted, np.arange(len(P) + 1))
        cells_of = lambda v: inc_rows[order[starts[v]:starts[v + 1]]]
        blocks = {}
        all_stim_nodes = []
        for i in stim_ids:
            sel_t = np.where(dom == i)[0]
            labs = node_union_find(Tv, sel_t)
            nodes = np.unique(Tv[sel_t])
            all_stim_nodes.append(nodes)
            veff = 0.0
            for v in nodes:
                k = len(np.unique(dom[cells_of(v)]))
                veff += vnode[v] / k
            nm = site_of.get(i, f"domain {i}")
            chamber = "RV" if np.all(lab_v[sel_t] == 2) else ("LV" if np.all(lab_v[sel_t] == 1) else "mixed")
            if nm == "RV_sept":
                cav, cav_name = rv_face, "septum's RV face"
            elif chamber == "RV":
                cav, cav_name = cav_rv, "RV cavity"
            else:
                cav, cav_name = cav_lv, "LV cavity"
            depth = cKDTree(P[cav]).query(P[nodes])[0].max()
            phi = (signs["RV"] if chamber == "RV" else signs["LV"]) * rot[nodes]
            phi_c = float(np.arctan2(np.sin(phi).mean(), np.cos(phi).mean()))
            zc = float(z[nodes].mean())
            blocks[i] = dict(name=nm, nodes=nodes, cen=P[nodes].mean(0))
            rep(f"  domain {i:2d} {nm:8s}: {len(sel_t)} tets, {len(nodes)} nodes, {np.abs(sv[sel_t]).sum():.1f} mm3 of tets, "
                f"stimulated {veff:.1f} mm3 | {chamber} | uvc z {zc:.3f}, angle (anterior +) {phi_c:+.2f}, transmural "
                f"{tm[nodes].min():.2f}-{tm[nodes].max():.2f} | {depth:.1f} mm deep below the {cav_name}")
            rep.check(f"{nm}: one connected block", len(np.unique(labs)) == 1, f"{len(np.unique(labs))} pieces")
            rep.check(f"{nm}: touches the {cav_name}", np.any(cav[nodes]))
            rep.check(f"{nm}: no node on the outer surface", not np.any(epi[nodes]),
                      f"{int(epi[nodes].sum())} nodes", warn_only=(chamber == "RV"))
            if nm != "RV_sept":
                other = rv_face if chamber == "LV" else np.zeros(len(P), bool)
                rep.check(f"{nm}: no node on the septum's RV face", not np.any(other[nodes]))
            else:
                rep.check(f"{nm}: no node on the LV cavity", not np.any(cav_lv[nodes]))
            rep.check(f"{nm}: subendocardial (deepest node <= 3 mm below its surface)", depth <= 3.0, f"{depth:.1f} mm")
            rep.check(f"{nm}: stimulated volume 4-20 mm3 (Cranford: 8)", 4.0 <= veff <= 20.0, f"{veff:.1f} mm3")
            if nm in MEDALCARE:
                (p0, p1), (z0, z1) = MEDALCARE[nm]
                rep.check(f"{nm}: inside the MedalCare-XL range", p0 <= phi_c <= p1 and z0 <= zc <= z1,
                          f"angle {phi_c:+.2f} in [{p0:+.2f}, {p1:+.2f}], z {zc:.3f} in [{z0}, {z1}]")
            if nm in ("LV_ant", "LV_post") and 10 in cen and 17 in cen:
                # The LV-RV junction nearer the site at the site's own level must be the one that the valves and the
                # IVC call anterior (LV_ant) or inferior (LV_post) above. (Until 11 Nov 2026 the site's own distances
                # to the pulmonary valve and the IVC inlet were compared; case 03's LV_post, on the inferior wall at
                # z 0.33 of a heart whose apex points further forward, lies nearer the pulmonary valve.)
                c0 = P[nodes].mean(0)
                dpv, div = np.linalg.norm(c0 - cen[10]), np.linalg.norm(c0 - cen[17])
                lvl = jn & (itv < 0) & (np.abs(z - zc) <= 0.03)
                jp_, jm_ = lvl & (rot > 0.3), lvl & (rot < -0.3)
                if jp_.sum() >= 3 and jm_.sum() >= 3 and signs.get("LV"):
                    d_p, d_m = np.linalg.norm(P[jp_].mean(0) - c0), np.linalg.norm(P[jm_].mean(0) - c0)
                    d_ant, d_inf = (d_p, d_m) if signs["LV"] > 0 else (d_m, d_p)
                    ok = d_ant < d_inf if nm == "LV_ant" else d_inf < d_ant
                    detail = (f"{d_ant:.0f} mm from the anterior junction, {d_inf:.0f} mm from the inferior one at uvc z "
                              f"{zc:.2f}; {dpv:.0f} mm from the pulmonary valve, {div:.0f} mm from the IVC inlet")
                else:
                    ok, detail = False, f"LV-RV junction nodes at uvc z {zc:.2f} not found on both sides"
                rep.check(f"{nm}: on the {'anterior' if nm == 'LV_ant' else 'inferior'} side by the landmarks", ok, detail)
            want_ch = {"LV_sept": "LV", "LV_ant": "LV", "LV_post": "LV", "RV_mod": "RV", "RV_sept": "LV"}.get(nm)
            if want_ch:
                rep.check(f"{nm}: in {'LV-labelled (septal) ' if nm == 'RV_sept' else want_ch + ' '}tissue",
                          chamber == want_ch, chamber)
        if len(all_stim_nodes) > 1:
            cat = np.concatenate(all_stim_nodes)
            rep.check("blocks share no nodes", len(cat) == len(np.unique(cat)))
            names = list(blocks)
            dmin = min(np.linalg.norm(blocks[p]["cen"] - blocks[q]["cen"]) for ii, p in enumerate(names)
                       for q in names[ii + 1:])
            rep.check("blocks at least 10 mm apart", dmin >= 10.0, f"closest centres {dmin:.1f} mm")
        if site_of:
            rep.check("five stimulus domains, one per MedalCare-XL site",
                      sorted(site_of.values()) == sorted(MEDALCARE), f"{sorted(site_of.values())}")

    # ================================================================== D. solver XML
    if a.xml:
        rep("\nD. Solver XML")
        raw = open(a.xml, encoding="utf-8").read()
        bad = [c for c in re.findall(r"<!--(.*?)-->", raw, re.S) if "--" in c]
        rep.check("no '--' inside XML comments", not bad, f"{len(bad)} comments")
        try:
            root = ET.fromstring(raw.encode("utf-8"))
            parsed = True
        except ET.ParseError as exc:
            parsed = False
            rep.check("XML parses", False, str(exc))
        if parsed:
            rep.check("XML parses", True)
            g_ = root.find("GeneralSimulationParameters")
            dt = float(g_.findtext("Time_step_size"))
            nst = int(g_.findtext("Number_of_time_steps"))
            rep(f"  dt {dt:g} ms x {nst} steps = {dt * nst:g} ms")
            msh = root.find("Add_mesh")
            paths = [(t, (msh.findtext(t) or "").strip()) for t in ("Mesh_file_path", "Fiber_direction_file_path",
                                                                    "Domain_file_path")]
            if a.solver_mesh:
                base = os.path.basename(a.solver_mesh)
                rep.check("mesh, fibre and domain paths name the solver mesh", all(p == base for _, p in paths),
                          ", ".join(f"{t} {p}" for t, p in paths))
            eq = root.find("Add_equation")
            doms = {int(d.get("id")): d for d in eq.findall("Domain")}
            if dom is not None:
                rep.check("XML domains = the mesh's DOMAIN_IDs", sorted(doms) == sorted(np.unique(dom).tolist()),
                          f"XML {sorted(doms)}")
            conds = {(float(d.findtext("Isotropic_conductivity")), float(d.findtext("Anisotropic_conductivity")))
                     for d in doms.values()}
            rep.check("one conductivity in every domain (no fast layer)", len(conds) == 1, f"{sorted(conds)}")
            if len(conds) == 1:
                di, da = next(iter(conds))
                rep(f"  conductivity: isotropic {di:g}, anisotropic {da:g} mm2/ms (along fibres {di + da:g}, ratio "
                    f"{(di + da) / di:.2f})" if di > 0 else f"  conductivity: isotropic {di:g}, anisotropic {da:g}")
            stim_xml = {i: d for i, d in doms.items() if d.find("Stimulus") is not None}
            if stim_ids:
                rep.check("stimulus domains = the five blocks", sorted(stim_xml) == sorted(stim_ids), f"{sorted(stim_xml)}")
            for i, d in sorted(stim_xml.items()):
                st = d.find("Stimulus")
                t_ = float(st.findtext("Start_time"))
                nm = site_of.get(i, f"domain {i}")
                want = 6.0 if chamber_of.get(i) == "RV" else 1.0
                rep.check(f"{nm}: Start_time {want:g} ms ({chamber_of.get(i, '?')})", abs(t_ - want) < 1e-9,
                          f"{t_:g} ms, amplitude {st.findtext('Amplitude').strip()}, duration "
                          f"{st.findtext('Duration').strip()} ms, cycle {st.findtext('Cycle_length').strip()} ms")
            if dom is not None and ctype is not None:
                okf = True
                for i, d in doms.items():
                    if i in stim_xml:
                        continue
                    sel = dom == i
                    types = np.unique(ctype[sel])
                    inc = (d.findtext("Include_xml") or "").strip()
                    okf &= len(types) == 1 and LAYER_FILE[int(types[0])] in inc
                rep.check("each tissue domain includes the TP06 file of its cell type", okf)
            for i, d in doms.items():
                inc = (d.findtext("Include_xml") or "").strip()
                if inc and not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.xml)), inc)):
                    rep.check(f"domain {i}: {inc} next to the XML", False, "not found", warn_only=True)
            ecg = eq.find("ECGLeads")
            rep.check("ECGLeads block with x/y/z coordinate files", ecg is not None and all(
                ecg.findtext(t) for t in ("X_coords_file_path", "Y_coords_file_path", "Z_coords_file_path")))

    # ================================================================== E. electrodes and the body frame
    if a.electrodes:
        rep("\nE. Electrodes and the patient frame")
        lv = cen[a.tags[0]]

        def rel(k):
            return cen[k] - lv if k in cen else np.full(3, np.nan)

        frame = [("RV right of and anterior to the LV", rel(2)[0] < 0 and rel(2)[1] < 0, rel(2)),
                 ("LA posterior to and above the LV", rel(3)[1] > 0 and rel(3)[2] > 0, rel(3)),
                 ("RA right of the LV", rel(4)[0] < 0, rel(4)),
                 ("aorta and pulmonary artery above the LV", rel(5)[2] > 0 and rel(6)[2] > 0, rel(6)),
                 ("pulmonary artery anterior to the aorta", cen[6][1] < cen[5][1] if 5 in cen and 6 in cen else False,
                  rel(6) - rel(5)),
                 ("left pulmonary veins left of the right ones",
                  min(cen[12][0], cen[13][0]) > max(cen[14][0], cen[15][0]) if all(k in cen for k in (12, 13, 14, 15))
                  else False, None),
                 ("superior vena cava above the inferior", cen[16][2] > cen[17][2] if 16 in cen and 17 in cen else False,
                  None)]
        for nm, ok, v in frame:
            rep.check("LPS frame: " + nm, ok, "" if v is None else f"offset {np.round(v, 0).tolist()} mm")
        X = [np.loadtxt(os.path.join(a.electrodes, f"{c}_coords.dat")) for c in "xyz"]
        rep.check("10 electrodes in each coordinate file", all(len(x) == 10 for x in X), f"{[len(x) for x in X]}")
        Ex = np.stack(X, 1)
        RA, LA, LL, RL, V1, V2, V3, V4, V5, V6 = Ex
        I_, II_, aVF = LA - RA, LL - RA, LL - 0.5 * (RA + LA)
        front = lambda v: np.degrees(np.arctan2(-v[2], v[0]))     # frontal plane, 0 = patient's left, +90 = down
        rep.check("lead I points to the patient's left", abs(front(I_)) < 10 and abs(I_[1]) / np.linalg.norm(I_) < 0.2,
                  f"{front(I_):+.0f} deg")
        rep.check("lead II at about +60 deg", 45 <= front(II_) <= 75, f"{front(II_):+.0f} deg")
        rep.check("aVF points down", 75 <= front(aVF) <= 105, f"{front(aVF):+.0f} deg")
        ztop, zbot = P[:, 2].max(), P[:, 2].min()
        rep.check("arm electrodes above the heart, leg electrodes below", min(RA[2], LA[2]) > ztop and
                  max(LL[2], RL[2]) < zbot, f"arms z {RA[2]:.0f}/{LA[2]:.0f}, legs {LL[2]:.0f}/{RL[2]:.0f}, heart z "
                  f"{zbot:.0f}..{ztop:.0f}")
        chest = [V1, V2, V3, V4, V5, V6]
        rep.check("V1-V6 run from the patient's right to left", all(chest[i][0] < chest[i + 1][0] for i in range(5)),
                  ", ".join(f"{c[0]:.0f}" for c in chest))
        rep.check("V1 and V2 at one level, V4-V6 at one level below them",
                  abs(V1[2] - V2[2]) < 1 and abs(V4[2] - V5[2]) < 1 and abs(V4[2] - V6[2]) < 1 and V1[2] > V4[2],
                  f"V1/V2 z {V1[2]:.0f}, V4-V6 z {V4[2]:.0f}")
        s_poly, sid, tri = surface_nodes(gv)
        dsurf = cKDTree(P[np.unique(sid)]).query(np.stack(chest))[0]
        inside = np.zeros(6, bool)
        sel_ = vtk.vtkSelectEnclosedPoints()
        pts_ = vtk.vtkPoints()
        for c in chest:
            pts_.InsertNextPoint(*c)
        pd_ = vtk.vtkPolyData()
        pd_.SetPoints(pts_)
        sel_.SetInputData(pd_)
        sel_.SetSurfaceData(s_poly)
        sel_.Update()
        for i in range(6):
            inside[i] = bool(sel_.IsInside(i))
        rep.check("chest electrodes outside the heart, 10-100 mm from it", not inside.any() and dsurf.min() >= 10
                  and dsurf.max() <= 100, ", ".join(f"V{i + 1} {d:.0f}" for i, d in enumerate(dsurf)) + " mm")
        u = P[z > 0.9].mean(0) - P[z < 0.05].mean(0)
        u /= np.linalg.norm(u)
        apex = P[np.argmin(P @ u)]
        rep.check("V4 at the apex level, in front of and left of the midline", abs(V4[2] - apex[2]) <= 10 and V4[1] < apex[1],
                  f"V4 z {V4[2]:.0f} vs apex {apex[2]:.0f}; V4 y {V4[1]:.0f} vs apex {apex[1]:.0f}")
        mid_e = 0.5 * (V1[0] + V2[0])
        marks = []
        if 9 in cen:
            marks.append(("aortic valve (behind the left half of the sternum)", cen[9][0] - 10.0))
        if 10 in cen:
            marks.append(("pulmonary valve (left sternal border)", cen[10][0] - 20.0))
        if 8 in cen:
            marks.append(("tricuspid valve (behind the right half of the sternum)", cen[8][0] + 10.0))
        if 16 in cen:
            marks.append(("superior vena cava (right of the midline)", cen[16][0] + 25.0))
        if marks:
            est = np.mean([v for _, v in marks])
            rep(f"  body midline: electrodes {mid_e:.0f} mm; from the anatomy (textbook surface projections) "
                + "; ".join(f"{n} {v:.0f}" for n, v in marks) + f" -> mean {est:.0f} mm")
            rep.check("electrode midline within 25 mm of the anatomical estimate", abs(mid_e - est) <= 25.0,
                      f"difference {mid_e - est:+.0f} mm (V1-V3 move sideways with it)", warn_only=True)

    rep("\nSummary")
    rep(f"  {rep.n} checks, {len(rep.fails)} failed" + (": " + "; ".join(rep.fails) if rep.fails else "")
        + f" ({time.time() - t0:.0f} s)")
    with open(a.report, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep.lines) + "\n")
    sys.exit(1 if rep.fails else 0)


if __name__ == "__main__":
    main()
