#!/usr/bin/env python3
"""
check_purkinje.py -- check make_purkinje.py's output with separate code, against R28's mesh and XML and the rules
                     svMultiPhysics applies when it reads a 1D fiber mesh, its end nodes and the face it is coupled to.
                     It shares no code with make_purkinje.py: its own surface (vtkDataSetSurfaceFilter), union-find,
                     VTK point locators instead of scipy, and a copy of the solver's node pairing.

What it checks (the shared files, then each seed folder)
  Files       every file present; the md5 that parameters.json and network.json record still match; the plugin
              files recorded are the version make_purkinje.py was written for; the inputs read here (R28's files by
              default) are the ones make_purkinje.py used (same md5).
  Face        endo_face.vtp: every point exactly a node of R28's mesh (same stored value) and GlobalNodeID that node,
              1-based; every triangle a boundary face of R28's mesh and GlobalElementID its tetrahedron, 1-based;
              no small hole in either ventricle's part (every loop of free edges at least 20 mm long).
  Network     purkinje.vtu: only 2-node line cells, GlobalNodeID = 1..N and no other array, no two nodes at one place;
              element lengths: none under 0.1 x --element, none above 1.5 x, median within 5% of it, 95%
              within 0.75-1.25 x; every element longer than 1.25 x a whole piece of branch (between two roots,
              branch points or tips), as the resampling rule allows nothing else; elements shorter than 0.6 x
              reported by kind (whole pieces too short to divide, last before a tip, across a corner of a branch).
  Trees       (union-find) five pieces, no loops (elements = nodes - 5), each piece holding one root at its site's node.
  Junctions   purkinje_endnodes.txt: integers, 1-based, no repeats, in 1..N, exactly the nodes with one element.
  Coupling    svMultiPhysics read_msh.cpp match_faces with a negative tolerance (commit fba504e), copied: each end node
              is paired with the nearest face node among those in its own search block (nBkd = int((face nodes /
              1000)^0.333 + 0.5) blocks per direction over the box of both faces), and set_projector merges the two.
              Checked: every junction's block holds face nodes, every junction is paired with a face node at
              distance 0 (its own), no face node twice. For comparison, the same pairing for the plugin's tips
              where they were grown.
  Tips        each tip of plugin_tree.vtu (the plugin's tree as grown) paired by its junction_node with one junction;
              that junction is on the nearest node of its ventricle's face that lies ahead of the tip's previous node,
              leaves the tip's last piece of branch at least a quarter of an element long and is held by no other
              junction (the counts of tips not on their nearest node, by reason, as in network.json).
  Segments    every node of purkinje.vtu on a segment of the plugin's tree with its tips moved (<= 1e-6 mm); the
              network's cable 99-100% of that tree's (elements are chords of it).
  Domains     one integer per element; the network's elsewhere; the first --root-elements elements from each root in
              the stimulus domain of the site's start time, read here from R28's XML with ElementTree.
  Place       the plugin's nodes and the network's roots, branch points and tips on the heart's boundary surface
              (vtkImplicitPolyDataDistance, <= 0.01 mm); every network node on the right endocardium by the nearest
              surface node's labels (LV trees: LV cavity, uvc_transmural <= 0.05, not septum_rv_face; RV trees: RV
              cavity, the labelled septal face, or LV outer nodes, uvc_transmural >= 0.95, within 3 mm of either)
              and within the z range (0.02 margin); the largest distance of a new node from the surface reported.
  Crossings   pairs of elements closer than 0.05 mm that neither share a node nor are joined by one element, in the
              plugin's tree as grown and in the network: reported, not checked (1D elements touch only through
              shared nodes, so they connect nothing; the plugin's collision test is node-based).
  Coverage    distance from each face node to the nearest junction, per ventricle, as network.json reports.

Usage (from SimVascular_project_files)
  python3 Purkinje/scripts/check_purkinje.py --seeds 1-10
Writes <out>/check_purkinje_report.txt; exit status 1 if any check fails.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

PLUGIN_MD5 = {"Branch3D.py": "45dd472c4cac245c355f92205418b93b",
              "FractalTree.py": "8d60793731f611d328061be248cb7950",
              "Mesh.py": "012d313fa7afc18e8d9240c8af73536d",
              "parameters.py": "25f7d1adb588461d509eee22ca738e22"}
LV = ("LV_sept", "LV_ant", "LV_post")
RV = ("RV_sept", "RV_mod")
OUT = []
BAD = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def ok(name, cond, detail=""):
    cond = bool(cond)
    say(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not cond:
        BAD.append(name)


def file_md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def reader(path):
    r = vtk.vtkXMLUnstructuredGridReader() if path.endswith(".vtu") else vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


class Locator:
    """Nearest point and points within a radius (vtkStaticPointLocator)."""

    def __init__(self, pts):
        self.pd = vtk.vtkPolyData()
        p = vtk.vtkPoints()
        p.SetDataTypeToDouble()
        for x in np.asarray(pts, float):
            p.InsertNextPoint(x)
        self.pd.SetPoints(p)
        self.loc = vtk.vtkStaticPointLocator()
        self.loc.SetDataSet(self.pd)
        self.loc.BuildLocator()
        self.ids = vtk.vtkIdList()

    def nearest(self, x):
        return self.loc.FindClosestPoint(x)

    def nearest_n(self, x, n):
        self.loc.FindClosestNPoints(n, x, self.ids)
        return [self.ids.GetId(i) for i in range(self.ids.GetNumberOfIds())]

    def within(self, x, r):
        self.loc.FindPointsWithinRadius(r, x, self.ids)
        return [self.ids.GetId(i) for i in range(self.ids.GetNumberOfIds())]


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a == b:
            return False
        self.p[b] = a
        return True


def seg_dist(p1, q1, p2, q2):
    """Smallest distance between segments p1-q1 and p2-q2 (closed form, clamped), and the point halfway between the
    two closest points."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-14 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    c1, c2 = p1 + d1 * s, p2 + d2 * t
    return float(np.linalg.norm(c1 - c2)), 0.5 * (c1 + c2)


def close_pairs(X, E, limit):
    """Pairs of segments closer than limit that neither share a node nor are joined by one segment:
    a list of (distance, location)."""
    mid = 0.5 * (X[E[:, 0]] + X[E[:, 1]])
    L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    loc = Locator(mid)
    at = {}
    for k, (p, q) in enumerate(E):
        at.setdefault(int(p), set()).add(k)
        at.setdefault(int(q), set()).add(k)
    touch = [at[int(p)] | at[int(q)] for p, q in E]
    out = []
    rad = L.max() + limit
    for k in range(len(E)):
        excl = set()
        for kk in touch[k]:
            excl |= touch[kk]
        for k2 in loc.within(mid[k], rad):
            if k2 <= k or k2 in excl:
                continue
            dd, where = seg_dist(X[E[k, 0]], X[E[k, 1]], X[E[k2, 0]], X[E[k2, 1]])
            if dd < limit:
                out.append((dd, where))
    return out


def point_seg_dist(p, A, B):
    """Distance from point p to each segment A[i]-B[i]."""
    AB = B - A
    t = np.clip(np.einsum("ij,ij->i", p - A, AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-300), 0.0, 1.0)
    return np.linalg.norm(A + t[:, None] * AB - p, axis=1)


def solver_pairing(face_xyz, end_xyz):
    """svMultiPhysics read_msh.cpp, match_faces (commit fba504e) with a negative tolerance, as the 1D-3D test uses:
    lFa = the network's end nodes, pFa = the face; blocks over the box of both; each end node paired with the nearest
    face node in its own block (-1 if the block has none: the solver's index is then undefined)."""
    eps = np.finfo(float).eps
    nNo = len(face_xyz)
    nBkd = int((nNo / 1000.0) ** 0.333 + 0.5)
    nBkd = max(nBkd, 1)
    allx = np.vstack([end_xyz, face_xyz])
    xMin, xMax = allx.min(0), allx.max(0)
    xMin = np.where(xMin < 0, xMin * (1 + eps), xMin * (1 - eps))
    xMax = np.where(xMax < 0, xMax * (1 - eps), xMax * (1 + eps))
    dx = (xMax - xMin) / nBkd

    def blk(x):
        ijk = []
        for d in range(3):
            i = int((x[d] - xMin[d]) / dx[d]) if abs(dx[d]) > 0 else 0
            ijk.append(nBkd - 1 if i == nBkd else i)
        return ijk[2] + (ijk[1] + ijk[0] * nBkd) * nBkd

    members = {}
    for a, x in enumerate(face_xyz):
        members.setdefault(blk(x), []).append(a)
    members = {k: np.array(v) for k, v in members.items()}
    choice, dist = [], []
    for x in end_xyz:
        b = blk(x)
        if b not in members:
            choice.append(-1)
            dist.append(np.inf)
            continue
        dd = np.linalg.norm(face_xyz[members[b]] - x, axis=1)
        k = int(np.argmin(dd))       # the first minimum, as the solver's strict '<'
        choice.append(int(members[b][k]))
        dist.append(float(dd[k]))
    return nBkd, np.array(choice), np.array(dist)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--out", default="Purkinje/case01")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--mesh", default="healthy_01_5pt/run_sept2/healthy01_5pt_sept.vtu", help="R28's solver mesh")
    ap.add_argument("--diag", default="healthy_01_5pt/healthy01_5pt_diag.vtu")
    ap.add_argument("--xml", default="healthy_01_5pt/run_sept2/solver_healthy01_5pt_sept.xml")
    ap.add_argument("--sites", default="healthy_01_5pt/healthy01_5pt_sites.csv")
    a = ap.parse_args()
    seeds = []
    for part in a.seeds.split(","):
        lo, _, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))

    say("check_purkinje.py: separate checks of make_purkinje.py's output")
    prm = json.load(open(os.path.join(a.out, "parameters.json")))
    st = prm["settings"]
    e = st["element_mm"]
    say(f"out {a.out} | seeds {seeds} | element {e} mm | z {st['z_range']}")
    inp = dict(mesh=a.mesh, diag=a.diag, xml=a.xml, sites=a.sites)
    say("inputs: " + " | ".join(f"{k} {v}" for k, v in inp.items()))
    g = reader(inp["mesh"])
    Pv = g.GetPoints().GetData()
    P = vtk_to_numpy(Pv)
    Pd = P.astype(float)
    dg = reader(inp["diag"])
    arr = lambda n: vtk_to_numpy(dg.GetPointData().GetArray(n)).astype(float)
    zl, tm, iv = arr("uvc_longitudinal"), arr("uvc_transmural"), arr("uvc_intraventricular")
    seplab = arr("septum_rv_face") > 0.5
    with open(inp["sites"]) as f:
        site = {r["site"]: r for r in csv.DictReader(f)}
    root_xml = ET.parse(inp["xml"]).getroot()
    dstart = {int(d.get("id")): float(d.find("Stimulus").findtext("Start_time"))
              for d in root_xml.iter("Domain") if d.find("Stimulus") is not None}
    start = {s: dstart[int(site[s]["domain_id"])] for s in LV + RV}

    # the heart's boundary surface, with the original point and cell ids
    sf = vtk.vtkDataSetSurfaceFilter()
    sf.SetInputData(g)
    sf.PassThroughPointIdsOn()
    sf.PassThroughCellIdsOn()
    sf.Update()
    surf = sf.GetOutput()
    s_pid = vtk_to_numpy(surf.GetPointData().GetArray("vtkOriginalPointIds")).astype(np.int64)
    s_cid = vtk_to_numpy(surf.GetCellData().GetArray("vtkOriginalCellIds")).astype(np.int64)
    s_tri = vtk_to_numpy(surf.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    bface = {tuple(sorted(s_pid[t])): int(c) for t, c in zip(s_tri, s_cid)}
    ipd = vtk.vtkImplicitPolyDataDistance()
    ipd.SetInput(surf)
    surf_dist = lambda pts: np.array([abs(ipd.EvaluateFunction(x)) for x in pts])
    bnodes = np.unique(s_pid)
    bloc = Locator(Pd[bnodes])
    rv_side = bnodes[((iv[bnodes] > 0) & (tm[bnodes] <= 0.05)) | seplab[bnodes]]
    rv_loc = Locator(Pd[rv_side])

    # ---- shared files
    say("\nShared files")
    for f in ("growth_lv.vtp", "growth_rv.vtp", "endo_face.vtp", "parameters.json", "make_purkinje_report.txt"):
        ok(f"{f} present", os.path.exists(os.path.join(a.out, f)))
    for f, m in prm["shared_files_md5"].items():
        ok(f"{f} unchanged since written", file_md5(os.path.join(a.out, f)) == m)
    ok("plugin version", prm["plugin"]["md5"] == PLUGIN_MD5, "md5 of Branch3D, FractalTree, Mesh, parameters")
    for k, v in inp.items():
        ok(f"make_purkinje.py's {k} is this one", file_md5(v) == prm["inputs"][k]["md5"],
           f"md5 {prm['inputs'][k]['md5']} recorded")

    fc = reader(os.path.join(a.out, "endo_face.vtp"))
    fP = vtk_to_numpy(fc.GetPoints().GetData())
    ok("face points stored as the mesh's", fc.GetPoints().GetData().GetDataType() == Pv.GetDataType(),
       f"{fc.GetPoints().GetData().GetDataTypeAsString()} / {Pv.GetDataTypeAsString()}")
    key = {tuple(p.tolist()): i for i, p in enumerate(P)}
    match = np.array([key.get(tuple(p.tolist()), -1) for p in fP])
    fgid = vtk_to_numpy(fc.GetPointData().GetArray("GlobalNodeID")).astype(np.int64)
    ok("face points are mesh nodes", (match >= 0).all(), f"{int((match < 0).sum())} of {len(fP):,} not found")
    ok("face GlobalNodeID", np.array_equal(fgid, match + 1), "1-based node of R28's mesh")
    ftri = vtk_to_numpy(fc.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    fgel = vtk_to_numpy(fc.GetCellData().GetArray("GlobalElementID")).astype(np.int64)
    fven = vtk_to_numpy(fc.GetCellData().GetArray("ventricle")).astype(np.int64)
    owners = np.array([bface.get(tuple(sorted(match[t])), -1) for t in ftri])
    ok("face triangles are boundary faces", (owners >= 0).all(), f"{int((owners < 0).sum())} of {len(ftri):,} not")
    ok("face GlobalElementID", np.array_equal(fgel, owners + 1), "1-based tetrahedron owning each triangle")
    face_nodes = {v: np.unique(match[ftri[fven == k]]) for k, v in ((1, "LV"), (2, "RV"))}
    ok("LV and RV parts of the face share no node", len(np.intersect1d(face_nodes["LV"], face_nodes["RV"])) == 0)
    loops = {}
    for k, vn in ((1, "LV"), (2, "RV")):
        t = ftri[fven == k]
        ed = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), axis=1)
        u, cnt = np.unique(ed, axis=0, return_counts=True)
        free = u[cnt == 1]
        uf = UnionFind(len(fP))
        for p_, q_ in free:
            uf.union(int(p_), int(q_))
        length = {}
        for p_, q_ in free:
            r_ = uf.find(int(p_))
            length[r_] = length.get(r_, 0.0) + float(np.linalg.norm(fP[p_].astype(float) - fP[q_].astype(float)))
        loops[vn] = sorted(length.values(), reverse=True)
    ok("no small holes in the face", all(min(v) >= 20.0 for v in loops.values()),
       "; ".join(f"{vn} loops of free edges {', '.join(f'{x:.0f}' for x in v)} mm" for vn, v in loops.items()))
    face_loc = {vn: Locator(Pd[face_nodes[vn]]) for vn in ("LV", "RV")}
    face_xyz = Pd[fgid - 1]          # what the solver reads: GlobalNodeID - 1 into the mesh's coordinates
    say(f"  face: {len(ftri):,} triangles (LV {int((fven == 1).sum()):,}, RV {int((fven == 2).sum()):,}), "
        f"{len(fP):,} nodes")

    # ---- seeds
    summary = []
    for seed in seeds:
        d = os.path.join(a.out, f"seed{seed:02d}")
        say(f"\n==== seed {seed} ({d})")
        nj = json.load(open(os.path.join(d, "network.json")))
        for f, m in nj["files_md5"].items():
            ok(f"{f} unchanged since written", file_md5(os.path.join(d, f)) == m)

        # network
        net = reader(os.path.join(d, "purkinje.vtu"))
        X = vtk_to_numpy(net.GetPoints().GetData()).astype(float)
        N = len(X)
        types = np.array([net.GetCellType(i) for i in range(net.GetNumberOfCells())])
        conn = vtk_to_numpy(net.GetCells().GetConnectivityArray()).astype(np.int64)
        offs = vtk_to_numpy(net.GetCells().GetOffsetsArray()).astype(np.int64)
        ok("line cells only", (types == vtk.VTK_LINE).all() and (np.diff(offs) == 2).all(), f"{len(types):,} cells")
        E = conn.reshape(-1, 2)
        gid = vtk_to_numpy(net.GetPointData().GetArray("GlobalNodeID")).astype(np.int64)
        ok("GlobalNodeID 1..N", np.array_equal(gid, np.arange(1, N + 1)), f"N = {N:,}")
        ok("no other array on the solver's network", net.GetPointData().GetNumberOfArrays() == 1 and
           net.GetCellData().GetNumberOfArrays() == 0)
        q = np.round(X / 1e-6).astype(np.int64)
        ok("no two nodes at one place", len(np.unique(q, axis=0)) == N)
        L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
        deg = np.bincount(E.ravel(), minlength=N)
        band = ((L >= 0.75 * e) & (L <= 1.25 * e)).mean()
        ok("element lengths", L.min() >= 0.1 * e and L.max() <= 1.5 * e and abs(np.median(L) - e) < 0.05 * e and
           band >= 0.95, f"min {L.min():.3f}, median {np.median(L):.3f}, max {L.max():.3f} mm (allowed "
           f"{0.1 * e:g}-{1.5 * e:g}); {100 * band:.1f}% within {0.75 * e:g}-{1.25 * e:g} mm")

        # trees
        uf = UnionFind(N)
        loops = sum(0 if uf.union(int(p), int(r)) else 1 for p, r in E)
        comp = np.array([uf.find(i) for i in range(N)])
        ncomp = len(np.unique(comp))
        roots = {}
        for s in LV + RV:
            hit = np.where(np.all(X == Pd[int(site[s]["node"])], axis=1))[0]
            roots[s] = int(hit[0]) if len(hit) == 1 else -1
        ok("five roots at their sites' nodes", all(r >= 0 for r in roots.values()),
           ", ".join(f"{s} node {r + 1}" for s, r in roots.items()))
        ok("no loops, one piece per root", loops == 0 and ncomp == 5 and len(E) == N - 5 and
           len({comp[r] for r in roots.values()}) == 5, f"{ncomp} pieces, {len(E):,} elements, {N:,} nodes")
        ok("roots are ends", all(deg[r] == 1 for r in roots.values()))
        owner_site = {comp[r]: s for s, r in roots.items()}
        node_site = np.array([owner_site.get(c, "") for c in comp])
        is_lv = np.isin(node_site, LV)
        whole = (deg[E[:, 0]] != 2) & (deg[E[:, 1]] != 2)
        tipn = deg == 1
        tipn[[r for r in roots.values() if r >= 0]] = False
        terminal = tipn[E[:, 0]] | tipn[E[:, 1]]
        short, long_ = L < 0.6 * e, L > 1.25 * e
        say(f"      elements below {0.6 * e:g} mm: {int((short & whole).sum())} whole pieces of branch (too short to "
            f"divide), {int((short & ~whole & terminal).sum())} ending at a tip, "
            f"{int((short & ~whole & ~terminal).sum())} cutting a corner of the plugin's branch")
        ok("long elements are whole pieces of branch", whole[long_].all(),
           f"{int(long_.sum())} above {1.25 * e:g} mm, {int((long_ & ~whole).sum())} not whole pieces")

        # junctions
        raw = open(os.path.join(d, "purkinje_endnodes.txt")).read().split()
        ints = bool(raw) and all(t.lstrip("-").isdigit() for t in raw)
        J = np.array([int(t) for t in raw]) if ints else np.array([0])
        ends = np.where(deg == 1)[0]
        ok("junction file holds integers 1..N, no repeats", ints and J.min() >= 1 and J.max() <= N and
           len(np.unique(J)) == len(J), f"{len(J)} entries, {J.min()}..{J.max()}")
        ok("junctions = nodes with one element", set((J - 1).tolist()) == set(ends.tolist()),
           f"{len(ends)} such nodes ({len(ends) - 5} tips + 5 roots)")
        Jv = J[(J >= 1) & (J <= N)] - 1

        # coupling, as the solver pairs the end nodes with the face
        nBkd, ch, dist = solver_pairing(face_xyz, X[Jv])
        ok("solver pairing finds face nodes in every junction's block", (ch >= 0).all(),
           f"{nBkd}^3 blocks; {int((ch < 0).sum())} junctions in an empty block")
        ok("solver pairing puts each junction on its own face node", (dist == 0).all(),
           f"largest junction-to-node distance {dist.max():.3g} mm")
        ok("solver pairing uses no face node twice", len(np.unique(ch)) == len(ch))

        # tips: the plugin's tree as grown
        tr = reader(os.path.join(d, "plugin_tree.vtu"))
        Xr = vtk_to_numpy(tr.GetPoints().GetData()).astype(float)
        Er = vtk_to_numpy(tr.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 2)
        jn = vtk_to_numpy(tr.GetPointData().GetArray("junction_node")).astype(np.int64)
        degr = np.bincount(Er.ravel(), minlength=len(Xr))
        root_xyz = np.array([Pd[int(site[s]["node"])] for s in LV + RV])
        is_root_r = np.array([np.any(np.all(Xr[i] == root_xyz, axis=1)) for i in range(len(Xr))])
        tips_r = np.where((degr == 1) & ~is_root_r)[0]
        prev_r = {}
        for p, r in Er:
            if degr[p] == 1:
                prev_r[int(p)] = int(r)
            if degr[r] == 1:
                prev_r[int(r)] = int(p)
        node_at = {tuple(Pd[i].tolist()): int(i) for i in np.concatenate([face_nodes["LV"], face_nodes["RV"]])}
        jmesh = {int(i): node_at.get(tuple(X[i].tolist()), -1) for i in ends}       # junction -> face node
        jt = np.setdiff1d(ends, list(roots.values()))
        at_node = {jmesh[int(i)]: int(i) for i in jt}
        pair = np.array([at_node.get(int(jn[t]) - 1, -1) for t in tips_r])
        roots_jn = all(jn[np.where(np.all(Xr == root_xyz[k], axis=1))[0][0]] == int(site[s]["node"]) + 1
                       for k, s in enumerate(LV + RV))
        paired = len(tips_r) == len(jt) and (pair >= 0).all() and len(np.unique(pair)) == len(pair)
        ok("junction_node pairs each plugin tip with one junction", paired and roots_jn and (jn[degr != 1] == 0).all(),
           f"{len(tips_r)} tips, {len(jt)} junctions besides the roots; roots on their sites' nodes")
        pair = np.where(pair >= 0, pair, jt[0])
        moved = np.linalg.norm(X[pair] - Xr[tips_r], axis=1)
        taken = set(jmesh.values())
        adj_r = [[] for _ in range(len(Xr))]
        for p, r in Er:
            adj_r[int(p)].append(int(r))
            adj_r[int(r)].append(int(p))
        min_piece = st.get("tip_min_last_piece_mm", 0.25 * e)
        rule_ok, behind, short_, held = paired, 0, 0, 0
        for t, p, mv in zip(tips_r, pair, moved):
            vn = "LV" if is_lv[p] else "RV"
            x, xp = Xr[t], Xr[prev_r[int(t)]]
            a_, b_, back = int(t), prev_r[int(t)], 0.0         # path from the last root or branch point to xp
            while degr[b_] == 2:
                c_ = adj_r[b_][0] if adj_r[b_][0] != a_ else adj_r[b_][1]
                back += float(np.linalg.norm(Xr[b_] - Xr[c_]))
                a_, b_ = b_, c_
            own = jmesh[int(p)]
            ids = face_loc[vn].nearest_n(x, 48)
            cand = sorted(((float(np.linalg.norm(Pd[m] - x)), int(m)) for m in face_nodes[vn][ids]))
            ahead = {m: float((Pd[m] - xp) @ (x - xp)) > 0 for _, m in cand}
            long_ = {m: back + float(np.linalg.norm(Pd[m] - xp)) >= min_piece for _, m in cand}
            if mv > cand[-1][0] or float((Pd[own] - xp) @ (x - xp)) <= 0 or \
                    back + float(np.linalg.norm(Pd[own] - xp)) < min_piece:
                rule_ok = False
                continue
            m0 = cand[0][1]
            if m0 != own:
                behind += int(not ahead[m0])
                short_ += int(ahead[m0] and not long_[m0])
                held += int(ahead[m0] and long_[m0])
            for dm, m in cand:
                if dm < mv - 1e-12 and ahead[m] and long_[m] and m not in taken:
                    rule_ok = False
        tmj = nj["tips_moved_mm"]
        counts_json = (tmj["nearest_behind"], tmj.get("nearest_short", 0), tmj["nearest_taken"])
        ok("each tip on the nearest free face node ahead of its previous node with a long enough last piece",
           rule_ok and (behind, short_, held) == counts_json,
           f"moved median {np.median(moved):.3f}, max {moved.max():.3f} mm; not the nearest node: {behind} (behind), "
           f"{short_} (last piece under {min_piece:g} mm), {held} (another junction's); network.json "
           f"{', '.join(map(str, counts_json))}")
        _, ch0, d0 = solver_pairing(face_xyz, np.vstack([Xr[tips_r], root_xyz]))
        say(f"      for comparison, the solver pairing the plugin's tips where they were grown: moves them by median "
            f"{np.median(d0[:-5]):.3f}, max {d0[:-5].max():.3f} mm; {int((ch0 < 0).sum())} in an empty block; "
            f"{len(ch0) - len(np.unique(ch0))} face nodes taken twice")

        # segments: the network lies on the plugin's tree with its tips moved
        Xs = Xr.copy()
        Xs[tips_r] = X[pair]
        A, B = Xs[Er[:, 0]], Xs[Er[:, 1]]
        segL = np.linalg.norm(B - A, axis=1)
        mloc = Locator(0.5 * (A + B))
        rad = 0.5 * segL.max() + 1e-3
        off_seg = np.empty(N)
        for i in range(N):
            c = mloc.within(X[i], rad)
            off_seg[i] = point_seg_dist(X[i], A[c], B[c]).min() if c else np.inf
        ratio = L.sum() / segL.sum()
        ok("network nodes on the plugin's segments", off_seg.max() <= 1e-6, f"largest distance {off_seg.max():.2g} mm")
        ok("network cable 99-100% of the plugin tree's (tips moved)", 0.99 <= ratio <= 1 + 1e-9,
           f"{L.sum():.1f} / {segL.sum():.1f} mm = {ratio:.5f}")

        # domains
        D = np.loadtxt(os.path.join(d, "purkinje_domain.dat"), dtype=np.int64).ravel()
        stim = {float(v): int(k) for k, v in prm["domains"]["stimulus"].items()}
        netd = prm["domains"]["network"]
        expect = np.full(len(E), netd)
        adj = [[] for _ in range(N)]
        for k, (p, r) in enumerate(E):
            adj[p].append((r, k))
            adj[r].append((p, k))
        for s, r in roots.items():
            prev, cur = -1, r
            for _ in range(st["root_elements"]):
                nxt = [(nb, k) for nb, k in adj[cur] if nb != prev]
                if len(nxt) != 1:
                    break
                expect[nxt[0][1]] = stim[start[s]]
                prev, cur = cur, nxt[0][0]
        ok("one domain per element", len(D) == len(E), f"{len(D)} / {len(E)}")
        ok("domains", len(D) == len(E) and np.array_equal(D, expect), f"network {netd}; " +
           ", ".join(f"{s} {stim[start[s]]} ({start[s]:g} ms in R28's XML)" for s in LV + RV))

        # place
        dr = surf_dist(Xr)
        dn = surf_dist(X)
        keyn = deg != 2
        ok("the plugin's nodes on the heart's surface", dr.max() <= 0.01, f"largest distance {dr.max():.4f} mm")
        ok("roots, branch points and tips on the heart's surface", dn[keyn].max() <= 0.01,
           f"largest distance {dn[keyn].max():.4f} mm")
        say(f"      new nodes (on the plugin's segments): up to {dn[~keyn].max():.3f} mm from the surface, 99% within "
            f"{np.percentile(dn[~keyn], 99):.3f} mm")
        nb = bnodes[np.array([bloc.nearest(x) for x in X])]
        lv_ok = (tm[nb] <= 0.05) & (iv[nb] < 0) & ~seplab[nb]
        near_rv = np.array([np.linalg.norm(Pd[i] - Pd[rv_side[rv_loc.nearest(Pd[i])]]) <= 3.0 for i in nb])
        rv_ok = ((iv[nb] > 0) & (tm[nb] <= 0.05)) | seplab[nb] | ((iv[nb] < 0) & (tm[nb] >= 0.95) & near_rv)
        ok("LV trees on the LV cavity", lv_ok[is_lv].all(), f"{int((~lv_ok[is_lv]).sum())} of {int(is_lv.sum()):,} not")
        cls = {"RV cavity": int(((iv[nb] > 0) & (tm[nb] <= 0.05))[~is_lv].sum()),
               "labelled septal face": int(seplab[nb][~is_lv].sum()),
               "unlabelled septal strip": int(((iv[nb] < 0) & (tm[nb] >= 0.95) & ~seplab[nb] & near_rv)[~is_lv].sum())}
        ok("RV trees on the RV side", rv_ok[~is_lv].all(),
           f"{int((~rv_ok[~is_lv]).sum())} of {int((~is_lv).sum()):,} not; " + ", ".join(f"{k} {v:,}" for k, v in cls.items()))
        z0, z1 = st["z_range"]
        ok("within the z range", (zl[nb] >= z0 - 0.02).all() and (zl[nb] <= z1 + 0.02).all(),
           f"nearest surface node's uvc z {zl[nb].min():.3f}-{zl[nb].max():.3f}")

        # near-crossings (pairs of elements closer than 0.05 mm that neither share a node nor are joined by one
        # element), reported: the plugin's collision test is node-based, so its branches can pass close to each
        # other, and a moved tip's last step can run close to its sibling or a neighbouring branch. 1D elements touch
        # only through shared nodes, so these connect nothing; the network adds no geometry of its own, as its
        # nodes lie on the segments of the tree with its tips moved (checked above).
        cr = close_pairs(Xr, Er, 0.05)
        cn = close_pairs(X, E, 0.05)
        closest = lambda c: min([v[0] for v in c], default=np.inf)
        worst = closest(cn)
        say(f"      near-crossings (elements closer than 0.05 mm, neither sharing a node nor joined by one element): "
            f"the plugin's tree as grown {len(cr)} (closest {closest(cr):.3f} mm), the network {len(cn)} (closest "
            f"{worst:.3f} mm); they connect nothing")

        # coverage
        eloc2 = Locator(X[ends])
        for vn in ("LV", "RV"):
            dcov = np.array([np.linalg.norm(Pd[i] - X[ends[eloc2.nearest(Pd[i])]]) for i in face_nodes[vn]])
            rec = nj["coverage_mm"][vn]["all"]
            same = all(abs(v1 - v2) < 1e-6 for v1, v2 in ((np.median(dcov), rec["median"]),
                                                         (np.percentile(dcov, 95), rec["p95"]), (dcov.max(), rec["max"])))
            ok(f"{vn} coverage as reported", same, f"median {np.median(dcov):.2f}, 95% {np.percentile(dcov, 95):.2f}, "
                                                   f"max {dcov.max():.2f} mm")
        summary.append((seed, N, len(J), L.min(), worst, dn.max(), moved.max(), d0[:-5].max()))

    say("\nSummary")
    say("  (mm)  seed   nodes  junctions  shortest element  closest near-crossing  new node from surface  "
        "tip moved  solver would move it")
    for s, n_, j, lm, w, ds, mv, d0m in summary:
        say(f"        {s:4d} {n_:7d} {j:10d} {lm:17.3f} {w:22.3f} {ds:22.3f} {mv:10.3f} {d0m:20.3f}")
    say(f"  {'all checks passed' if not BAD else 'FAILED: ' + ', '.join(sorted(set(BAD)))}")
    with open(os.path.join(a.out, "check_purkinje_report.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
