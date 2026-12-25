#!/usr/bin/env python3
"""
make_purkinje.py -- grow a Purkinje network on healthy case 01 (R28's mesh) with the fractal-tree method of
                    Sahli Costabal et al. (2016), run through the SimVascular Purkinje plugin's own code, and write
                    the files svMultiPhysics needs to couple the network to the heart.

Why
  R28 stands in for the conduction system with five stimulus blocks (the MedalCare-XL fascicular sites) and a fast
  endocardial layer. This script builds the network that replaces that stand-in: Purkinje trees grown from the same
  five sites, to be started at R28's start times, with everything else of R28 unchanged (the run folder is a later
  script). Gillette et al. (2021) grow networks from these five fascicular sites; the growth rule and its settings
  are those of Sahli Costabal et al. (2016) and Alvarez-Barrientos et al. (2025). Full documentation and sources:
  Purkinje/log.md.

The network
  Growth surfaces, one sheet per ventricle, between --z-range of uvc_longitudinal (default 0.1-0.9, as R28's fast
  layer and MedalCare-XL), each the largest piece of triangles sharing edges:
    LV  boundary triangles of LV cells whose three nodes lie on the LV cavity (uvc_transmural <= 0.02, the rule of
        make_fast_layer.py) and not on the septum's RV face.
    RV  the RV cavity (boundary triangles of RV cells, three nodes uvc_transmural <= 0.02), the septum's RV face
        (boundary triangles of LV cells with uvc_transmural >= 0.98 whose outward normal first meets the RV cavity:
        a ray cast, because the septum_rv_face label leaves a gap along the RV insertion lines) and the triangles
        where the two meet.
    Holes this classification leaves inside a sheet (pieces of boundary triangles enclosed by the sheet, each of at
    most --fill-holes mm2) are filled, so that no branch stops at an artificial edge.
  Roots: the five sites of sites.csv (their nodes), LV_sept, LV_ant, LV_post on the LV sheet and RV_sept, RV_mod on
    the RV sheet. Each root's first branch points along the surface away from the top of the septum (the sheet node
    nearest uvc_longitudinal = upper z limit on the septal midline, taken as LV_sept's uvc_rotational; on the RV
    sheet, a node of the septal face).
  Growth: the plugin's Mesh, Nodes and Branch classes, unchanged, imported from --plugin; the plugin's generation loop
    (FractalTree.Fractal_Tree_3D) copied line for line, including its shuffle, which acts on a copy of the list and so
    leaves the order unchanged. --shuffle shuffles the list in place instead, as the authors' code does (fractal-tree
    62ede04, FractalTree.py line 70; Python's random, seeded with the seed), so each generation grows its branches
    in a random order (log.md section 22: the growth-order test). Each root's first branch is the plugin's first
    branch (length --branch-length, no angle, no repulsion) and, as in the plugin, grows children whether or not it
    stopped early. --first-length and --first-angle change one tree's first branch (its length, and its direction
    turned about the surface normal from 'away from the top of the septum', the plugin's Branch angle), as the
    network search, part (b), does (log.md): the counterpart of the fascicles of Alvarez-Barrientos et al. (2025).
    Without them the output is unchanged, byte for byte. A branch of length l grows int(l / --step) - 1 steps and
    stops early where it leaves the sheet or comes within l / 5 of another branch (the plugin's Branch), so a first
    branch can be shorter than asked (network.json: first_branch). The trees of one ventricle grow together, so they
    avoid each other. numpy's random generator is seeded once per network (LV grown first, then RV); that seed is the
    only source of randomness (branch lengths, which child turns which way; with --shuffle also the growth order,
    from Python's random generator, seeded with the same seed).
  Junctions (Purkinje-muscle): every tip and the five roots, written 1-based (svMultiPhysics subtracts 1 when it
    reads the file). The plugin's own end-node list is not used: it misses tips still growing at the last generation
    and lists some branch points (counted in the report). svMultiPhysics pairs each junction with the nearest node of
    the face found in the junction's own search block, merges the two into one node and gives it the heart mesh's
    coordinates (read_msh.cpp: match_faces, set_projector). So each tip is first moved here to a node of its own
    sheet: the nearest one that lies ahead of the tip's previous node (so the branch does not turn back on itself),
    that leaves the tip's last piece of branch at least a quarter of an element long (so no element collapses) and
    that no other junction holds (tips taken in order of the distance to their nearest sheet node). The network
    written is then the network the solver uses, each junction on its own node, which the solver's block-limited
    search finds at distance 0. The roots are site nodes already.
  Resampling: after the tips are moved, every piece of branch between roots, branch points and tips is divided into
    equal elements of about --element mm along the plugin's straight segments. Roots, branch points and tips keep
    their positions; the new nodes lie on the plugin's segments, as the plugin's own network is straight segments
    between points on the surface (so a new node can lie inside the cavity or the wall by a fraction of a mm where
    the surface curves; reported). The plugin's tree as grown is kept in seedNN/plugin_tree.vtu.
  Domains (one integer per element): --network-domain for the network; the first --root-elements elements from
    each root in a stimulus domain per start time (from --first-stim-domain up, in order of start time), the start
    times read from R28's XML (the domains of the five blocks, mapped to sites by sites.csv's domain_id).

Writes, in --out (default Purkinje/case01)
  growth_lv.vtp, growth_rv.vtp   the growth sheets (GlobalNodeID = R28 mesh node, 1-based; RV cell array part:
                                 0 cavity, 1 septal face, 2 where they meet, 3 holes filled)
  endo_face.vtp                  both sheets as one face of R28's mesh for the solver's projection: coordinates
                                 copied from the mesh, GlobalNodeID and GlobalElementID 1-based
  seedNN/purkinje.vtu            the network for the solver: VTK lines, GlobalNodeID 1..N
  seedNN/purkinje_domain.dat     one domain per element
  seedNN/purkinje_endnodes.txt   the junction nodes, 1-based
  seedNN/purkinje_view.vtu       for viewing: site, generation, path length, arrival time at --cv, junction, uvc
  seedNN/plugin_tree.vtu         the plugin's tree as grown, before the tips are moved and the elements resampled
                                 (cell arrays site, generation; point array junction_node: the mesh node, 1-based,
                                 each tip was moved to, 0 elsewhere)
  seedNN/network.json            the seed's numbers and the files' md5
  parameters.json                every setting, the sources, input and plugin md5, software versions
  make_purkinje_report.txt       everything printed
  purkinje_map_seedNN.png        the network of the first seed on the UVC map of each ventricle

Usage (from SimVascular_project_files; needs numpy, scipy, vtk >= 9, matplotlib unless --no-png)
  python3 Purkinje/scripts/make_purkinje.py --seeds 1-10
  python3 Purkinje/scripts/make_purkinje.py --seeds 1 --out Purkinje/case01_b \
      --first-length LV_sept=20.5 RV_mod=12 --first-angle LV_sept=-30 RV_mod=15.5     (the others: 8 mm, 0 deg)
  python3 Purkinje/scripts/make_purkinje.py --seeds 1-10 --shuffle --out Purkinje/case01_shuffled
                                                (the authors' growth order; default: the plugin's fixed order)
  python3 Purkinje/scripts/check_purkinje.py --seeds 1-10      (separate checks; check_purkinje_report.txt)
  python3 Purkinje/scripts/plant_test.py --seed 1              (optional: plants errors, all must be caught)
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
import xml.etree.ElementTree as ET
from random import shuffle
from types import SimpleNamespace
import random

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

PLUGIN_DEFAULT = ("/opt/simvascular-purkinje/legacy-plugin/usr/local/sv/svplugins/2022-07-20/Purkinje-Plugin/"
                  "2022-07-20/python/fractal-tree")
# The plugin files this script was written against (SimVascular Purkinje plugin 2022-07-20, read on 16 Nov 2026).
PLUGIN_MD5 = {"Branch3D.py": "45dd472c4cac245c355f92205418b93b",
              "FractalTree.py": "8d60793731f611d328061be248cb7950",
              "Mesh.py": "012d313fa7afc18e8d9240c8af73536d",
              "parameters.py": "25f7d1adb588461d509eee22ca738e22"}
LV_SITES = ("LV_sept", "LV_ant", "LV_post")
RV_SITES = ("RV_sept", "RV_mod")
SOURCES = {
    "method": "Sahli Costabal F, Hurtado DE, Kuhl E. Generating Purkinje networks in the human heart. J Biomech "
              "2016;49(12):2455-2465. doi:10.1016/j.jbiomech.2015.12.025",
    "settings": "Alvarez-Barrientos F, Salinas-Camus M, Pezzuto S, Sahli Costabal F. Probabilistic learning of the "
                "Purkinje network from the electrocardiogram. Med Image Anal 2025;101:103460. "
                "doi:10.1016/j.media.2025.103460",
    "networks_from_fascicular_sites": "Gillette K, Gsell MAF, Bouyssier J, et al. Automated framework for the "
                                      "inclusion of a His-Purkinje system in cardiac digital twins of ventricular "
                                      "electrophysiology. Ann Biomed Eng 2021;49(12):3143-3153",
    "sites_and_z_range": "Gillette K et al. MedalCare-XL (2023), via place_stimuli_5pt.py and make_fast_layer.py",
    "solver": "svMultiPhysics source (github.com/SimVascular/svMultiPhysics, commit fba504e): load_msh.cpp "
              "read_ndnlff subtracts 1 from each end node; one face per 1D fiber mesh; read_msh.cpp match_faces "
              "pairs each end node with the nearest face node in its search block and set_projector merges the "
              "two, the merged node keeping the heart mesh's coordinates; tests/cases/cep/cylinder_purkinje_1d3d",
}

LINES = []
FAILED = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vtu(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"could not read {path}")
    return g


def tets_of(g):
    T = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64)
    off = vtk_to_numpy(g.GetCells().GetOffsetsArray()).astype(np.int64)
    if not np.all(np.diff(off) == 4):
        sys.exit("the mesh is not purely tetrahedral")
    return T.reshape(-1, 4)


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


def save_vtp(poly, path):
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(poly)
    w.SetIdTypeToInt32()
    w.SetHeaderTypeToUInt32()
    w.SetCompressorTypeToZLib()
    w.SetDataModeToBinary()
    if not w.Write():
        sys.exit(f"could not write {path}")


def vtk_array(values, name, dtype):
    a = numpy_to_vtk(np.ascontiguousarray(values, dtype=dtype), deep=True)
    a.SetName(name)
    return a


def make_poly(points, tris, point_arrays=(), cell_arrays=(), points_dtype=np.float64):
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=points_dtype), deep=True))
    ca = vtk.vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(tris) + 1, 3, dtype=np.int64), deep=True),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(tris, dtype=np.int64).ravel(), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(ca)
    for a in point_arrays:
        pd.GetPointData().AddArray(a)
    for a in cell_arrays:
        pd.GetCellData().AddArray(a)
    return pd


def make_lines(points, lines, point_arrays=(), cell_arrays=()):
    g = vtk.vtkUnstructuredGrid()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
    g.SetPoints(pts)
    ca = vtk.vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 2 * len(lines) + 1, 2, dtype=np.int64), deep=True),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(lines, dtype=np.int64).ravel(), deep=True))
    g.SetCells(vtk.VTK_LINE, ca)
    for a in point_arrays:
        g.GetPointData().AddArray(a)
    for a in cell_arrays:
        g.GetCellData().AddArray(a)
    return g


def edge_pieces(tris):
    """Connected pieces of a set of triangles, two triangles being connected when they share an edge."""
    E = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]]), axis=1)
    tid = np.tile(np.arange(len(tris)), 3)
    _, einv = np.unique(E, axis=0, return_inverse=True)
    einv = einv.ravel()
    A = coo_matrix((np.ones(len(einv)), (tid, einv))).tocsr()
    return connected_components((A @ A.T).tocsr(), directed=False)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or min(out) < 0 or len(set(out)) != len(out):
        sys.exit(f"bad --seeds {s}")
    return out


def tri_area(P, tris):
    return 0.5 * np.linalg.norm(np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]), axis=1)


def fill_holes(BF, sel, avail, P, max_area):
    """Add to sel each piece of the boundary triangles in avail (edge-connected, not in sel) whose free edges are all
    edges of sel and whose area is at most max_area mm2: holes the classification left inside a sheet."""
    idx = np.where(avail & ~sel)[0]
    out = sel.copy()
    if len(idx) == 0:
        return out, 0, 0.0, 0.0
    tri = BF[idx]
    nc, lab = edge_pieces(tri)
    T_ = BF[sel]
    sel_edges = set(map(tuple, np.sort(np.concatenate([T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [0, 2]]]), axis=1).tolist()))
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(nc + 1))
    n, area, largest = 0, 0.0, 0.0
    for c in range(nc):
        members = order[bounds[c]:bounds[c + 1]]
        t = tri[members]
        a = float(tri_area(P, t).sum())
        if a > max_area:
            continue
        E = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), axis=1)
        u, cnt = np.unique(E, axis=0, return_counts=True)
        if all(tuple(e) in sel_edges for e in u[cnt == 1].tolist()):
            out[idx[members]] = True
            n, area, largest = n + 1, area + a, max(largest, a)
    return out, n, area, largest


def parse_site_values(items, option, lo, hi):
    """SITE=VALUE pairs (--first-length, --first-angle) into a dict; each site at most once, each value in [lo, hi]."""
    out = {}
    for it in items or []:
        if "=" not in it:
            sys.exit(f"{option}: expected SITE=VALUE, got {it!r}")
        s, v = it.split("=", 1)
        if s not in LV_SITES + RV_SITES:
            sys.exit(f"{option}: unknown site {s!r} (sites: {', '.join(LV_SITES + RV_SITES)})")
        if s in out:
            sys.exit(f"{option}: {s} given twice")
        try:
            v = float(v)
        except ValueError:
            sys.exit(f"{option}: {it!r} is not a number")
        if not lo <= v <= hi:
            sys.exit(f"{option}: {s} = {v:g} outside {lo:g} to {hi:g}")
        out[s] = v
    return out


def first_branches(a, length_mm=None, angle_deg=None):
    """Each site's first branch as (length mm, angle rad): --branch-length and 0 unless given."""
    length_mm = a.first_length_mm if length_mm is None else length_mm
    angle_deg = a.first_angle_deg if angle_deg is None else angle_deg
    return {s: (float(length_mm.get(s, a.branch_length)), float(np.radians(angle_deg.get(s, 0.0))))
            for s in LV_SITES + RV_SITES}


_B3 = None


def plugin_branch3d(plugin):
    """The plugin's Branch3D, imported on first use. Importing it starts an idle thread pool (Branch3D.py line 14);
    importing it only where networks grow keeps that pool out of a process that forks workers (search_network.py)."""
    global _B3
    if _B3 is None:
        if plugin not in sys.path:
            sys.path.insert(0, plugin)
        with contextlib.redirect_stdout(io.StringIO()):
            import Branch3D
        _B3 = Branch3D
    return _B3


# ----------------------------------------------------------------------------------------------- growth (plugin code)


def grow_ventricle(B3, mesh, roots, top, a, first_branch=None, quiet=True):
    """Grow the trees of one ventricle together. roots: list of (name, xyz) on the sheet; first_branch: name ->
    (length mm, angle rad) of the root's first branch (default --branch-length and 0).
    The plugin's Fractal_Tree_3D, with its single first branch replaced by one first branch per root; the generation
    loop below is the plugin's, line for line (FractalTree.py, 2022-07-20)."""
    L, std, lmin = a.branch_length, np.sqrt(0.2) * a.branch_length, a.branch_length / 10.0
    nodes = B3.Nodes(np.array(roots[0][1], dtype=float))
    idx = [0]
    for _, x in roots[1:]:
        idx += nodes.add_nodes([np.array(x, dtype=float)])
    branches, ien, line_br, br_root, br_gen = {}, [], [], {}, {}
    last = -1
    first = []
    for r, ((name, x), i0) in enumerate(zip(roots, idx)):
        point, tri = mesh.project_new_point(nodes.nodes[i0])
        if tri < 0:
            sys.exit(f"root {name} is not on its growth sheet")
        nrm = mesh.normals[tri]
        d = nodes.nodes[i0] - top
        d = d - np.dot(d, nrm) * nrm
        if np.linalg.norm(d) < 1e-9:
            sys.exit(f"root {name}: no direction away from the top of the septum")
        d = d / np.linalg.norm(d)
        last += 1
        Lr, th = (first_branch or {}).get(name, (L, 0.0))
        branches[last] = B3.Branch(mesh, i0, d, tri, Lr, th, 0.0, nodes, [i0], int(Lr / a.step))
        br_root[last], br_gen[last] = r, 0
        for i_n in range(len(branches[last].nodes) - 1):
            ien.append([branches[last].nodes[i_n], branches[last].nodes[i_n + 1]])
            line_br.append(last)
        first.append(last)
    branches_to_grow = list(first)      # as the plugin: its first branch grows children whether or not it stopped
    for i in range(a.generations):
        if getattr(a, "shuffle", False):
            shuffle(branches_to_grow)         # --shuffle: in place, as the authors' code (62ede04, line 70)
        else:
            shuffle(list(branches_to_grow))   # the plugin's line: shuffles a copy, so the growth order is unchanged
        new_branches_to_grow = []
        for g in branches_to_grow:
            angle = -a.branch_angle * np.random.choice([-1, 1])
            for j in range(2):
                brother_nodes = []
                brother_nodes += branches[g].nodes
                if j > 0:
                    brother_nodes += branches[last].nodes
                last += 1
                l = L + np.random.normal(0, std)
                if l < lmin:
                    l = lmin
                branches[last] = B3.Branch(mesh, branches[g].nodes[-1], branches[g].dir, branches[g].tri, l, angle,
                                           a.repulsion, nodes, brother_nodes, int(L / a.step))
                br_root[last], br_gen[last] = br_root[g], br_gen[g] + 1
                for i_n in range(len(branches[last].nodes) - 1):
                    ien.append([branches[last].nodes[i_n], branches[last].nodes[i_n + 1]])
                    line_br.append(last)
                if branches[last].growing:
                    new_branches_to_grow.append(last)
                branches[g].child[j] = last
                angle = -angle
        branches_to_grow = new_branches_to_grow
    X = np.array(nodes.nodes, dtype=float)
    ien = np.array(ien, dtype=np.int64).reshape(-1, 2)
    line_root = np.array([br_root[b] for b in line_br], dtype=np.int64)
    line_gen = np.array([br_gen[b] for b in line_br], dtype=np.int64)
    return dict(X=X, E=ien, root_idx=np.array(idx), line_root=line_root, line_gen=line_gen,
                n_branches=len(branches), still_growing=len(branches_to_grow),
                plugin_end_nodes=np.array(nodes.end_nodes, dtype=np.int64))


def move_tips(res, used, P, taken, min_piece):
    """Move each tip of one ventricle's trees onto a node of its sheet (used: the sheet's mesh nodes): the nearest one
    that lies ahead of the tip's previous node (so the branch does not turn back on itself), that leaves the tip's last
    piece of branch (from the last root or branch point) at least min_piece long (so no element collapses), and that
    no other junction holds (taken, updated). Tips are taken in order of the distance to their nearest sheet node.
    Adds to res: tips, tip_node, tip_moved, the counts tip_behind / tip_short / tip_taken of tips whose nearest node
    was refused for each reason, and Xj (the nodes with the tips moved)."""
    X, E = res["X"], res["E"]
    n = len(X)
    kd_s = cKDTree(P[used])
    deg = np.bincount(E.ravel(), minlength=n)
    adj = [[] for _ in range(n)]
    for p_, q_ in E:
        adj[int(p_)].append(int(q_))
        adj[int(q_)].append(int(p_))
    tips = np.setdiff1d(np.where(deg == 1)[0], res["root_idx"])
    prev = np.array([adj[int(t)][0] for t in tips], np.int64)
    back = np.zeros(len(tips))          # path length from the last root or branch point to the previous node
    for o, t in enumerate(tips):
        a_, b_ = int(t), int(prev[o])
        while deg[b_] == 2:
            c_ = adj[b_][0] if adj[b_][0] != a_ else adj[b_][1]
            back[o] += np.linalg.norm(X[b_] - X[c_])
            a_, b_ = b_, c_
    d1 = kd_s.query(X[tips])[0]
    target = np.full(len(tips), -1, np.int64)
    moved = np.zeros(len(tips))
    n_behind = n_short = n_taken = 0
    for o in np.argsort(d1, kind="stable"):
        x, xp = X[tips[o]], X[prev[o]]
        for k in (8, 32, 128):
            dd, ii = kd_s.query(x, k=k)
            ahead = [np.dot(P[used[i_]] - xp, x - xp) > 0 for i_ in ii]
            long_ = [back[o] + np.linalg.norm(P[used[i_]] - xp) >= min_piece for i_ in ii]
            free = [int(used[i_]) not in taken for i_ in ii]
            c = next((j for j in range(k) if ahead[j] and long_[j] and free[j]), None)
            if c is not None:
                break
        else:
            sys.exit("a tip has no free sheet node ahead of it among its 128 nearest")
        target[o], moved[o] = used[ii[c]], dd[c]
        taken.add(int(target[o]))
        if c > 0:
            n_behind += int(not ahead[0])
            n_short += int(ahead[0] and not long_[0])
            n_taken += int(ahead[0] and long_[0] and not free[0])
    res.update(tips=tips, tip_node=target, tip_moved=moved, tip_behind=n_behind, tip_short=n_short, tip_taken=n_taken)
    res["Xj"] = X.copy()
    res["Xj"][tips] = P[target]


def resample(X, E, roots, line_root, line_gen, h):
    """Divide every piece of branch between key nodes (roots, branch points, tips) into equal elements of about h mm.
    Returns the new nodes, elements, element root and generation, and the new indices of the roots."""
    n = len(X)
    adj = [[] for _ in range(n)]
    for k, (p, q) in enumerate(E):
        adj[p].append((q, k))
        adj[q].append((p, k))
    deg = np.array([len(v) for v in adj])
    key = deg != 2
    key[roots] = True
    newX, newE, eroot, egen = [], [], [], []
    new_id = {}
    interp = []                                # indices of the interpolated (new) nodes

    def nid(old):
        if old not in new_id:
            new_id[old] = len(newX)
            newX.append(X[old].copy())
        return new_id[old]

    used = np.zeros(len(E), bool)
    stack = [int(r) for r in roots]
    for r in stack:
        nid(r)
    seen = set(stack)
    while stack:
        s = stack.pop()
        for nb, k in adj[s]:
            if used[k]:
                continue
            path, edges = [s], [k]
            used[k] = True
            cur = nb
            while not key[cur]:
                nxt = [t for t in adj[cur] if t[1] != edges[-1]]
                nb2, k2 = nxt[0]
                used[k2] = True
                path.append(cur)
                edges.append(k2)
                cur = nb2
            path.append(cur)
            Pp = X[path]
            seg = np.linalg.norm(np.diff(Pp, axis=0), axis=1)
            Ltot = seg.sum()
            start = nid(path[0])
            if Ltot < 1e-9:                      # coincident key nodes: merge (reported by the caller)
                if path[-1] in new_id and new_id[path[-1]] != start:
                    sys.exit("resampling: two coincident key nodes already numbered")
                new_id[path[-1]] = start
            else:
                m = max(1, int(round(Ltot / h)))
                sc = np.concatenate([[0.0], np.cumsum(seg)])
                t = np.linspace(0.0, Ltot, m + 1)
                ids = [start]
                for tt in t[1:-1]:
                    ids.append(len(newX))
                    interp.append(len(newX))
                    newX.append(np.array([np.interp(tt, sc, Pp[:, c]) for c in range(3)]))
                ids.append(nid(path[-1]))
                for q in range(m):
                    mid = 0.5 * (t[q] + t[q + 1])
                    e_old = edges[min(int(np.searchsorted(sc, mid, side="right")) - 1, len(edges) - 1)]
                    newE.append([ids[q], ids[q + 1]])
                    eroot.append(line_root[e_old])
                    egen.append(line_gen[e_old])
            if path[-1] not in seen:
                seen.add(path[-1])
                stack.append(path[-1])
    if not used.all():
        sys.exit(f"resampling: {int((~used).sum())} elements not reached from the roots")
    return (np.array(newX), np.array(newE, dtype=np.int64), np.array(eroot), np.array(egen),
            np.array([new_id[int(r)] for r in roots]), np.array(interp, dtype=np.int64))


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--diag", default="healthy_01_5pt/healthy01_5pt_diag.vtu",
                    help="case 01's diag mesh (uvc_*, septum_rv_face, chamber)")
    ap.add_argument("--mesh", default="healthy_01_5pt/run_sept2/healthy01_5pt_sept.vtu", help="R28's solver mesh")
    ap.add_argument("--xml", default="healthy_01_5pt/run_sept2/solver_healthy01_5pt_sept.xml",
                    help="R28's solver XML (the five blocks' start times)")
    ap.add_argument("--sites", default="healthy_01_5pt/healthy01_5pt_sites.csv", help="the five sites")
    ap.add_argument("--plugin", default=PLUGIN_DEFAULT, help="the plugin's fractal-tree folder")
    ap.add_argument("--out", default="Purkinje/case01")
    ap.add_argument("--seeds", default="1", help="e.g. 1, 1-10 or 1,3,5 (default 1)")
    ap.add_argument("--z-range", type=float, nargs=2, default=(0.1, 0.9), metavar=("Z0", "Z1"))
    ap.add_argument("--fill-holes", type=float, default=25.0, metavar="MM2",
                    help="fill holes of at most this area left inside a sheet by the classification (default 25)")
    ap.add_argument("--branch-length", type=float, default=8.0, help="mean branch length, mm (default 8)")
    ap.add_argument("--branch-angle", type=float, default=0.15, help="rad (default 0.15)")
    ap.add_argument("--repulsion", type=float, default=0.1, help="the plugin's w (default 0.1)")
    ap.add_argument("--step", type=float, default=1.0, help="growth step, mm (default 1)")
    ap.add_argument("--generations", type=int, default=20, help="at most this many generations (default 20)")
    ap.add_argument("--element", type=float, default=0.5, help="element length after resampling, mm (default 0.5)")
    ap.add_argument("--cv", type=float, default=2.0, help="network speed for the arrival times in the report, m/s")
    ap.add_argument("--network-domain", type=int, default=1)
    ap.add_argument("--first-stim-domain", type=int, default=2)
    ap.add_argument("--root-elements", type=int, default=2, help="elements per root in its stimulus domain")
    ap.add_argument("--first-length", nargs="*", default=[], metavar="SITE=MM",
                    help="a tree's first-branch length, mm, 2 x --step to 100 (default --branch-length), e.g. "
                         "LV_sept=20.5 RV_mod=12")
    ap.add_argument("--first-angle", nargs="*", default=[], metavar="SITE=DEG",
                    help="a tree's first-branch direction, turned about the surface normal from 'away from the top of "
                         "the septum', degrees (default 0)")
    ap.add_argument("--shuffle", action="store_true",
                    help="grow the branches of each generation in a random order, the list shuffled in place as the "
                         "authors' code does (default: the plugin's fixed order, the order the branches were made)")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing output")
    return ap


def main():
    a = parser().parse_args()
    a.first_length_mm = parse_site_values(a.first_length, "--first-length", 2.0 * a.step, 100.0)  # >= one step
    a.first_angle_deg = parse_site_values(a.first_angle, "--first-angle", -180.0, 180.0)
    seeds = parse_seeds(a.seeds)
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    for s in seeds:
        d = os.path.join(a.out, f"seed{s:02d}")
        if os.path.exists(os.path.join(d, "purkinje.vtu")) and not a.force:
            sys.exit(f"{d} already holds a network (use --force to overwrite)")

    say("make_purkinje.py: Purkinje network for healthy case 01 (fractal tree, Sahli Costabal et al. 2016)")
    say(f"inputs: diag {a.diag} | mesh {a.mesh} | xml {a.xml} | sites {a.sites}")
    say(f"plugin: {a.plugin}")
    say(f"settings: branch {a.branch_length:g} mm (sd {np.sqrt(0.2) * a.branch_length:.3f}, min "
        f"{a.branch_length / 10:g}), angle {a.branch_angle:g} rad, repulsion {a.repulsion:g}, step {a.step:g} mm, "
        f"<= {a.generations} generations, elements {a.element:g} mm, z {a.z_range[0]:g}-{a.z_range[1]:g}, holes filled "
        f"up to {a.fill_holes:g} mm2, seeds {seeds}")
    if a.first_length_mm or a.first_angle_deg:
        say(f"first branches given (the others {a.branch_length:g} mm, 0 deg): " + ", ".join(
            f"{s} {a.first_length_mm.get(s, a.branch_length):g} mm, {a.first_angle_deg.get(s, 0.0):+g} deg"
            for s in LV_SITES + RV_SITES if s in a.first_length_mm or s in a.first_angle_deg))

    if a.shuffle:
        say("growth order: shuffled in place every generation, as the authors' code (--shuffle; default: the plugin's "
            "fixed order)")
    cx = prepare(a)
    first = first_branches(a)
    allsum = []
    for seed in seeds:
        say(f"\n==== seed {seed}")
        r = build_seed(cx, seed, os.path.join(a.out, f"seed{seed:02d}"), first)
        allsum.append(r["summary"])
        if not a.no_png and seed == seeds[0]:
            v = r["arrays"]
            draw_map(os.path.join(a.out, f"purkinje_map_seed{seed:02d}.png"), v["X"], v["E"], v["owner"],
                     v["junction"], v["names"], cx.zl, cx.rot, v["near"], cx.P, cx.site_node, a)

    # ---- across seeds
    if len(seeds) > 1:
        say("\nAcross seeds")
        say("  seed  nodes  junctions  LV cable  RV cable  LV cov 95%/max  RV cov 95%/max  LV last arrival  RV last")
        for s_ in allsum:
            lvc = sum(s_["per_site"][n]["cable_mm"] for n in LV_SITES)
            rvc = sum(s_["per_site"][n]["cable_mm"] for n in RV_SITES)
            lva = max(s_["per_site"][n]["arrival_last_ms"] for n in LV_SITES)
            rva = max(s_["per_site"][n]["arrival_last_ms"] for n in RV_SITES)
            c1, c2 = s_["coverage_mm"]["LV"]["all"], s_["coverage_mm"]["RV"]["all"]
            say(f"  {s_['seed']:4d} {s_['nodes']:6d} {s_['junctions']:9d} {lvc:9.0f} {rvc:9.0f}   {c1['p95']:5.1f} / "
                f"{c1['max']:5.1f}   {c2['p95']:5.1f} / {c2['max']:5.1f}   {lva:12.1f} {rva:9.1f}")

    custom = any(first[s] != (a.branch_length, 0.0) for s in LV_SITES + RV_SITES)   # --first-length / --first-angle
    params = dict(script="make_purkinje.py", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                  inputs={k: dict(path=v, md5=md5(v)) for k, v in (("diag", a.diag), ("mesh", a.mesh), ("xml", a.xml),
                                                                   ("sites", a.sites))},
                  plugin=dict(path=a.plugin, md5=cx.pmd5),
                  software=dict(python=platform.python_version(), numpy=np.__version__,
                                vtk=vtk.vtkVersion.GetVTKVersion()),
                  settings=dict(z_range=list(a.z_range), branch_length_mm=a.branch_length,
                                branch_length_sd_mm=float(np.sqrt(0.2) * a.branch_length),
                                branch_length_min_mm=a.branch_length / 10.0, branch_angle_rad=a.branch_angle,
                                repulsion=a.repulsion, step_mm=a.step, generations=a.generations,
                                element_mm=a.element, cv_report_m_per_s=a.cv, root_elements=a.root_elements,
                                seeds=seeds, transmural_cavity_max=0.02, transmural_outer_min=0.98, ray_mm=80.0,
                                fill_holes_max_mm2=a.fill_holes, tip_min_last_piece_mm=0.25 * a.element,
                                element_min_mm=0.1 * a.element, element_max_mm=1.5 * a.element,
                                septal_midline_rad=float(cx.phi_sep), top_lv_node=int(cx.top_lv),
                                top_rv_node=int(cx.top_rv)),
                  sites={s: dict(node=cx.site_node[s], start_ms=cx.site_start[s],
                                 domain=cx.stim_dom[cx.site_start[s]],
                                 **(dict(first_branch_mm=first[s][0], first_branch_deg=float(np.degrees(first[s][1])))
                                    if custom else {})) for s in LV_SITES + RV_SITES},
                  domains=dict(network=a.network_domain, stimulus={str(cx.stim_dom[t]): t for t in cx.times}),
                  sheets={vn: dict(triangles=int(len(cx.sheets[vn]["tri"])), nodes=int(len(cx.sheets[vn]["used"])),
                                   area_cm2=float(cx.sheets[vn]["area"] / 100), holes_filled=int(cx.holes[vn][0]),
                                   holes_filled_mm2=float(cx.holes[vn][1])) for vn in ("LV", "RV")},
                  shared_files_md5={f: md5(os.path.join(a.out, f)) for f in ("growth_lv.vtp", "growth_rv.vtp",
                                                                             "endo_face.vtp")},
                  sources=SOURCES)
    if a.shuffle:
        params["settings"]["growth_order"] = "shuffled in place every generation (--shuffle), as the authors' code"
    with open(os.path.join(a.out, "parameters.json"), "w") as f:
        json.dump(params, f, indent=1)
    say(f"\nSummary: {'all checks passed' if not FAILED else 'FAILED: ' + ', '.join(sorted(set(FAILED)))}; "
        f"{time.time() - t_start:.0f} s; wrote {a.out}")
    with open(os.path.join(a.out, "make_purkinje_report.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    sys.exit(1 if FAILED else 0)


def prepare(a):
    """Everything before the networks: the plugin's files, the meshes, sites and start times, the growth
    sheets and their files, the plugin's surface objects, the top of the septum, the domains."""
    # ---- the plugin's code, checked against the version this script was written for
    say("\nPlugin")
    pmd5 = {}
    for f, ref in PLUGIN_MD5.items():
        p = os.path.join(a.plugin, f)
        if not os.path.exists(p):
            sys.exit(f"{p} not found (is --plugin the fractal-tree folder?)")
        pmd5[f] = md5(p)
        check(f"plugin {f}", pmd5[f] == ref, f"md5 {pmd5[f]}" + ("" if pmd5[f] == ref else f" (expected {ref})"))
    if FAILED:
        sys.exit("the plugin's files differ from the version this script was written for")
    sys.path.insert(0, a.plugin)
    with contextlib.redirect_stdout(io.StringIO()):
        import Mesh as PMesh           # Branch3D: imported where the networks grow (plugin_branch3d)

    # ---- meshes
    say("\nMeshes")
    g = read_vtu(a.mesh)
    dg = read_vtu(a.diag)
    Pm_vtk = g.GetPoints().GetData()
    P = vtk_to_numpy(Pm_vtk).astype(float)
    T = tets_of(g)
    if not (np.array_equal(vtk_to_numpy(dg.GetPoints().GetData()), vtk_to_numpy(Pm_vtk)) and
            np.array_equal(tets_of(dg), T)):
        sys.exit("the diag mesh does not have the solver mesh's nodes and cells")
    pt = lambda nm: vtk_to_numpy(dg.GetPointData().GetArray(nm)).astype(float)
    zl, tm, rot = pt("uvc_longitudinal"), pt("uvc_transmural"), pt("uvc_rotational")
    sep_lab = pt("septum_rv_face") > 0.5
    chamber = vtk_to_numpy(dg.GetCellData().GetArray("chamber")).astype(int)       # 1 LV, 2 RV
    say(f"  {len(P):,} nodes, {len(T):,} tetrahedra; points stored as {Pm_vtk.GetDataTypeAsString()}")

    # ---- sites and start times
    with open(a.sites) as f:
        rows = {r["site"]: r for r in csv.DictReader(f)}
    if set(rows) != set(LV_SITES + RV_SITES):
        sys.exit(f"{a.sites} must hold exactly {LV_SITES + RV_SITES}")
    xr = ET.parse(a.xml).getroot()
    start = {}
    for dom in xr.iter("Domain"):
        st = dom.find("Stimulus")
        if st is not None:
            start[int(dom.get("id"))] = float(st.findtext("Start_time"))
    site_node, site_start = {}, {}
    for s in LV_SITES + RV_SITES:
        site_node[s] = int(rows[s]["node"])
        did = int(rows[s]["domain_id"])
        if did not in start:
            sys.exit(f"{a.xml} has no stimulus in domain {did} ({s})")
        site_start[s] = start[did]
    say("  sites (node, start time from R28's XML): " +
        ", ".join(f"{s} {site_node[s]} {site_start[s]:g} ms" for s in LV_SITES + RV_SITES))
    phi_sep = rot[site_node["LV_sept"]]

    # ---- growth sheets
    say("\nGrowth sheets")
    F = np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    own = np.tile(np.arange(len(T)), 4)
    _, inv, cnt = np.unique(np.sort(F, axis=1), axis=0, return_inverse=True, return_counts=True)
    bnd = cnt[inv.ravel()] == 1
    BF, Bown = F[bnd].copy(), own[bnd]
    fourth = T[Bown].sum(1) - BF.sum(1)
    nrm = np.cross(P[BF[:, 1]] - P[BF[:, 0]], P[BF[:, 2]] - P[BF[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, P[fourth] - P[BF[:, 0]]) > 0
    BF[flip] = BF[flip][:, [0, 2, 1]]                       # every boundary triangle oriented out of the tissue
    nrm = np.cross(P[BF[:, 1]] - P[BF[:, 0]], P[BF[:, 2]] - P[BF[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    cen = P[BF].mean(1)
    zc = zl[BF].mean(1)
    band = (zc >= a.z_range[0]) & (zc <= a.z_range[1])
    lv_cav = (chamber[Bown] == 1) & (tm[BF] <= 0.02).all(1) & ~sep_lab[BF].any(1)
    rv_cav = (chamber[Bown] == 2) & (tm[BF] <= 0.02).all(1)
    cand = (chamber[Bown] == 1) & (tm[BF] >= 0.98).all(1)
    poly_all = make_poly(P, BF)
    loc = vtk.vtkCellLocator()
    loc.SetDataSet(poly_all)
    loc.BuildLocator()
    sept_face = np.zeros(len(BF), bool)
    for i in np.where(cand)[0]:
        p0 = cen[i] + 0.01 * nrm[i]
        p1 = cen[i] + 80.0 * nrm[i]
        t_ = vtk.reference(0.0)
        x_ = [0.0, 0.0, 0.0]
        pc = [0.0, 0.0, 0.0]
        sub = vtk.reference(0)
        cid = vtk.reference(0)
        if loc.IntersectWithLine(p0, p1, 1e-6, t_, x_, pc, sub, cid) and rv_cav[int(cid)]:
            sept_face[i] = True
    on_rv = np.zeros(len(P), bool)
    on_rv[BF[rv_cav].ravel()] = True
    on_sf = np.zeros(len(P), bool)
    on_sf[BF[sept_face].ravel()] = True
    meet = (on_rv | on_sf)[BF].all(1) & ~rv_cav & ~sept_face
    labelled = sep_lab[BF].all(1)
    say(f"  septum's RV face by ray cast: {int(sept_face.sum()):,} triangles; septum_rv_face label: "
        f"{int(labelled.sum()):,}; both {int((sept_face & labelled).sum()):,}")
    sheets = {}
    lv_sel = lv_cav & band
    rv_sel = (rv_cav | sept_face | meet) & band
    lv_sel, *lv_fill = fill_holes(BF, lv_sel, band & ~rv_sel, P, a.fill_holes)
    rv_sel, *rv_fill = fill_holes(BF, rv_sel, band & ~lv_sel, P, a.fill_holes)
    holes = {"LV": lv_fill, "RV": rv_fill}
    for nm_, (n_, a_, l_) in holes.items():
        say(f"  {nm_}: {n_} hole(s) of at most {a.fill_holes:g} mm2 inside the sheet filled, {a_:.1f} mm2 in all"
            + (f" (largest {l_:.1f} mm2)" if n_ else ""))
    rv_part = np.where(rv_cav, 0, np.where(sept_face, 1, np.where(meet, 2, 3)))
    for name, sel, part in (("LV", lv_sel, None), ("RV", rv_sel, rv_part)):
        tri = BF[sel]
        owner = Bown[sel]
        prt = part[sel] if part is not None else np.zeros(len(tri), int)
        nc, lab = edge_pieces(tri)
        keep = lab == np.bincount(lab).argmax()
        ar = tri_area(P, tri)
        say(f"  {name}: {len(tri):,} triangles in {nc} piece(s); kept the largest, {int(keep.sum()):,} triangles, "
            f"{ar[keep].sum() / 100:.1f} cm2" + (f"; dropped {int((~keep).sum())} triangles, "
                                                 f"{ar[~keep].sum():.1f} mm2" if nc > 1 else ""))
        if name == "RV":
            say(f"      RV sheet parts: cavity {int((prt[keep] == 0).sum()):,}, septal face "
                f"{int((prt[keep] == 1).sum()):,}, where they meet {int((prt[keep] == 2).sum()):,}, holes filled "
                f"{int((prt[keep] == 3).sum()):,} triangles")
        sheets[name] = dict(tri=tri[keep], owner=owner[keep], part=prt[keep], area=ar[keep].sum())
    say("\nChecks of the sheets")
    for name, sites in (("LV", LV_SITES), ("RV", RV_SITES)):
        nodes_on = set(sheets[name]["tri"].ravel().tolist())
        for s in sites:
            check(f"{s} on the {name} sheet", site_node[s] in nodes_on, f"node {site_node[s]}, uvc z "
                  f"{zl[site_node[s]]:.3f}, rotational {rot[site_node[s]]:+.3f}")
    if FAILED:
        sys.exit("a site is not on its growth sheet")

    # ---- sheet files for the plugin and the solver's face
    sheet_files = {}
    for name in ("LV", "RV"):
        tri = sheets[name]["tri"]
        used = np.unique(tri)
        m = -np.ones(len(P), np.int64)
        m[used] = np.arange(len(used))
        arrays_c = [vtk_array(sheets[name]["part"], "part", np.int32)] if name == "RV" else []
        pd = make_poly(P[used], m[tri], [vtk_array(used + 1, "GlobalNodeID", np.int32)], arrays_c)
        path = os.path.join(a.out, f"growth_{name.lower()}.vtp")
        save_vtp(pd, path)
        sheet_files[name] = path
        sheets[name]["used"] = used
    ftri = np.concatenate([sheets["LV"]["tri"], sheets["RV"]["tri"]])
    fown = np.concatenate([sheets["LV"]["owner"], sheets["RV"]["owner"]])
    fven = np.concatenate([np.ones(len(sheets["LV"]["tri"])), 2 * np.ones(len(sheets["RV"]["tri"]))])
    fused = np.unique(ftri)
    fm = -np.ones(len(P), np.int64)
    fm[fused] = np.arange(len(fused))
    pts_dtype = vtk_to_numpy(Pm_vtk).dtype
    face = make_poly(vtk_to_numpy(Pm_vtk)[fused], fm[ftri],
                     [vtk_array(fused + 1, "GlobalNodeID", np.int32)],
                     [vtk_array(fown + 1, "GlobalElementID", np.int32), vtk_array(fven, "ventricle", np.int32)],
                     points_dtype=pts_dtype)
    face_path = os.path.join(a.out, "endo_face.vtp")
    save_vtp(face, face_path)
    say(f"\nendo_face.vtp: {len(ftri):,} triangles, {len(fused):,} nodes (both sheets; coordinates copied from "
        f"{a.mesh} as {pts_dtype})")

    sheet_locator = {}
    for nm in ("LV", "RV"):
        r_ = vtk.vtkXMLPolyDataReader()
        r_.SetFileName(sheet_files[nm])
        r_.Update()
        lc = vtk.vtkCellLocator()
        lc.SetDataSet(r_.GetOutput())
        lc.BuildLocator()
        sheet_locator[nm] = (lc, r_)                 # keep the reader alive with its locator
    sheet_locator = {k: v[0] for k, v in sheet_locator.items()}

    def sheet_dist(vn, pts):
        """Distance from each point to the sheet (vtkCellLocator.FindClosestPoint)."""
        cp = [0.0, 0.0, 0.0]
        cid, sid, d2 = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        out = np.empty(len(pts))
        for i, x in enumerate(pts):
            sheet_locator[vn].FindClosestPoint(x, cp, cid, sid, d2)
            out[i] = float(d2) ** 0.5
        return out

    # ---- the plugin's surface objects, and the top of the septum on each sheet
    with contextlib.redirect_stdout(io.StringIO()):
        pmesh = {nm: PMesh.Mesh(sheet_files[nm]) for nm in ("LV", "RV")}

    def top_of(used, extra=None):
        cand_n = used if extra is None else used[extra[used]]
        dphi = np.angle(np.exp(1j * (rot[cand_n] - phi_sep)))
        k = np.argmin((zl[cand_n] - a.z_range[1]) ** 2 + (dphi / np.pi) ** 2)
        return cand_n[k]
    top_lv = top_of(sheets["LV"]["used"])
    sf_nodes = np.zeros(len(P), bool)
    sf_nodes[sheets["RV"]["tri"][sheets["RV"]["part"] == 1].ravel()] = True
    top_rv = top_of(sheets["RV"]["used"], sf_nodes)
    say(f"top of the septum: LV sheet node {top_lv} (uvc z {zl[top_lv]:.3f}, rotational {rot[top_lv]:+.3f}); "
        f"RV septal face node {top_rv} (uvc z {zl[top_rv]:.3f}, rotational {rot[top_rv]:+.3f}); septal midline "
        f"{phi_sep:+.3f} rad (LV_sept)")

    # ---- domains
    times = sorted(set(site_start.values()))
    stim_dom = {t: a.first_stim_domain + i for i, t in enumerate(times)}
    if a.network_domain in stim_dom.values():
        sys.exit("--network-domain clashes with a stimulus domain")
    say("domains: network " + str(a.network_domain) + "; stimulus " +
        ", ".join(f"{stim_dom[t]} = start {t:g} ms ({', '.join(s for s in LV_SITES + RV_SITES if site_start[s] == t)})"
                  for t in times))
    return SimpleNamespace(a=a, P=P, zl=zl, rot=rot, site_node=site_node, site_start=site_start, sheets=sheets,
                           holes=holes, pmesh=pmesh, top_lv=top_lv, top_rv=top_rv, sf_nodes=sf_nodes,
                           stim_dom=stim_dom, times=times, fused=fused, sheet_dist=sheet_dist,
                           phi_sep=phi_sep, pmd5=pmd5, sheet_files=sheet_files)


def build_seed(cx, seed, outd, first=None, extras=True):
    """Grow, check and write one network (seed) into outd. first: site -> (length mm, angle rad) of its first
    branch (first_branches; default from the arguments). extras: also purkinje_view.vtu and plugin_tree.vtu.
    Returns the summary written to network.json, the checks that failed, and the arrays for the map."""
    a, P, zl, rot, site_node, site_start = cx.a, cx.P, cx.zl, cx.rot, cx.site_node, cx.site_start
    sheets, pmesh, top_lv, top_rv, sf_nodes = cx.sheets, cx.pmesh, cx.top_lv, cx.top_rv, cx.sf_nodes
    stim_dom, fused, sheet_dist = cx.stim_dom, cx.fused, cx.sheet_dist
    first = first_branches(a) if first is None else first
    B3 = plugin_branch3d(a.plugin)
    n_failed = len(FAILED)
    os.makedirs(outd, exist_ok=True)
    np.random.seed(seed)
    random.seed(seed)
    parts = []
    t0 = time.time()
    for vn, sites, top in (("LV", LV_SITES, P[top_lv]), ("RV", RV_SITES, P[top_rv])):
        roots = [(s, P[site_node[s]]) for s in sites]
        with contextlib.redirect_stdout(io.StringIO()):
            res = grow_ventricle(B3, pmesh[vn], roots, top, a, first)
        res["names"] = list(sites)
        res["vent"] = vn
        # the plugin's own end-node list against the tree's tips (for the report)
        deg = np.bincount(res["E"].ravel(), minlength=len(res["X"]))
        tips = set(np.where(deg == 1)[0].tolist()) - set(res["root_idx"].tolist())
        pe = set(res["plugin_end_nodes"].tolist())
        say(f"  {vn}: {len(res['X']):,} nodes, {len(res['E']):,} segments, {res['n_branches']:,} branches, "
            f"{len(tips)} tips; growing tips left after {a.generations} generations: {res['still_growing']}; "
            f"the plugin's end-node list: {len(pe)} entries, {len(tips - pe)} tips missing, {len(pe - tips)} "
            f"not tips")
        parts.append(res)
    t_grow = time.time() - t0

    # move each tip onto a node of its sheet (see move_tips); roots hold their site nodes
    taken = set(site_node[s] for s in LV_SITES + RV_SITES)
    for res in parts:
        move_tips(res, sheets[res["vent"]]["used"], P, taken, 0.25 * a.element)

    # resample, merge LV and RV
    Xs, Es, Er, Eg, roots_new, names, new_nodes = [], [], [], [], [], [], []
    off = 0
    raw_seg = []
    for res in parts:
        raw_seg.append(np.linalg.norm(res["X"][res["E"][:, 0]] - res["X"][res["E"][:, 1]], axis=1))
        Xn, En, er, eg, rn, newn = resample(res["Xj"], res["E"], res["root_idx"], res["line_root"],
                                            res["line_gen"], a.element)
        Xs.append(Xn)
        Es.append(En + off)
        Er.append(er + len(names))
        Eg.append(eg)
        roots_new += list(rn + off)
        new_nodes += list(newn + off)
        names += res["names"]
        off += len(Xn)
    X = np.vstack(Xs)
    E = np.vstack(Es)
    e_site = np.concatenate(Er)
    e_gen = np.concatenate(Eg)
    roots_new = np.array(roots_new)
    new_nodes = np.array(new_nodes, dtype=np.int64)
    raw_seg = np.concatenate(raw_seg)
    N = len(X)
    elen = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)

    # topology: path length from each root, owner of each node
    adj = [[] for _ in range(N)]
    for k, (p, q) in enumerate(E):
        adj[p].append((q, k))
        adj[q].append((p, k))
    deg = np.array([len(v) for v in adj])
    path = np.full(N, np.nan)
    owner = np.full(N, -1)
    first_el = {}
    for r_i, r in enumerate(roots_new):
        path[r] = 0.0
        owner[r] = r_i
        stack = [r]
        while stack:
            s = stack.pop()
            for nb, k in adj[s]:
                if owner[nb] == -1:
                    owner[nb] = r_i
                    path[nb] = path[s] + elen[k]
                    stack.append(nb)
        # the root's first elements
        els, cur, prev = [], r, -1
        while len(els) < a.root_elements:
            nxt = [(nb, k) for nb, k in adj[cur] if nb != prev]
            if len(nxt) != 1:
                break
            nb, k = nxt[0]
            els.append(k)
            prev, cur = cur, nb
        first_el[names[r_i]] = els
    first_len = {}                       # each first branch as grown: root to its first branch point (or tip)
    for r_i, r in enumerate(roots_new):
        L_, cur, prev = 0.0, r, -1
        while True:
            nxt = [(nb, k) for nb, k in adj[cur] if nb != prev]
            if len(nxt) != 1:
                break
            nb, k = nxt[0]
            L_ += float(elen[k])
            prev, cur = cur, nb
        first_len[names[r_i]] = L_
    junction = np.where(deg == 1)[0]
    dom = np.full(len(E), a.network_domain, np.int64)
    for s, els in first_el.items():
        dom[els] = stim_dom[site_start[s]]
    arrival = path / a.cv + np.array([site_start[names[o]] for o in owner])

    # distance from the sheets: the plugin's nodes, and the network's nodes (new nodes lie on the plugin's segments)
    raw_d = {res["vent"]: sheet_dist(res["vent"], res["X"]) for res in parts}
    is_new = np.zeros(N, bool)
    is_new[new_nodes] = True
    net_d = np.zeros(N)
    for vn, sites_ in (("LV", LV_SITES), ("RV", RV_SITES)):
        sel = np.isin(owner, [i for i, nm in enumerate(names) if nm in sites_])
        net_d[sel] = sheet_dist(vn, X[sel])
    fkd = cKDTree(P[fused])
    jd0, ji0 = fkd.query(X[junction])
    tip_moved = np.concatenate([res["tip_moved"] for res in parts])
    tip_behind = sum(res["tip_behind"] for res in parts)
    tip_short = sum(res["tip_short"] for res in parts)
    tip_taken = sum(res["tip_taken"] for res in parts)
    raw_cable = float(raw_seg.sum())

    # coverage: distance from the sheet's nodes to the nearest junction
    jt = cKDTree(X[junction])
    cov = {}
    for vn in ("LV", "RV"):
        used = sheets[vn]["used"]
        dj = jt.query(P[used])[0]
        groups = [("all", np.ones(len(used), bool))]
        for lo, hi, nm in ((a.z_range[0], 0.3, "apex"), (0.3, 0.6, "mid"), (0.6, a.z_range[1], "base")):
            groups.append((nm, (zl[used] >= lo) & (zl[used] < hi + (1e-9 if nm == "base" else 0))))
        if vn == "RV":
            sfu = sf_nodes[used]
            groups += [("septal face", sfu), ("free wall", ~sfu)]
        cov[vn] = {nm: dict(n=int(m.sum()), median=float(np.median(dj[m])), p95=float(np.percentile(dj[m], 95)),
                            max=float(dj[m].max())) for nm, m in groups if m.any()}

    # write
    gid = vtk_array(np.arange(1, N + 1), "GlobalNodeID", np.int32)
    save_vtu(make_lines(X, E, [gid]), os.path.join(outd, "purkinje.vtu"))
    np.savetxt(os.path.join(outd, "purkinje_domain.dat"), dom, fmt="%d")
    np.savetxt(os.path.join(outd, "purkinje_endnodes.txt"), junction + 1, fmt="%d")
    near = cKDTree(P).query(X)[1] if extras else None
    jflag = np.zeros(N, np.int32)
    jflag[junction] = 1
    if extras:
        view = make_lines(X, E,
                          [vtk_array(np.arange(1, N + 1), "GlobalNodeID", np.int32),
                           vtk_array(owner, "site", np.int32), vtk_array(path, "path_mm", np.float64),
                           vtk_array(arrival, f"arrival_ms_at_{a.cv:g}_m_per_s", np.float64),
                           vtk_array(jflag, "junction", np.int32),
                           vtk_array(zl[near], "uvc_longitudinal", np.float64),
                           vtk_array(rot[near], "uvc_rotational", np.float64)],
                          [vtk_array(e_site, "site", np.int32), vtk_array(e_gen, "generation", np.int32),
                           vtk_array(dom, "DOMAIN_ID", np.int32), vtk_array(elen, "length_mm", np.float64)])
        save_vtu(view, os.path.join(outd, "purkinje_view.vtu"))
        Er_, site_r, gen_r, jn_r = [], [], [], []
        offr, k_site = 0, 0
        for res in parts:
            Er_.append(res["E"] + offr)
            site_r.append(res["line_root"] + k_site)
            gen_r.append(res["line_gen"])
            jn = np.zeros(len(res["X"]), np.int64)
            jn[res["tips"]] = res["tip_node"] + 1
            jn[res["root_idx"]] = [site_node[s] + 1 for s in res["names"]]
            jn_r.append(jn)
            offr += len(res["X"])
            k_site += len(res["names"])
        save_vtu(make_lines(np.vstack([res["X"] for res in parts]), np.vstack(Er_),
                            [vtk_array(np.concatenate(jn_r), "junction_node", np.int32)],
                            [vtk_array(np.concatenate(site_r), "site", np.int32),
                             vtk_array(np.concatenate(gen_r), "generation", np.int32)]),
                 os.path.join(outd, "plugin_tree.vtu"))

    # numbers
    say(f"  tips moved to a sheet node: median {np.median(tip_moved):.3f} mm, max {tip_moved.max():.3f} mm; to a "
        f"farther node than the nearest: {tip_behind} (the nearest was behind the previous node), {tip_short} (it "
        f"left the last piece of branch under {0.25 * a.element:g} mm), {tip_taken} (it was another junction's)")
    say(f"  grown in {t_grow:.1f} s; resampled: {N:,} nodes, {len(E):,} elements, element length median "
        f"{np.median(elen):.3f} mm (min {elen.min():.3f}, max {elen.max():.3f}); the plugin's segments were "
        f"{np.median(raw_seg):.3f} mm (5-95% {np.percentile(raw_seg, 5):.3f}-{np.percentile(raw_seg, 95):.3f})")
    say(f"  cable {elen.sum():.0f} mm (the plugin's {raw_cable:.0f} mm, {100 * (elen.sum() / raw_cable - 1):+.2f}%); "
        f"new nodes, on the plugin's segments, up to {net_d[is_new].max():.3f} mm from the sheet "
        f"(99% within {np.percentile(net_d[is_new], 99):.3f} mm)")
    per = {}
    for i_s, nm in enumerate(names):
        sel_n = owner == i_s
        sel_e = e_site == i_s
        jn = np.intersect1d(np.where(sel_n)[0], junction)
        per[nm] = dict(nodes=int(sel_n.sum()), elements=int(sel_e.sum()), cable_mm=float(elen[sel_e].sum()),
                       junctions=int(len(jn)), path_max_mm=float(np.nanmax(path[sel_n])),
                       arrival_first_tip_ms=float(np.min(arrival[np.setdiff1d(jn, roots_new)])) if len(jn) > 1
                       else None, arrival_last_ms=float(np.nanmax(arrival[sel_n])), start_ms=site_start[nm],
                       first_elements=[int(k) for k in first_el[nm]])
        say(f"  {nm:8s} start {site_start[nm]:g} ms: {per[nm]['nodes']:5d} nodes, cable {per[nm]['cable_mm']:7.1f} mm, "
            f"{per[nm]['junctions']:4d} junctions, longest path {per[nm]['path_max_mm']:6.1f} mm -> last arrival "
            f"{per[nm]['arrival_last_ms']:5.1f} ms at {a.cv:g} m/s")
    for vn in ("LV", "RV"):
        say(f"  {vn} coverage (distance from the sheet's nodes to the nearest junction, mm): " +
            "; ".join(f"{nm} median {c['median']:.1f}, 95% {c['p95']:.1f}, max {c['max']:.1f}"
                      for nm, c in cov[vn].items()))
    say("  checks")
    ncomp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(N, N)),
                                 directed=False)[0]
    check("one tree per root", ncomp == len(roots_new) and len(E) == N - len(roots_new) and (owner >= 0).all(),
          f"{ncomp} pieces, {len(E):,} elements = {N:,} nodes - {len(roots_new)} roots")
    check("roots on their sites", all(np.array_equal(X[r], P[site_node[nm]]) for r, nm in zip(roots_new, names)),
          "each root has its site node's coordinates")
    check("roots are junctions", np.isin(roots_new, junction).all(), f"{len(junction):,} junctions incl. 5 roots")
    check("the plugin's nodes on the growth sheets", max(v.max() for v in raw_d.values()) <= 0.01,
          "farthest from its sheet: " + ", ".join(f"{k} {v.max():.4f} mm" for k, v in raw_d.items()))
    check("roots, branch points and tips on the growth sheets", net_d[~is_new].max() <= 0.01,
          f"farthest from its sheet: {net_d[~is_new].max():.4f} mm")
    check("junctions on face nodes", (jd0 == 0).all() and len(np.unique(ji0)) == len(junction),
          f"{len(junction)} junctions on {len(np.unique(ji0))} distinct nodes of endo_face.vtp")
    check("element lengths", elen.min() >= 0.1 * a.element and elen.max() <= 1.5 * a.element,
          f"{elen.min():.3f}-{elen.max():.3f} mm (allowed {0.1 * a.element:g}-{1.5 * a.element:g})")
    check("stimulus elements", all(len(v) == a.root_elements for v in first_el.values()),
          f"{a.root_elements} per root, domains " + ", ".join(f"{nm} {stim_dom[site_start[nm]]}" for nm in names))
    files = {f: md5(os.path.join(outd, f)) for f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt",
                                                     "purkinje_view.vtu", "plugin_tree.vtu")
             if extras or f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")}
    summary = dict(seed=seed, nodes=N, elements=int(len(E)), junctions=int(len(junction)),
                   element_mm=dict(median=float(np.median(elen)), min=float(elen.min()), max=float(elen.max())),
                   plugin_segment_mm=dict(median=float(np.median(raw_seg)), p5=float(np.percentile(raw_seg, 5)),
                                          p95=float(np.percentile(raw_seg, 95))),
                   grown=[dict(ventricle=r["vent"], nodes=int(len(r["X"])), segments=int(len(r["E"])),
                               branches=int(r["n_branches"]), still_growing=int(r["still_growing"])) for r in parts],
                   per_site=per, coverage_mm=cov,
                   tips_moved_mm=dict(median=float(np.median(tip_moved)), max=float(tip_moved.max()),
                                      nearest_behind=int(tip_behind), nearest_short=int(tip_short),
                                      nearest_taken=int(tip_taken)),
                   cable_mm=dict(network=float(elen.sum()), plugin=raw_cable),
                   from_sheet_mm=dict(plugin_nodes=float(max(v.max() for v in raw_d.values())),
                                      network_key_nodes=float(net_d[~is_new].max()),
                                      network_new_nodes_max=float(net_d[is_new].max()),
                                      network_new_nodes_p99=float(np.percentile(net_d[is_new], 99))),
                   files_md5=files)
    if any(first[s] != (a.branch_length, 0.0) for s in first):
        summary["first_branch"] = {s: dict(length_mm=first[s][0], angle_deg=float(np.degrees(first[s][1])),
                                        grown_mm=first_len[s]) for s in LV_SITES + RV_SITES}
        say("  first branches, asked / grown (mm) and angle (deg): " + ", ".join(
            f"{s} {first[s][0]:g} / {first_len[s]:.1f}, {np.degrees(first[s][1]):+g}" for s in LV_SITES + RV_SITES))
    if getattr(a, "shuffle", False):
        summary["growth_order"] = "shuffled"
    with open(os.path.join(outd, "network.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return dict(summary=summary, failed=FAILED[n_failed:],
                arrays=dict(X=X, E=E, owner=owner, junction=junction, names=names, near=near))


def draw_map(path, X, E, owner, junction, names, zl, rot, near, P, site_node, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z, r = zl[near], rot[near]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
    cols = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:red"]
    for ax, vn, sites in ((axs[0], "LV", LV_SITES), (axs[1], "RV", RV_SITES)):
        for i_s, nm in enumerate(names):
            if nm not in sites:
                continue
            e = E[owner[E[:, 0]] == i_s]
            ok = np.abs(r[e[:, 0]] - r[e[:, 1]]) < np.pi
            xs = np.stack([r[e[ok, 0]], r[e[ok, 1]], np.full(ok.sum(), np.nan)], 1).ravel()
            ys = np.stack([z[e[ok, 0]], z[e[ok, 1]], np.full(ok.sum(), np.nan)], 1).ravel()
            ax.plot(xs, ys, lw=0.6, color=cols[i_s], label=nm)
            j = np.intersect1d(junction, np.where(owner == i_s)[0])
            ax.plot(r[j], z[j], ".", ms=2.5, color=cols[i_s])
            ax.plot(rot[site_node[nm]], zl[site_node[nm]], "*", ms=14, color=cols[i_s], mec="k")
        for zz in a.z_range:
            ax.axhline(zz, color="k", lw=0.8, ls="--")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, 1)
        ax.set_xlabel("uvc_rotational (rad)")
        ax.set_ylabel("uvc_longitudinal (0 apex, 1 base)")
        ax.set_title(f"{vn}: trees by site (stars: sites, dots: junctions)", fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
