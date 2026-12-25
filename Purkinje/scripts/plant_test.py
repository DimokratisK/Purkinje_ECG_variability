#!/usr/bin/env python3
"""
plant_test.py -- does check_purkinje.py catch errors? Copies a checked output (shared files + one seed), plants one
error at a time, rewrites the recorded md5 so that only the substantive check can catch it (unless the md5 is what
is tested), runs check_purkinje.py, and reports which checks failed.

Usage (from SimVascular_project_files, after make_purkinje.py and a passing check_purkinje.py)
  python3 Purkinje/scripts/plant_test.py --out Purkinje/case01 --seed 1
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

HERE = os.path.dirname(os.path.abspath(__file__))


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def rd(path):
    r = vtk.vtkXMLUnstructuredGridReader() if path.endswith(".vtu") else vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def wr(obj, path):
    w = vtk.vtkXMLUnstructuredGridWriter() if path.endswith(".vtu") else vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(obj)
    w.SetDataModeToBinary()
    w.Write()


def set_points(obj, X):
    p = vtk.vtkPoints()
    p.SetData(numpy_to_vtk(np.ascontiguousarray(X), deep=True))
    obj.SetPoints(p)


def set_array(data, name, values, dtype=np.int32):
    a = numpy_to_vtk(np.ascontiguousarray(values, dtype=dtype), deep=True)
    a.SetName(name)
    data.RemoveArray(name)
    data.AddArray(a)


def net(d):
    g = rd(os.path.join(d, "purkinje.vtu"))
    X = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    E = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64).reshape(-1, 2)
    return g, X, E


def write_lines(path, X, E, gid):
    g = vtk.vtkUnstructuredGrid()
    set_points(g, X)
    ca = vtk.vtkCellArray()
    for p, q in E:
        ca.InsertNextCell(2, [int(p), int(q)])
    g.SetCells(vtk.VTK_LINE, ca)
    set_array(g.GetPointData(), "GlobalNodeID", gid)
    wr(g, path)


def ends_of(E, n):
    return np.where(np.bincount(E.ravel(), minlength=n) == 1)[0]


# ---- the planted errors: each edits the copy in folder r (seed folder d) and names the checks expected to fail
def p_endnodes_0based(r, d):
    J = np.loadtxt(os.path.join(d, "purkinje_endnodes.txt"), dtype=int)
    np.savetxt(os.path.join(d, "purkinje_endnodes.txt"), J - 1, fmt="%d")
    return ["junction file holds integers 1..N, no repeats", "junctions = nodes with one element"]


def p_endnodes_drop(r, d):
    J = np.loadtxt(os.path.join(d, "purkinje_endnodes.txt"), dtype=int)
    np.savetxt(os.path.join(d, "purkinje_endnodes.txt"), J[:-1], fmt="%d")
    return ["junctions = nodes with one element"]


def p_endnodes_branchpoint(r, d):
    _, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    J = list(np.loadtxt(os.path.join(d, "purkinje_endnodes.txt"), dtype=int))
    J.append(int(np.where(deg == 3)[0][0]) + 1)
    np.savetxt(os.path.join(d, "purkinje_endnodes.txt"), J, fmt="%d")
    return ["junctions = nodes with one element"]


def p_domain_root(r, d):
    D = np.loadtxt(os.path.join(d, "purkinje_domain.dat"), dtype=int)
    k = int(np.where(D == 2)[0][0])          # an LV_post root element (start 1 ms)
    D[k] = 3
    np.savetxt(os.path.join(d, "purkinje_domain.dat"), D, fmt="%d")
    return ["domains"]


def p_domain_short(r, d):
    D = np.loadtxt(os.path.join(d, "purkinje_domain.dat"), dtype=int)
    np.savetxt(os.path.join(d, "purkinje_domain.dat"), D[:-1], fmt="%d")
    return ["one domain per element", "domains"]


def p_tip_off_node(r, d):
    g, X, E = net(d)
    t = int(ends_of(E, len(X))[10])
    X[t] += np.array([0.3, 0.0, 0.0])
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["solver pairing puts each junction on its own face node"]


def p_node_off_surface(r, d):
    g, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    i = int(np.where(deg == 2)[0][100])
    X[i] += np.array([0.0, 0.0, 0.5])
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["network nodes on the plugin's segments"]


def p_two_nodes_one_place(r, d):
    g, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    i = int(np.where(deg == 2)[0][200])
    j = [q if p == i else p for p, q in E if i in (p, q)][0]
    X[i] = X[j]
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["no two nodes at one place", "element lengths"]


def p_gid_0based(r, d):
    g, X, E = net(d)
    set_array(g.GetPointData(), "GlobalNodeID", np.arange(len(X)))
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["GlobalNodeID 1..N"]


def p_loop(r, d):
    g, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    a_, b_ = np.where(deg == 2)[0][[300, 310]]
    E2 = np.vstack([E, [[a_, b_]]])
    write_lines(os.path.join(d, "purkinje.vtu"), X, E2, np.arange(1, len(X) + 1))
    D = list(np.loadtxt(os.path.join(d, "purkinje_domain.dat"), dtype=int)) + [1]
    np.savetxt(os.path.join(d, "purkinje_domain.dat"), D, fmt="%d")
    return ["no loops, one piece per root"]


def p_split_tree(r, d):
    g, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    k = int(np.where((deg[E[:, 0]] == 2) & (deg[E[:, 1]] == 2))[0][500])
    E2 = np.delete(E, k, axis=0)
    write_lines(os.path.join(d, "purkinje.vtu"), X, E2, np.arange(1, len(X) + 1))
    D = np.delete(np.loadtxt(os.path.join(d, "purkinje_domain.dat"), dtype=int), k)
    np.savetxt(os.path.join(d, "purkinje_domain.dat"), D, fmt="%d")
    return ["no loops, one piece per root"]


def p_root_moved(r, d):
    g, X, E = net(d)
    X[0] += np.array([0.2, 0.0, 0.0])          # LV_sept's root is node 1
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["five roots at their sites' nodes"]


def p_junction_node(r, d):
    tr = rd(os.path.join(d, "plugin_tree.vtu"))
    jn = vtk_to_numpy(tr.GetPointData().GetArray("junction_node")).astype(np.int64)
    t = np.where(jn > 0)[0]
    jn[t[20]], jn[t[21]] = jn[t[21]], jn[t[20]]
    set_array(tr.GetPointData(), "junction_node", jn)
    wr(tr, os.path.join(d, "plugin_tree.vtu"))
    return ["each tip on the nearest free face node ahead of its previous node with a long enough last piece",
            "network nodes on the plugin's segments"]


def p_tip_farther(r, d):
    """Move one tip (network and junction_node) to another free face node 1-2 mm away."""
    g, X, E = net(d)
    tr = rd(os.path.join(d, "plugin_tree.vtu"))
    jn = vtk_to_numpy(tr.GetPointData().GetArray("junction_node")).astype(np.int64)
    Xr = vtk_to_numpy(tr.GetPoints().GetData()).astype(float)
    mesh = rd(PARAM["inputs"]["mesh"]["path"])
    P = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    fc = rd(os.path.join(r, "endo_face.vtp"))
    fn = vtk_to_numpy(fc.GetPointData().GetArray("GlobalNodeID")).astype(np.int64) - 1
    used = set(jn[jn > 0] - 1)
    t = int(np.where(jn > 0)[0][30])
    old = jn[t] - 1
    dd = np.linalg.norm(P[fn] - P[old], axis=1)
    new = int(fn[np.where((dd > 1.0) & (dd < 2.0) & ~np.isin(fn, list(used)))[0][0]])
    i = int(np.where(np.all(X == P[old], axis=1))[0][0])
    X[i] = P[new]
    jn[t] = new + 1
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    set_array(tr.GetPointData(), "junction_node", jn)
    wr(tr, os.path.join(d, "plugin_tree.vtu"))
    del Xr
    return ["each tip on the nearest free face node ahead of its previous node with a long enough last piece"]


def p_short_element(r, d):
    """Shorten one tip's last element to 0.03 mm (the tip slides along it towards its neighbour)."""
    g, X, E = net(d)
    deg = np.bincount(E.ravel(), minlength=len(X))
    k = int(np.where((deg[E[:, 1]] == 1) & (deg[E[:, 0]] == 2))[0][40])
    p, q = E[k]
    X[q] = X[p] + (X[q] - X[p]) * (0.03 / np.linalg.norm(X[q] - X[p]))
    set_points(g, X)
    wr(g, os.path.join(d, "purkinje.vtu"))
    return ["element lengths"]


def p_face_coord(r, d):
    fc = rd(os.path.join(r, "endo_face.vtp"))
    F = vtk_to_numpy(fc.GetPoints().GetData()).copy()
    F[123] += np.float32(1e-3)
    set_points(fc, F)
    wr(fc, os.path.join(r, "endo_face.vtp"))
    return ["face points are mesh nodes"]


def p_face_gid_0based(r, d):
    fc = rd(os.path.join(r, "endo_face.vtp"))
    a = vtk_to_numpy(fc.GetPointData().GetArray("GlobalNodeID")).astype(np.int64)
    set_array(fc.GetPointData(), "GlobalNodeID", a - 1)
    wr(fc, os.path.join(r, "endo_face.vtp"))
    return ["face GlobalNodeID"]


def p_face_gel(r, d):
    fc = rd(os.path.join(r, "endo_face.vtp"))
    a = vtk_to_numpy(fc.GetCellData().GetArray("GlobalElementID")).astype(np.int64)
    a[5] += 1
    set_array(fc.GetCellData(), "GlobalElementID", a)
    wr(fc, os.path.join(r, "endo_face.vtp"))
    return ["face GlobalElementID"]


def p_face_hole(r, d):
    """Remove one triangle from the middle of the face."""
    fc = rd(os.path.join(r, "endo_face.vtp"))
    T = vtk_to_numpy(fc.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    k = len(T) // 3
    keep = np.ones(len(T), bool)
    keep[k] = False
    ca = vtk.vtkCellArray()
    for t in T[keep]:
        ca.InsertNextCell(3, [int(x) for x in t])
    fc2 = vtk.vtkPolyData()
    fc2.SetPoints(fc.GetPoints())
    fc2.SetPolys(ca)
    fc2.GetPointData().ShallowCopy(fc.GetPointData())
    for name in ("GlobalElementID", "ventricle"):
        a = vtk_to_numpy(fc.GetCellData().GetArray(name))
        set_array(fc2.GetCellData(), name, a[keep])
    wr(fc2, os.path.join(r, "endo_face.vtp"))
    return ["no small holes in the face"]


def p_plugin_md5(r, d):
    p = json.load(open(os.path.join(r, "parameters.json")))
    p["plugin"]["md5"]["Branch3D.py"] = "0" * 32
    json.dump(p, open(os.path.join(r, "parameters.json"), "w"), indent=1)
    return ["plugin version"]


def p_coverage(r, d):
    p = json.load(open(os.path.join(d, "network.json")))
    p["coverage_mm"]["LV"]["all"]["p95"] -= 0.5
    json.dump(p, open(os.path.join(d, "network.json"), "w"), indent=1)
    return ["LV coverage as reported"]


def p_md5_only(r, d):
    with open(os.path.join(d, "purkinje_domain.dat"), "a") as f:
        f.write("")
    p = json.load(open(os.path.join(d, "network.json")))
    p["files_md5"]["purkinje_domain.dat"] = "0" * 32
    json.dump(p, open(os.path.join(d, "network.json"), "w"), indent=1)
    return ["purkinje_domain.dat unchanged since written"]


PLANTS = [("clean copy", None), ("end nodes 0-based", p_endnodes_0based), ("one junction dropped", p_endnodes_drop),
          ("a branch point listed as a junction", p_endnodes_branchpoint), ("a root element's domain", p_domain_root),
          ("domain file one line short", p_domain_short), ("a tip moved off its face node", p_tip_off_node),
          ("a node moved off the plugin's segment", p_node_off_surface), ("two nodes at one place", p_two_nodes_one_place),
          ("GlobalNodeID 0-based", p_gid_0based), ("an extra element making a loop", p_loop),
          ("an element removed", p_split_tree), ("a root moved off its site", p_root_moved),
          ("junction_node of two tips swapped", p_junction_node), ("a tip on a farther face node", p_tip_farther),
          ("a 0.03 mm element", p_short_element),
          ("a face point perturbed", p_face_coord), ("face GlobalNodeID 0-based", p_face_gid_0based),
          ("face GlobalElementID off by one", p_face_gel), ("a hole in the face", p_face_hole),
          ("plugin md5 changed", p_plugin_md5),
          ("coverage misreported", p_coverage), ("a file changed after writing (md5)", p_md5_only)]
PARAM = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Purkinje/case01")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tmp", default=None, help="folder for the copies (default: the system's)")
    a = ap.parse_args()
    PARAM.update(json.load(open(os.path.join(a.out, "parameters.json"))))
    sd = f"seed{a.seed:02d}"
    rows, bad = [], 0
    for name, fn in PLANTS:
        tmp = tempfile.mkdtemp(prefix="plant_", dir=a.tmp)
        for f in ("growth_lv.vtp", "growth_rv.vtp", "endo_face.vtp", "parameters.json", "make_purkinje_report.txt"):
            shutil.copy(os.path.join(a.out, f), tmp)
        shutil.copytree(os.path.join(a.out, sd), os.path.join(tmp, sd))
        d = os.path.join(tmp, sd)
        expect = fn(tmp, d) if fn else []
        if fn not in (p_md5_only, p_plugin_md5):               # record the new md5 so only the substance is tested
            nj = json.load(open(os.path.join(d, "network.json")))
            nj["files_md5"] = {f: md5(os.path.join(d, f)) for f in nj["files_md5"]}
            json.dump(nj, open(os.path.join(d, "network.json"), "w"), indent=1)
            pj = json.load(open(os.path.join(tmp, "parameters.json")))
            pj["shared_files_md5"] = {f: md5(os.path.join(tmp, f)) for f in pj["shared_files_md5"]}
            json.dump(pj, open(os.path.join(tmp, "parameters.json"), "w"), indent=1)
        res = subprocess.run([sys.executable, os.path.join(HERE, "check_purkinje.py"), "--out", tmp, "--seeds",
                              str(a.seed)], capture_output=True, text=True)
        fails = re.findall(r"\[FAIL\] (.+?)(?::\s|$)", res.stdout, flags=re.M)
        caught = all(any(f.startswith(x) for f in fails) for x in expect) and (res.returncode != 0) == bool(expect)
        bad += not caught
        rows.append((name, "caught" if caught and expect else ("passes" if caught else "MISSED"), fails))
        print(f"{name:42s} {rows[-1][1]:7s} exit {res.returncode}; failed: {'; '.join(fails) if fails else '-'}",
              flush=True)
        if res.returncode not in (0, 1):
            print(res.stderr[-2000:])
        shutil.rmtree(tmp)
    print(f"\n{len(PLANTS) - 1} planted errors: {'all caught' if not bad else f'{bad} not as expected'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
