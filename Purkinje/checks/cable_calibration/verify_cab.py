"""Independent check of calibrate_cable.py's numbers, by other methods:
(a) cable speed from the time of steepest upstroke (max dV/dt, parabolic peak) instead of the -20 mV crossing, and a
    two-point timing (x = 20 and 60 mm); frame TimeValue against step x dt;
(b) network: path lengths by scipy Dijkstra from each root, branch points from the predecessor chain, v_eq and the
    per-tree eikonal differences recomputed from the raw frames (own -20 mV crossing code) - compared with
    network_activation.vtu and the report."""
import glob
import json
import os
import re
import sys

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from vtk.util.numpy_support import vtk_to_numpy

root = sys.argv[1]


def rd(p):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(p)
    r.Update()
    return r.GetOutput()


def frames(run):
    fr = glob.glob(os.path.join(run, "1-procs", "result_*.vtu"))
    return sorted(fr, key=lambda p: int(re.search(r"result_(\d+)", p).group(1)))


def series(run):
    fr = frames(run)
    V, T, steps = [], [], []
    for f in fr:
        g = rd(f)
        V.append(vtk_to_numpy(g.GetPointData().GetArray("Membrane_potential")).astype(float))
        T.append(float(vtk_to_numpy(g.GetFieldData().GetArray("TimeValue"))[0]))
        steps.append(int(re.search(r"result_(\d+)", f).group(1)))
    P = vtk_to_numpy(rd(fr[0]).GetPoints().GetData()).astype(float)
    return np.array(V), np.array(T), np.array(steps), P


print("(a) cables")
for name in ("check_v2", "check_v2_halfdt", "check_v3", "check_v4", "cable_D1.000"):
    run = os.path.join(root, name)
    V, T, steps, P = series(run)
    dt = float(re.search(r"<Time_step_size>\s*([\d.]+)", open(os.path.join(run, "solver.xml")).read()).group(1))
    tv_ok = np.allclose(T, steps * dt, atol=1e-9)
    x = P[:, 0]
    dV = np.diff(V, axis=0) / np.diff(T)[:, None]          # derivative between frames, at mid times
    tm = 0.5 * (T[1:] + T[:-1])
    k = np.argmax(dV, axis=0)
    k = np.clip(k, 1, len(tm) - 2)
    n = np.arange(V.shape[1])
    y0, y1, y2 = dV[k - 1, n], dV[k, n], dV[k + 1, n]
    off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    t_up = tm[k] + off * (tm[1] - tm[0])
    win = (x >= 11.0) & (x <= 70.0)
    c = np.polyfit(x[win], t_up[win], 1)
    i20, i60 = np.argmin(abs(x - 20)), np.argmin(abs(x - 60))
    print(f"  {name:16s} max-dV/dt speed {1 / c[0]:.4f} m/s; two-point 20-60 mm {40 / (t_up[i60] - t_up[i20]):.4f} "
          f"m/s; TimeValue = step x dt: {tv_ok}")

print("(b) networks")
rep = json.load(open(os.path.join(root, "calibration.json")))["measure"]["networks"]
for r in rep:
    run = os.path.join(root, r["name"])
    g = rd(os.path.join(run, "purkinje.vtu"))
    X = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    E = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 2).astype(int)
    dom = np.loadtxt(os.path.join(run, "purkinje_domain.dat"), dtype=int)
    info = json.load(open(os.path.join(run, "network.json")))
    n = len(X)
    L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    G = coo_matrix((np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    deg = np.bincount(E.ravel(), minlength=n)
    V, T, steps, Pf = series(run)
    assert np.abs(Pf - X).max() < 1e-3
    # own activation: first up-crossing of -20 mV
    thr = -20.0
    act = np.full(n, np.nan)
    above = V >= thr
    first = np.argmax(above, axis=0)
    has = above.any(axis=0)
    for i in np.flatnonzero(has):
        f = first[i]
        if f == 0:
            act[i] = T[0]
        else:
            v0, v1 = V[f - 1, i], V[f, i]
            act[i] = T[f - 1] + (thr - v0) / (v1 - v0) * (T[f] - T[f - 1])
    va = rd(os.path.join(run, "network_activation.vtu"))
    a_vtu = vtk_to_numpy(va.GetPointData().GetArray("activation_ms"))
    p_vtu = vtk_to_numpy(va.GetPointData().GetArray("path_mm"))
    b_vtu = vtk_to_numpy(va.GetPointData().GetArray("branch_points"))
    print(f"  {r['name']}: own activation vs vtu max |diff| {np.nanmax(np.abs(act - a_vtu)):.2e} ms; "
          f"not activated {int(np.isnan(act).sum())}")
    num = den = 0.0
    for site, rec in info["per_site"].items():
        fe = [int(e) for e in rec["first_elements"]]
        nodes = np.unique(E[fe].ravel())
        root_ = int(nodes[deg[nodes] == 1][0])
        dist, pred = dijkstra(G, indices=root_, return_predecessors=True)
        tree = np.flatnonzero(np.isfinite(dist))
        pe = int(nodes[np.argmax(dist[nodes])])
        # branch points strictly before each node on its path from the root
        bp = np.zeros(n, int)
        order = tree[np.argsort(dist[tree])]
        for v in order:
            u = pred[v]
            if u >= 0:
                bp[v] = bp[u] + (1 if deg[u] >= 3 else 0)
        tips = [v for v in tree if deg[v] == 1 and v != root_]
        tips = np.array(tips)
        p = dist[tips] - dist[pe]
        ok = p >= 20.0
        Tj = act[tips[ok]] - act[pe]
        num += np.sum(p[ok] ** 2)
        den += np.sum(p[ok] * Tj)
        veq = np.sum(p[ok] ** 2) / np.sum(p[ok] * Tj)
        dlt = Tj - p[ok] / 2.0
        q = next(t for t in r["trees"] if t["site"] == site)
        print(f"    {site:8s} path max {dist[tree].max():7.2f} (json {rec['path_max_mm']:7.2f}, vtu "
              f"{p_vtu[tree].max():7.2f}); |path - vtu| {np.abs(dist[tree] - p_vtu[tree]).max():.1e}; "
              f"branch pts equal: {np.array_equal(bp[tree], b_vtu[tree])}; v_eq {veq:.4f} (report "
              f"{q['v_eq']:.4f}); median vs 2 m/s {np.median(dlt):+.3f} (report {q['vs_eikonal_ms']['median']:+.3f}); "
              f"launch {act[pe] - rec['start_ms']:.3f} (report {q['launch_ms']:.3f})")
    print(f"    all trees v_eq {num / den:.4f} (report {r['v_eq']:.4f})")
