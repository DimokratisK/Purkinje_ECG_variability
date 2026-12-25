"""Independent v_eq of a network-alone run, from network_activation.vtu and purkinje_endnodes.txt only: per tree, the
junctions (end nodes) at least 20 mm beyond the stimulus elements; T = activation minus the activation where the
stimulus elements end (path_from_stimulus = 0); v_eq = sum(p^2) / sum(p T), the least-squares speed through the origin."""
import sys
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
run = sys.argv[1]
r = vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(run + "/network_activation.vtu"); r.Update()
g = r.GetOutput()
t = vtk_to_numpy(g.GetPointData().GetArray("activation_ms")).astype(float)
p = vtk_to_numpy(g.GetPointData().GetArray("path_from_stimulus_mm")).astype(float)
gid = vtk_to_numpy(g.GetPointData().GetArray("GlobalNodeID")).astype(int)
tree_c = vtk_to_numpy(g.GetCellData().GetArray("tree")).astype(int)
conn = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 2)
tree = np.full(len(t), -1)
for k, (a, b) in enumerate(conn):
    tree[a] = tree[b] = tree_c[k]
ends = np.loadtxt(run + "/purkinje_endnodes.txt", dtype=int).ravel()
idx = {v: i for i, v in enumerate(gid)}
ends_i = np.array([idx.get(e, e) for e in ends])            # GlobalNodeID if present, else the index itself
num = den = 0.0; n = 0
for k in np.unique(tree[tree >= 0]):
    nodes = np.flatnonzero(tree == k)
    pe = nodes[np.argmin(np.abs(p[nodes]))]
    J = [j for j in ends_i if tree[j] == k and p[j] >= 20.0]
    T = t[J] - t[pe]
    num += (p[J] ** 2).sum(); den += (p[J] * T).sum(); n += len(J)
    print(f"  tree {k}: {len(J)} junctions, path at the stimulus end {p[pe]:.2e} mm, v_eq {(p[J]**2).sum() / (p[J]*T).sum():.3f} m/s")
print(f"v_eq {num / den:.6f} m/s over {n} junctions; all nodes activated: {bool((t >= 0).all())}")
