"""verify_activation.py -- independent check of beat's activation map (log.md section 14), 18 Nov 2026.
Separate code (does not import make_purkinje_run.py): reads beat_activation.vtu and solver frames directly; at each
frame time t, the heart nodes with V >= -20 mV must be the nodes whose activation time is <= t (no node repolarises
before 120 ms). Also recomputes the first / 50% / 99% / last heart activation from the map.
Usage: python3 verify_activation.py beat_activation.vtu result_640.vtu [result_XXX.vtu ...]"""
import sys

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def read(path):
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


A = read(sys.argv[1])
pd = A.GetPointData()
names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
act = vtk_to_numpy(pd.GetArray("activation_ms")).astype(float)
cell_mesh = vtk_to_numpy(A.GetCellData().GetArray("Mesh_ID"))
conn = vtk_to_numpy(A.GetCells().GetConnectivityArray())
offs = vtk_to_numpy(A.GetCells().GetOffsetsArray())
heart = np.zeros(A.GetNumberOfPoints(), bool)
net = np.zeros(A.GetNumberOfPoints(), bool)
for m, mask in ((1, heart), (0, net)):
    sel = np.where(cell_mesh == m)[0]
    mask[np.concatenate([conn[offs[c]:offs[c + 1]] for c in sel[:1]] + [conn[np.concatenate(
        [np.arange(offs[c], offs[c + 1]) for c in sel])]])] = True
print(f"{sys.argv[1]}: {A.GetNumberOfPoints():,} points; point arrays {names}; cells per Mesh_ID "
      f"{dict(zip(*np.unique(cell_mesh, return_counts=True)))}")
n_net = int(net.sum())
ah = act[heart]
ok = ah >= 0
print(f"network points {n_net:,}, heart points {heart.sum():,}; heart activated {ok.sum():,}")
q = np.sort(ah[ok])
print("heart activation: first {:.2f}, 50% {:.2f}, 99% {:.2f}, last {:.2f} ms".format(
    q[0], q[int(np.ceil(0.5 * len(q))) - 1], q[int(np.ceil(0.99 * len(q))) - 1], q[-1]))
XA = vtk_to_numpy(A.GetPoints().GetData())
for f in sys.argv[2:]:
    F = read(f)
    fp = F.GetPointData()
    vname = next(fp.GetArrayName(i) for i in range(fp.GetNumberOfArrays())
                 if fp.GetArrayName(i) in ("Membrane_potential", "Action_potential"))
    V = vtk_to_numpy(fp.GetArray(vname)).astype(float)
    t = F.GetFieldData().GetArray("TimeValue")
    t = float(vtk_to_numpy(t)[0]) if t is not None else float(f.split("_")[-1].split(".")[0]) * 0.1
    XF = vtk_to_numpy(F.GetPoints().GetData())
    same_pts = XF.shape == XA.shape and np.allclose(XF, XA)
    on = V[heart] >= -20.0
    early = ok & (ah <= t + 1e-9)
    print(f"{f.split('/')[-1]}: t = {t:g} ms, points match the map: {same_pts}; heart nodes >= -20 mV: "
          f"{on.sum():,} ({100 * on.mean():.2f}%); map says activated by t: {early.sum():,} ({100 * early.mean():.2f}%); "
          f"disagree: {(on != early).sum():,}")
