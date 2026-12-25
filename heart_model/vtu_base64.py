#!/usr/bin/env python3
"""
vtu_base64.py -- rewrite VTU files with their data inline (base64 inside each DataArray, no <AppendedData>
                 section), so that every ParaView can open them.

Why: ParaView/VTK builds older than VTK 9.4 that use the system libexpat (2.6 and later, or Ubuntu's patched
2.5.0-2ubuntu0.1; Ubuntu's paraview package among them) cannot read VTU files with an <AppendedData> section, raw or
base64: they stop with "Error parsing XML in stream at line N ... not well-formed (invalid token)" (Ubuntu bug
2058415, VTK issue 19258). Inline data, as in pyvista's default files and the solver mesh, is read by all of them.
The contents do not change: points, cells and every data array are written back with the same types and values,
read back and compared, and only then does the new file replace the old one.

Usage
  python vtu_base64.py healthy_01_5pt/ventricles.vtu healthy_01_5pt/ventricles_layers.vtu \\
                       healthy_01_5pt/healthy01_5pt_diag.vtu
  python vtu_base64.py --suffix _b64 FILE.vtu        (write FILE_b64.vtu and keep FILE.vtu)
"""
import argparse
import os
import sys

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def read(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"could not read {path}")
    return g


def arrays(dsa):
    out = {}
    for i in range(dsa.GetNumberOfArrays()):
        arr = dsa.GetAbstractArray(i)
        if isinstance(arr, vtk.vtkStringArray):
            out[arr.GetName()] = ("str", [arr.GetValue(k) for k in range(arr.GetNumberOfValues())])
        else:
            out[arr.GetName()] = ("num", vtk_to_numpy(arr))
    return out


def same(g1, g2):
    if g1.GetNumberOfPoints() != g2.GetNumberOfPoints() or g1.GetNumberOfCells() != g2.GetNumberOfCells():
        return False, "point or cell count"
    p1, p2 = vtk_to_numpy(g1.GetPoints().GetData()), vtk_to_numpy(g2.GetPoints().GetData())
    if p1.dtype != p2.dtype or not np.array_equal(p1, p2):
        return False, "points"
    for get in ("GetConnectivityArray", "GetOffsetsArray"):
        a1 = vtk_to_numpy(getattr(g1.GetCells(), get)()).astype(np.int64)
        a2 = vtk_to_numpy(getattr(g2.GetCells(), get)()).astype(np.int64)
        if not np.array_equal(a1, a2):
            return False, "cells"
    t1 = np.array([g1.GetCellType(i) for i in range(g1.GetNumberOfCells())])
    t2 = np.array([g2.GetCellType(i) for i in range(g2.GetNumberOfCells())])
    if not np.array_equal(t1, t2):
        return False, "cell types"
    for what in ("GetPointData", "GetCellData", "GetFieldData"):
        A1, A2 = arrays(getattr(g1, what)()), arrays(getattr(g2, what)())
        if sorted(A1) != sorted(A2):
            return False, f"{what[3:]} array names"
        for k, (kind, v1) in A1.items():
            kind2, v2 = A2[k]
            if kind != kind2:
                return False, f"array {k} type"
            if kind == "str":
                if v1 != v2:
                    return False, f"array {k}"
            elif v1.dtype != v2.dtype or not np.array_equal(v1, v2, equal_nan=np.issubdtype(v1.dtype, np.floating)):
                return False, f"array {k}"
    return True, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("files", nargs="+")
    ap.add_argument("--suffix", default=None, help="write NAME<suffix>.vtu next to each file instead of replacing it")
    a = ap.parse_args()
    bad = 0
    for path in a.files:
        g = read(path)
        out = (os.path.splitext(path)[0] + a.suffix + ".vtu") if a.suffix else path
        tmp = out + ".tmp_b64.vtu"
        w = vtk.vtkXMLUnstructuredGridWriter()
        w.SetFileName(tmp)
        w.SetInputData(g)
        w.SetCompressorTypeToZLib()
        w.SetDataModeToBinary()                  # inline base64, no <AppendedData>: readable by every ParaView
        if not w.Write():
            sys.exit(f"could not write {tmp}")
        ok, why = same(g, read(tmp))
        raw = open(tmp, "rb").read()
        ascii_only = max(raw) < 128 and b"<AppendedData" not in raw
        if ok and ascii_only:
            os.replace(tmp, out)
            print(f"{path}: rewritten with inline data -> {out} ({os.path.getsize(out) / 1e6:.0f} MB); every array "
                  "read back identical")
        else:
            os.remove(tmp)
            bad += 1
            print(f"{path}: NOT rewritten ({why or 'appended data or raw bytes left in the file'}); the original is unchanged")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
