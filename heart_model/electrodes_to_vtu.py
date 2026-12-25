#!/usr/bin/env python3
"""
electrodes_to_vtu.py -- turn svMultiPhysics' ECG electrode files (x/y/z_coords.dat) into VTU files for ParaView,
                        in the same mm frame as the heart mesh.

Writes  electrodes.vtu          one vertex per electrode; point data electrode_id (1..n) and name
                                (RA, LA, LL, RL, V1-V6 when there are 10 electrodes, else E1..En)
        electrodes_spheres.vtu  a small sphere per electrode (--radius mm), cell data electrode_id and name:
                                visible with the default Surface representation
Needs   the vtk Python module (installed with pyvista).

Usage
  python electrodes_to_vtu.py                                  (x/y/z_coords.dat in the current folder)
  python electrodes_to_vtu.py --dat x_coords.dat y_coords.dat z_coords.dat --radius 5 --prefix electrodes_v2

In ParaView: open the heart and both files. electrodes_spheres.vtu shows the electrodes; to label them, select
electrodes.vtu, Edit > Find Data, find points with electrode_id >= 1, and set Point Labels to "name".
"""
import argparse

import vtk

NAMES_10 = ["RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]


def read_column(path):
    with open(path, encoding="utf-8") as fh:
        return [float(s) for s in fh.read().split()]


def write(grid, path):
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(grid)
    w.SetDataModeToAscii()          # tiny files; readable in a text editor
    if not w.Write():
        raise SystemExit(f"could not write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--dat", nargs=3, default=["x_coords.dat", "y_coords.dat", "z_coords.dat"], metavar=("X", "Y", "Z"))
    ap.add_argument("--radius", type=float, default=5.0, help="sphere radius in mm (mesh units)")
    ap.add_argument("--prefix", default="electrodes")
    a = ap.parse_args()

    xs, ys, zs = (read_column(p) for p in a.dat)
    if not (len(xs) == len(ys) == len(zs)) or not xs:
        raise SystemExit(f"x/y/z files differ in length or are empty: {len(xs)}, {len(ys)}, {len(zs)}")
    n = len(xs)
    names = NAMES_10 if n == 10 else [f"E{i + 1}" for i in range(n)]

    # 1. one vertex per electrode, for labels
    pts = vtk.vtkPoints()
    cells = vtk.vtkCellArray()
    ids = vtk.vtkIntArray()
    ids.SetName("electrode_id")
    nm = vtk.vtkStringArray()
    nm.SetName("name")
    for i, (x, y, z) in enumerate(zip(xs, ys, zs)):
        pts.InsertNextPoint(x, y, z)
        cells.InsertNextCell(1)
        cells.InsertCellPoint(i)
        ids.InsertNextValue(i + 1)
        nm.InsertNextValue(names[i])
    g = vtk.vtkUnstructuredGrid()
    g.SetPoints(pts)
    g.SetCells(vtk.VTK_VERTEX, cells)
    g.GetPointData().AddArray(ids)
    g.GetPointData().AddArray(nm)
    write(g, f"{a.prefix}.vtu")

    # 2. a sphere per electrode, for display
    app = vtk.vtkAppendFilter()
    for i, (x, y, z) in enumerate(zip(xs, ys, zs)):
        s = vtk.vtkSphereSource()
        s.SetCenter(x, y, z)
        s.SetRadius(a.radius)
        s.SetThetaResolution(16)
        s.SetPhiResolution(12)
        s.Update()
        poly = s.GetOutput()
        cid = vtk.vtkIntArray()
        cid.SetName("electrode_id")
        cnm = vtk.vtkStringArray()
        cnm.SetName("name")
        for _ in range(poly.GetNumberOfCells()):
            cid.InsertNextValue(i + 1)
            cnm.InsertNextValue(names[i])
        poly.GetCellData().AddArray(cid)
        poly.GetCellData().AddArray(cnm)
        app.AddInputData(poly)
    app.Update()
    write(app.GetOutput(), f"{a.prefix}_spheres.vtu")
    print(f"{n} electrodes ({', '.join(names)}) -> {a.prefix}.vtu, {a.prefix}_spheres.vtu (radius {a.radius:g} mm)")


if __name__ == "__main__":
    main()
