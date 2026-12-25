#!/usr/bin/env python3
"""
count_elements.py -- independent element count of a Rodero et al. 2021 four-chamber mesh (VTK legacy ASCII, NN.vtk),
                     and of its biventricular part (tags 1 LV, 2 RV).

Written fresh for this check: plain Python + numpy, no VTK / pyvista, no code shared with the pipeline scripts.

Reports
  file: nodes, cells, cell types, every data array found (name, size, components);
  cells per tag (cell array ID, or --tag-field), with cell types per tag;
  ventricles (--tags, default 1 2): cells, tetrahedra, distinct nodes (LV, RV, shared), edge length, volume;
  the same numbers against the earlier session's build_ventricles.py report on case 01 (MATCH / DIFFER).

Usage
  python3 count_elements.py zenodo_4590294/01.vtk --out output/healthy_01/element_count_01.txt
"""
import argparse
import os
import sys
import time

import numpy as np

VTK_TYPES = {1: "vertex", 3: "line", 5: "triangle", 9: "quad", 10: "tetra", 12: "hexahedron", 13: "wedge",
             14: "pyramid"}
INT_TYPES = {"bit", "char", "unsigned_char", "short", "unsigned_short", "int", "unsigned_int", "long",
             "unsigned_long", "vtkidtype", "vtktypeint64", "vtktypeuint64"}
# the earlier session's numbers for case 01 (healthy_01_ventricles_report.txt), compared only for case 01
REFERENCE_01 = {"nodes": 493151, "cells": 2477866, "ventricle cells": 1849092, "LV cells": 1340385,
                "RV cells": 508707, "ventricle nodes": 355095}


def read_values(f, n, dtype):
    """The next n whitespace-separated values, whatever their layout over lines."""
    parts, buf, got = [], [], 0
    while got < n:
        line = f.readline()
        if not line:
            sys.exit(f"file ended after {got:,} of {n:,} values")
        tok = line.split()
        buf.extend(tok)
        got += len(tok)
        if len(buf) >= 2_000_000:
            parts.append(np.array(buf, dtype=dtype))
            buf = []
    if buf:
        parts.append(np.array(buf, dtype=dtype))
    out = np.concatenate(parts) if parts else np.empty(0, dtype)
    if len(out) != n:
        sys.exit(f"a data block ends mid-line: expected {n:,} values, read {len(out):,}")
    return out


def parse(path):
    arrays = {}
    P = raw = ctype = None
    ncells = 0
    section, nsec = "dataset", 0
    with open(path, encoding="ascii", errors="strict") as f:
        head = [f.readline() for _ in range(4)]
        if head[2].strip().upper() != "ASCII":
            sys.exit(f"not an ASCII legacy VTK file (format line: {head[2].strip()!r})")
        if "UNSTRUCTURED_GRID" not in head[3].upper():
            sys.exit(f"not an unstructured grid ({head[3].strip()!r})")
        while True:
            line = f.readline()
            if not line:
                break
            t = line.split()
            if not t:
                continue
            key = t[0].upper()
            if key == "POINTS":
                P = read_values(f, 3 * int(t[1]), np.float64).reshape(-1, 3)
            elif key == "CELLS":
                ncells = int(t[1])
                raw = read_values(f, int(t[2]), np.int64)
            elif key == "CELL_TYPES":
                ctype = read_values(f, int(t[1]), np.int64)
            elif key in ("CELL_DATA", "POINT_DATA"):
                section, nsec = ("cell" if key == "CELL_DATA" else "point"), int(t[1])
            elif key == "SCALARS":
                ncomp = int(t[3]) if len(t) > 3 else 1
                lt = f.readline().split()
                if not lt or lt[0].upper() != "LOOKUP_TABLE":
                    sys.exit(f"SCALARS {t[1]}: expected a LOOKUP_TABLE line")
                dt = np.int64 if t[2].lower() in INT_TYPES else np.float64
                arrays[(section, t[1])] = read_values(f, nsec * ncomp, dt).reshape(nsec, ncomp)
            elif key in ("VECTORS", "NORMALS"):
                arrays[(section, t[1])] = read_values(f, 3 * nsec, np.float64).reshape(nsec, 3)
            elif key == "FIELD":
                for _ in range(int(t[2])):
                    h = f.readline().split()
                    while not h:
                        h = f.readline().split()
                    name, ncomp, ntup, typ = h[0], int(h[1]), int(h[2]), h[3].lower()
                    dt = np.int64 if typ in INT_TYPES else np.float64
                    arrays[(section, name)] = read_values(f, ncomp * ntup, dt).reshape(ntup, ncomp)
            elif key == "METADATA":
                while f.readline().strip():
                    pass
            else:
                sys.exit(f"unexpected keyword {t[0]!r} in {path}")
    if P is None or raw is None or ctype is None:
        sys.exit("POINTS, CELLS or CELL_TYPES missing")
    if len(ctype) != ncells:
        sys.exit(f"CELLS says {ncells:,} cells, CELL_TYPES lists {len(ctype):,}")
    return P, raw, ctype, ncells, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("vtk")
    ap.add_argument("--tag-field", default=None, help="cell array with the labels (default: ID, elemTag or tags)")
    ap.add_argument("--tags", type=int, nargs=2, default=(1, 2), metavar=("LV", "RV"))
    ap.add_argument("--out", default=None, help="report file (default: element_count_<name>.txt here)")
    a = ap.parse_args()
    t0 = time.time()
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    P, raw, ctype, ncells, arrays = parse(a.vtk)
    npts = len(P)
    log(f"count_elements.py | {a.vtk} ({os.path.getsize(a.vtk) / 1e6:.1f} MB) | read in {time.time() - t0:.0f} s")

    log("\n1. Whole mesh")
    log(f"  nodes {npts:,}")
    log(f"  cells {ncells:,}")
    types, counts = np.unique(ctype, return_counts=True)
    for ty, c in zip(types, counts):
        log(f"    {VTK_TYPES.get(int(ty), f'type {ty}'):10s} {c:,}")
    log("  data arrays:")
    for (sec, name), arr in arrays.items():
        log(f"    {sec:7s} {name:12s} {arr.shape[0]:,} x {arr.shape[1]}")

    # cell connectivity: offsets of each cell's node list in the CELLS block
    nper = np.empty(ncells, np.int64)
    start = np.empty(ncells, np.int64)
    pos = 0
    for i in range(ncells):
        nper[i] = raw[pos]
        start[i] = pos + 1
        pos += raw[pos] + 1
    if pos != len(raw):
        sys.exit("CELLS block size does not match its node counts")
    used = np.zeros(npts, bool)
    idx = (start[:, None] + np.arange(nper.max())[None, :])
    ok = np.arange(nper.max())[None, :] < nper[:, None]
    used[raw[idx[ok]]] = True
    log(f"  nodes used by any cell: {int(used.sum()):,} ({npts - int(used.sum()):,} unused)")

    tf = a.tag_field
    if tf is None:
        tf = next((n for n in ("ID", "elemTag", "tags") if ("cell", n) in arrays), None)
    if tf is None or ("cell", tf) not in arrays:
        sys.exit(f"no cell label array found (cell arrays: {[n for s, n in arrays if s == 'cell']}); pass --tag-field")
    tag = arrays[("cell", tf)][:, 0].astype(np.int64)
    if len(tag) != ncells:
        sys.exit(f"{tf} has {len(tag):,} values for {ncells:,} cells")

    log(f"\n2. Cells per tag (cell array {tf})")
    log("    tag       cells   cell types")
    for tg in np.unique(tag):
        s = tag == tg
        ty, c = np.unique(ctype[s], return_counts=True)
        desc = ", ".join(f"{VTK_TYPES.get(int(y), y)} {n:,}" for y, n in zip(ty, c))
        log(f"    {tg:3d} {int(s.sum()):11,d}   {desc}")

    log(f"\n3. Ventricles (tags {a.tags[0]} LV, {a.tags[1]} RV)")
    lv, rv = tag == a.tags[0], tag == a.tags[1]
    ven = lv | rv
    nv = int(ven.sum())
    ntet = int((ven & (ctype == 10)).sum())
    log(f"  cells {nv:,} (LV {int(lv.sum()):,}, RV {int(rv.sum()):,}); tetrahedra {ntet:,} "
        f"({'all cells are tetrahedra' if ntet == nv else f'{nv - ntet:,} are not tetrahedra'})")
    T = raw[start[ven & (ctype == 10)][:, None] + np.arange(4)[None, :]]
    lab = tag[ven & (ctype == 10)]
    nodes_v = np.unique(T)
    nodes_lv = np.unique(T[lab == a.tags[0]])
    nodes_rv = np.unique(T[lab == a.tags[1]])
    shared = np.intersect1d(nodes_lv, nodes_rv, assume_unique=True)
    log(f"  distinct nodes {len(nodes_v):,} (LV cells touch {len(nodes_lv):,}, RV cells {len(nodes_rv):,}, "
        f"shared by both {len(shared):,})")
    x0 = P[T[:, 0]]
    vol = np.abs(np.einsum("ij,ij->i", np.cross(P[T[:, 1]] - x0, P[T[:, 2]] - x0), P[T[:, 3]] - x0)) / 6.0
    e = np.unique(np.sort(np.vstack([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)]), axis=1), axis=0)
    el = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    log(f"  edges {len(e):,}: length mean {el.mean():.2f} mm, median {np.median(el):.2f}, "
        f"5-95% {np.percentile(el, 5):.2f}-{np.percentile(el, 95):.2f} mm")
    log(f"  volume {vol.sum() / 1000:.1f} mL (LV-tagged {vol[lab == a.tags[0]].sum() / 1000:.1f}, "
        f"RV-tagged {vol[lab == a.tags[1]].sum() / 1000:.1f}); smallest tet {vol.min():.2e} mm3")
    log(f"  ventricles hold {100 * nv / ncells:.1f}% of the cells and {100 * len(nodes_v) / npts:.1f}% of the nodes")

    if os.path.basename(a.vtk) == "01.vtk":
        log("\n4. Against the earlier session's report on case 01 (healthy_01_ventricles_report.txt)")
        mine = {"nodes": npts, "cells": ncells, "ventricle cells": nv, "LV cells": int(lv.sum()),
                "RV cells": int(rv.sum()), "ventricle nodes": len(nodes_v)}
        for k, ref in REFERENCE_01.items():
            log(f"  {k:16s} here {mine[k]:>11,}   report {ref:>11,}   {'MATCH' if mine[k] == ref else 'DIFFER'}")

    log(f"\n({time.time() - t0:.0f} s)")
    out = a.out or f"element_count_{os.path.splitext(os.path.basename(a.vtk))[0]}.txt"
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
