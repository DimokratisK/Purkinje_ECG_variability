"""Independent check of make_purkinje_run.py measure's new path (a run made with --search): separate code for the
activation (frames read here, rest state at t = 0), the trees (connected components), the launch (run.json's start
times), the network alone shifted per tree, and the heart against the search's best case read from its own file.
args: run_folder search_activation.vtu array calibration_dir coupling.json margin_ms"""
import glob
import json
import os
import re
import sys

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtk.util.numpy_support import vtk_to_numpy as v2n

run, pred_file, pred_array, cal_dir, cj_file, margin = sys.argv[1:7]
margin = float(margin)
THR = -20.0


def rd(f):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(f)
    r.Update()
    return r.GetOutput()


rj = json.load(open(os.path.join(run, "run.json")))
netj = json.load(open(os.path.join(run, "network.json")))
cj = json.load(open(cj_file))["result"]
gn = rd(os.path.join(run, "purkinje.vtu"))
Xn = v2n(gn.GetPoints().GetData()).astype(float)
Nn = len(Xn)
E = v2n(gn.GetCells().GetConnectivityArray()).reshape(-1, 2)

# activation from the frames: rest state at t = 0, then each frame (its step number x dt)
fr = glob.glob(os.path.join(run, "*-procs", "result_*.vtu"))
fr.sort(key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))
t_prev, v_prev, act = 0.0, None, None
for f in fr:
    g = rd(f)
    t = int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * rj["dt"]
    v = v2n(g.GetPointData().GetArray("Membrane_potential")).astype(float)
    if act is None:
        P = v2n(g.GetPoints().GetData()).astype(float)
        assert np.abs(P[:Nn] - Xn).max() < 1e-4, "frame points (float32): network first"
        act = np.full(len(v), np.nan)
        v_prev = np.full(len(v), -85.0)              # resting (TP06 endocardial about -86 mV); below -20 mV
        assert not (v[:Nn] >= THR).any() or t > 0
    up = np.isnan(act) & (v_prev < THR) & (v >= THR)
    act[up] = t_prev + (THR - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
    t_prev, v_prev = t, v
T_end = t_prev
an, ah = act[:Nn], act[Nn:]
print(f"{len(fr)} frames to {T_end:g} ms; network nodes activated {np.isfinite(an).sum()}, heart {np.isfinite(ah).sum()}"
      f" (measure: heart {cj['heart_activated']})")

# trees: connected components of the network
A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(Nn, Nn))
nc, comp = connected_components(A, directed=False)
deg = np.bincount(E.ravel(), minlength=Nn)
alone = v2n(rd(os.path.join(cal_dir, f"network_D{rj['conductivity']['D']:.4f}", "network_activation.vtu"))
            .GetPointData().GetArray("activation_ms")).astype(float)
alone[alone < 0] = np.nan
a_starts = {k: v["start_ms"] for k, v in
            json.load(open(os.path.join(cal_dir, f"network_D{rj['conductivity']['D']:.4f}", "network.json")))
            ["per_site"].items()}
print(f"{nc} trees")
ok = True
for q in cj["trees"]:
    site = q["site"]
    rec = netj["per_site"][site]
    fe = [int(e) for e in rec["first_elements"]]
    nodes2 = E[fe]
    root = [n for n in np.unique(nodes2) if deg[n] == 1][0]
    shared = set(nodes2[0]) & set(nodes2[1])
    end = [n for n in np.unique(nodes2) if n != root and n not in shared][0]
    start = rj["site_starts"][site]
    launch = an[end] - start
    c = comp[root]
    m = comp == c
    sh = alone.copy()
    sh[m] += start - a_starts[site]
    due = m & (sh <= T_end - margin)
    both = m & np.isfinite(an) & np.isfinite(sh)
    d = an[both] - sh[both]
    line = (f"  {site:8s} start {start:5.1f} (alone {a_starts[site]:g}): launch {launch:.2f} (measure {q['launch_ms']:.2f});"
            f" nodes {m.sum()} ({q['nodes']}); activated {np.isfinite(an[m]).sum()} ({q['activated']}); due {due.sum()}"
            f" ({q['due']}), not activated {(due & ~np.isfinite(an)).sum()} ({q['due_not_activated']}); vs alone median "
            f"{np.median(d):+.2f} ({q['vs_alone_ms']['median']:+.2f}), max {d.max():+.2f} ({q['vs_alone_ms']['max']:+.2f})")
    print(line)
    ok &= (abs(launch - q["launch_ms"]) < 1e-6 and m.sum() == q["nodes"] and due.sum() == q["due"]
           and abs(np.median(d) - q["vs_alone_ms"]["median"]) < 1e-6)

# heart against the search's best case, read from its own file (points checked against the heart mesh)
gp = rd(pred_file)
Pp = v2n(gp.GetPoints().GetData()).astype(float)
gh = rd(os.path.join(run, "healthy01_5pt_sept.vtu"))
Ph = v2n(gh.GetPoints().GetData()).astype(float)
assert len(Pp) == len(Ph) and np.abs(Pp - Ph).max() < 1e-6, "prediction points = heart mesh points"
pr = v2n(gp.GetPointData().GetArray(pred_array)).astype(float)
pr[pr < 0] = np.nan
both = np.isfinite(ah) & np.isfinite(pr) & (pr <= T_end)
d = ah[both] - pr[both]
pb = np.isfinite(pr) & (pr <= T_end - margin)
vv = cj["vs_virtual"]
print(f"  heart vs prediction: {both.sum()} nodes ({vv['n']}); median {np.median(d):+.2f} ({vv['median']:+.2f}), 5-95% "
      f"{np.percentile(d, 5):+.2f} to {np.percentile(d, 95):+.2f} ({vv['p5']:+.2f} to {vv['p95']:+.2f}); predicted by "
      f"{T_end - margin:g} ms {pb.sum()} ({vv['predicted_by']}), activated {(pb & np.isfinite(ah)).sum()} "
      f"({vv['of_which_activated']})")
ok &= both.sum() == vv["n"] and abs(np.median(d) - vv["median"]) < 1e-6 and pb.sum() == vv["predicted_by"]
print("ALL EQUAL" if ok else "DIFFERENCES: see above")
