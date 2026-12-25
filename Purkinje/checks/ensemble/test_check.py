"""Test of calibrate_cable.py check without the solver: the run's frames are replaced by the activation times that
section 13's measure computed from his frames of the same run (network_D3.6614/network_activation.vtu, float64).
Usage: python test_check.py <scripts folder> <out> [extra check args...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import calibrate_cable as cc
from vtk.util.numpy_support import vtk_to_numpy

HIS = "Purkinje/cable_calibration_b/network_D3.6614/network_activation.vtu"
g = cc.read_vtu(HIS)
t_his = vtk_to_numpy(g.GetPointData().GetArray("activation_ms")).astype(np.float64)
assert (t_his >= 0).all(), "his run had nodes never activated"
real_frames_of = cc.frames_of


def fake_frames_of(run):
    if os.path.isdir(os.path.join(run, "1-procs")) or not os.path.basename(run).startswith("network_D"):
        return real_frames_of(run)
    if not (os.path.isfile(os.path.join(run, "FAKE_FRAMES")) or os.path.isfile(os.path.join(run, "FAKE_EIKONAL"))):
        return None, []
    return os.path.join(run, "1-procs"), ["fake"]


def fake_activation(frames, X, dt, thr):
    run = fake_activation.run
    x = cc.parse_run_xml(os.path.join(run, "solver.xml"))
    times = np.arange(1, x["steps"] // x["save"] + 1) * x["save"] * x["dt"]
    if os.path.isfile(os.path.join(run, "FAKE_EIKONAL")):          # another network: eikonal times at a speed
        v = float(open(os.path.join(run, "FAKE_EIKONAL")).read())
        net = cc.load_network(run)
        t = np.zeros(len(net["X"]))
        for tr in net["trees"]:
            nd = tr["nodes"]
            t[nd] = tr["start"] + 1.0 + (net["path"][nd] - net["path"][tr["piece_end"]]) / v
        return t, times, 0.0
    scale = float(open(os.path.join(run, "FAKE_FRAMES")).read() or 1.0)
    return t_his * scale, times, 0.0


real_measure = cc.measure_network


def measure(run, a):
    fake_activation.run = run
    return real_measure(run, a)


cc.frames_of = fake_frames_of
cc.activation = fake_activation
cc.measure_network = measure
sys.argv = ["calibrate_cable.py", "check", "--out", sys.argv[2]] + sys.argv[3:]
try:
    cc.main()
except SystemExit as e:
    print("exit:", e)
