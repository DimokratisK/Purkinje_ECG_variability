"""stream_activation.py -- activation map of a run from its frames, a batch at a time (independent of
make_purkinje_run.py): first up-crossing of -20 mV, linear between frames, from a resting start at t = 0. The state
(activation so far, last frame's potential and time) is kept in a .npz between batches, so the frames can be staged,
read and deleted in turn.
Usage: python3 stream_activation.py state.npz dt_ms frame.vtu [frame.vtu ...]   (frames in order; prints progress)"""
import os
import re
import sys

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

state, dt = sys.argv[1], float(sys.argv[2])
frames = sorted(sys.argv[3:], key=lambda p: int(re.search(r"result_(\d+)\.vtu$", p).group(1)))
THR = -20.0
if os.path.isfile(state):
    Z = np.load(state)
    act, v_prev, t_prev = Z["act"], Z["v_prev"], float(Z["t_prev"])
else:
    act = v_prev = None
    t_prev = 0.0
for f in frames:
    t = int(re.search(r"result_(\d+)\.vtu$", f).group(1)) * dt
    assert t > t_prev, (t, t_prev)
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(f)
    r.Update()
    v = v2n(r.GetOutput().GetPointData().GetArray("Membrane_potential")).astype(np.float64)
    if act is None:
        act = np.full(len(v), np.nan)
        v_prev = np.full(len(v), -85.0)            # resting, below -20 mV
    up = np.isnan(act) & (v_prev < THR) & (v >= THR)
    act[up] = t_prev + (THR - v_prev[up]) / (v[up] - v_prev[up]) * (t - t_prev)
    t_prev, v_prev = t, v
    print(f"{os.path.basename(f)}: t {t:g} ms, activated {np.isfinite(act).sum()} of {len(act)}")
np.savez(state, act=act, v_prev=v_prev, t_prev=t_prev)
