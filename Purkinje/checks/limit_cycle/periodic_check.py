"""Independent check of limit_cycle.json (log.md section 23, initial state): one more beat from the stored final state
must return to it (a limit cycle), and that beat's APD90, computed here from the whole trace, must equal the stored
last-beat APD90. Run here on copies of your files, 6 Dec 2026 (periodic_check.log).
Usage (from SimVascular_project_files): python3 Purkinje/dev_test/limit_cycle/periodic_check.py
    Purkinje/limit_cycle/limit_cycle.json healthy_01_5pt/run_sept2"""
import json, sys, glob, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import tp06_cell as tp
J = json.load(open(sys.argv[1]))
run = sys.argv[2]
files = sorted(glob.glob(os.path.join(run, "ttp_apd_b*.xml")))
P, Z, _, _ = zip(*[tp.read_params(f) for f in files])
keys = list(P[0]); vary = [k for k in keys if len({q[k] for q in P}) > 1]
p = {k: (np.array([q[k] for q in P]) if k in vary else P[0][k]) for k in keys}
cells = [J["cells"][os.path.basename(f)] for f in files]
X = np.array([[c["states"][k] for c in cells] for k in tp.STATE])
G = np.array([[c["gates"][k] for c in cells] for k in tp.GATES])
X0, G0 = X.copy(), G.copy()
dt = 0.1; n = 10000
V = np.empty((n + 1, len(files))); V[0] = X[0]
for k in range(n):
    X, G, _ = tp.step(p, Z[0], X, G, dt, -52.0 if k < 10 else 0.0)
    V[k + 1] = X[0]
t = np.arange(n + 1) * dt
print("vars", vary)
worst = 0
for j, f in enumerate(files):
    v = V[:, j]
    i = np.argmax(v >= -20.0); tup = np.interp(-20.0, [v[i-1], v[i]], [t[i-1], t[i]])
    vr, vmax = v[0], v.max(); thr = vr + 0.1 * (vmax - vr)
    ipk = np.argmax(v); ii = ipk + np.argmax(v[ipk:] <= thr)
    trep = np.interp(thr, [v[ii], v[ii-1]], [t[ii], t[ii-1]])
    apd = trep - tup
    rel = np.max(np.abs(np.r_[X[:, j], G[:, j]] - np.r_[X0[:, j], G0[:, j]]) / (1 + np.abs(np.r_[X0[:, j], G0[:, j]])))
    dna = X[2, j] - X0[2, j]
    worst = max(worst, rel)
    print(f"{os.path.basename(f)}: APD90 here {apd:.4f} ms, stored last {cells[j]['apd90_last_ms']:.4f} ms "
          f"(diff {apd - cells[j]['apd90_last_ms']:+.2e}); one beat changes the state by at most {rel:.1e} "
          f"(|d|/(1+|x|)); Na_i {dna:+.2e} mM")
print("largest state change over one beat:", f"{worst:.1e}")
