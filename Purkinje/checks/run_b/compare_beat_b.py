"""compare_beat_b.py -- the second full beat's 12 leads against the search's prediction for its best case
(search_b_best_ecg.npz, key best) and R28 (log.md section 18), 25 Nov 2026; compare_beat.py of 18 Nov 2026 with the
prediction read from the search's file. Per lead: correlation over 0-130 ms and over the beat; the shift of the
prediction (-10 to +10 ms, 0.1 ms steps) that maximises the 0-130 ms correlation, and the correlation there; peak |QRS|
ratio; correlation with R28. Net QRS areas of I and aVF (the axis), QRS limits from verify_beat.py.
Usage: python3 compare_beat_b.py <folder with ecglead_1..10.txt> <Purkinje/virtual_test/virtual_ecg.npz>
       <Purkinje/search_b/search_b_best_ecg.npz> [out.json]"""
import json, os, sys
import numpy as np
ecg_dir, npz, best_npz = sys.argv[1:4]
N = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
D = [np.loadtxt(os.path.join(ecg_dir, f"ecglead_{i}.txt"), delimiter=",") for i in range(1, 11)]
t = D[0][:, 0]; ph = np.stack([d[:, 1] for d in D], 1)
ra, la, ll = ph[:, 0], ph[:, 1], ph[:, 2]; w = (ra + la + ll) / 3
S = np.stack([la - ra, ll - ra, ll - la, ra - (la + ll) / 2, la - (ra + ll) / 2, ll - (ra + la) / 2]
             + [ph[:, 4 + i] - w for i in range(6)], 1)
V = np.load(npz, allow_pickle=True); cases = [str(c) for c in V["cases"]]
Zb = np.load(best_npz); tv = V["t"]; R = V["X"][cases.index("R28_measured")]
assert np.allclose(Zb["t"], tv); P = Zb["best"]
assert np.allclose(tv[:len(t)], t) or len(tv) == len(t), (len(tv), len(t))
Pi = np.stack([np.interp(t, tv, P[:, k]) for k in range(12)], 1)
Ri = np.stack([np.interp(t, tv, R[:, k]) for k in range(12)], 1)
def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
q = (t >= 0) & (t <= 130); b = t >= 0
print("lead   r QRS(0-130)  r beat   best shift (ms, sim later +)  r at shift  peak |sim|/|pred| in QRS  r QRS vs R28")
shifts = np.arange(-100, 101)  # 0.1 ms steps, -10..+10 ms
out = {"leads": {}}
for k, n in enumerate(N):
    best = max(shifts, key=lambda s: corr(S[q, k], np.roll(Pi[:, k], s)[q]))
    out["leads"][n] = dict(r_qrs=corr(S[q, k], Pi[q, k]), r_beat=corr(S[b, k], Pi[b, k]), shift_ms=best / 10,
                           r_shifted=corr(S[q, k], np.roll(Pi[:, k], best)[q]),
                           peak_ratio=float(np.abs(S[q, k]).max() / np.abs(Pi[q, k]).max()), r_r28=corr(S[q, k], Ri[q, k]))
    print(f"{n:4s}  {corr(S[q, k], Pi[q, k]):8.3f}  {corr(S[b, k], Pi[b, k]):7.3f}   {best / 10:+5.1f}"
          f"                      {corr(S[q, k], np.roll(Pi[:, k], best)[q]):6.3f}      "
          f"{np.abs(S[q, k]).max() / np.abs(Pi[q, k]).max():5.2f}                 {corr(S[q, k], Ri[q, k]):6.3f}")
def qrs_area(X, on, off):
    m = (t >= on) & (t <= off)
    return [float(np.sum(0.5 * (X[m, j][1:] + X[m, j][:-1]) * np.diff(t[m]))) for j in (0, 5)]
for name, X, on, off in (("simulation", S, 19.1, 93.2), ("prediction", Pi, 20.2, 92.9), ("R28", Ri, 9.7, 77.2)):  # QRS limits: verify_beat_b.py
    aI, aF = qrs_area(X, on, off)
    out[f"area_{name}"] = dict(I=aI, aVF=aF)
    print(f"{name}: QRS net area I {aI:+.0f}, aVF {aF:+.0f} (ECG units x ms); axis {np.degrees(np.arctan2(aF, aI)):.0f}")
L = out["leads"].values()
out["summary"] = dict(shift_min=min(v["shift_ms"] for v in L), shift_max=max(v["shift_ms"] for v in L),
                      shift_median=float(np.median([v["shift_ms"] for v in L])),
                      r_shifted_min=min(v["r_shifted"] for v in L), r_shifted_max=max(v["r_shifted"] for v in L),
                      r_qrs_min=min(v["r_qrs"] for v in L), r_qrs_max=max(v["r_qrs"] for v in L),
                      r_r28_min=min(v["r_r28"] for v in L), r_r28_max=max(v["r_r28"] for v in L),
                      peak_ratio_min=min(v["peak_ratio"] for v in L), peak_ratio_max=max(v["peak_ratio"] for v in L))
print("summary: " + ", ".join(f"{k} {v:.3f}" for k, v in out["summary"].items()))
if len(sys.argv) > 4:
    json.dump(out, open(sys.argv[4], "w"), indent=1)
