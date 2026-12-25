"""verify_beat.py -- independent check of the full beat's ECG scoring (log.md section 14), 18 Nov 2026.

The run log's written rules (Runs_Log.xlsx, Methods), re-implemented with separate code: it does not import
virtual_test.py, analyse_new.py or make_purkinje_run.py. 12 leads from the 10 ecglead files (RA, LA, LL, RL, V1-V6;
Wilson terminal); QRS onset: the spatial ECG slope first above 5% of its peak after the first stimulus (1 ms); QRS end:
start of the first 30 ms after the slope's peak with the slope below 5%; axis from the net QRS areas of I and aVF; R/S
per precordial lead; transition: first lead with R/S >= 1; V6 q/R; T polarity by the 80% area rule over
max(200, QRS end + 50) ms to 5 ms before the end; 9 T checks; the sign of each precordial lead's first wave.
Usage: python3 verify_beat.py <folder with ecglead_1..10.txt> <Purkinje/virtual_test/virtual_ecg.npz>"""
import os
import sys

import numpy as np

ecg_dir, npz = sys.argv[1:3]
NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def twelve(phi):
    ra, la, ll = phi[:, 0], phi[:, 1], phi[:, 2]
    w = (ra + la + ll) / 3.0
    out = {"I": la - ra, "II": ll - ra, "III": ll - la, "aVR": ra - 0.5 * (la + ll), "aVL": la - 0.5 * (ra + ll),
           "aVF": ll - 0.5 * (ra + la)}
    for i in range(6):
        out[f"V{i + 1}"] = phi[:, 4 + i] - w
    return out


def area(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def deriv(y, x):
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    d[0] = (y[1] - y[0]) / (x[1] - x[0])
    d[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return d


def first_wave(x, frac=0.05):
    """sign of the first excursion beyond frac of the lead's largest QRS deflection"""
    a = np.abs(x).max()
    k = np.where(np.abs(x) > frac * a)[0][0]
    return "+" if x[k] > 0 else "-"


def score(t, L, t0=1.0):
    sv = np.sqrt(sum(deriv(L[k], t) ** 2 for k in NAMES))
    win = (t >= t0) & (t <= 300.0)
    thr = 0.05 * sv[win].max()
    on = t[np.argmax(win & (sv > thr))]
    kpk = np.argmax(np.where(win, sv, -np.inf))
    step = np.median(np.diff(t))
    need = int(round(30.0 / step))
    off, count = None, 0
    for k in range(kpk, len(t)):
        count = count + 1 if sv[k] < thr else 0
        if count >= need:
            off = t[k - need + 1]
            break
    q = (t >= on) & (t <= off)
    axis = np.degrees(np.arctan2(area(L["aVF"][q], t[q]), area(L["I"][q], t[q])))
    rs = {k: L[k][q].max() / max(-L[k][q].min(), 1e-12) for k in ("V1", "V2", "V3", "V4", "V5", "V6")}
    trans = next((k for k in rs if rs[k] >= 1.0), "none")
    x6 = L["V6"][q]
    i6 = np.argmax(x6)
    q6 = max(0.0, -x6[:i6].min()) / x6.max() if i6 > 0 else 0.0
    tw = (t >= max(200.0, off + 50.0)) & (t <= t[-1] - 5.0)
    pol = {}
    for k in NAMES:
        pos = area(np.clip(L[k][tw], 0, None), t[tw])
        neg = area(np.clip(-L[k][tw], 0, None), t[tw])
        pol[k] = "up" if pos >= 0.8 * (pos + neg) else "inv" if neg >= 0.8 * (pos + neg) else "biph"
    tchk = sum(pol[k] == "up" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6")) + (pol["aVR"] == "inv")
    starts = {k: first_wave(L[k][q]) for k in ("V1", "V2", "V3", "V4", "V5", "V6")}
    return dict(on=on, off=off, qrs=off - on, axis=axis, rs=rs, trans=trans, q6=q6, tchk=tchk,
                bad_t=[f"{k} {pol[k]}" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6") if pol[k] != "up"]
                + ([f"aVR {pol['aVR']}"] if pol["aVR"] != "inv" else []),
                starts=starts)


def show(name, s):
    crit = dict(qrs=60 <= s["qrs"] <= 100, axis=-30 <= s["axis"] <= 90, v1=s["rs"]["V1"] < 1,
                trans=s["trans"] in ("V3", "V4"), q6=s["q6"] < 0.25, t=s["tchk"] == 9)
    print(f"{name}: QRS {s['qrs']:.1f} ms (on {s['on']:.1f}, off {s['off']:.1f}); axis {s['axis']:.0f}; "
          f"R/S V1 {s['rs']['V1']:.2f}; transition {s['trans']}; V6 q/R {s['q6']:.2f}; T {s['tchk']}/9 "
          f"(not normal: {', '.join(s['bad_t']) or 'none'}); first wave "
          + " ".join(f"{k}{v}" for k, v in s["starts"].items())
          + f" | six measured criteria met: {sum(crit.values())} of 6 ({', '.join(k for k, v in crit.items() if v)})")


D = [np.loadtxt(os.path.join(ecg_dir, f"ecglead_{i}.txt"), delimiter=",") for i in range(1, 11)]
assert len({len(d) for d in D}) == 1
t = D[0][:, 0]
print(f"simulation: {len(t)} samples, {t[0]:g} to {t[-1]:g} ms, step {np.median(np.diff(t)):g} ms")
show("simulation", score(t, twelve(np.stack([d[:, 1] for d in D], 1))))
V = np.load(npz, allow_pickle=True)
cases = [str(c) for c in V["cases"]]
for c in ("seed01_cv2", "R28_measured"):
    Xc = V["X"][cases.index(c)]
    show(c, score(V["t"], {k: Xc[:, i] for i, k in enumerate(NAMES)}))
