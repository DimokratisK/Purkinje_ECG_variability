"""verify_beat_b.py -- independent check of the second full beat's ECG scoring (log.md section 18), 25 Nov 2026.

The run log's written rules, re-implemented with separate code (as dev_test/full_beat/verify_beat.py and
dev_test/search_b/verify_search_b.py): it imports neither virtual_test.py nor make_purkinje_run.py. 12 leads from the
10 ecglead files (RA, LA, LL, RL, V1-V6; Wilson terminal); QRS onset: the spatial ECG slope first above 5% of its peak
after the first stimulus; QRS end: start of the first 30 ms after the slope's peak with the slope below 5%; axis from
the net QRS areas of I and aVF; R/S per chest lead; transition: first lead with R/S >= 1; V6 q/R; T polarity by the 80%
area rule over max(200, QRS end + 50) ms to 5 ms before the end; 9 T checks; each lead's first wave by the QRS-start
rule (lobes of one sign, those under 3% of the lead's peak-to-peak dropped, neighbours of one sign merged: r, q, Q, QS)
and the QRS-start criterion (Methods 'QRS start': an r first in V1 or V2; V2 and V3 start with r; no q >= 25% of the R
in a judged lead (all but III, aVF, aVR); no Q or QS in V4-V6). Seven criteria: QRS 60-100 ms; axis -30 to +90; R/S V1
< 1; transition V3 or V4; V6 q/R < 0.25; 9 of 9 T checks; normal QRS start.
Usage: python3 verify_beat_b.py <folder with ecglead_1..10.txt> <search_b_best_ecg.npz> <virtual_ecg.npz> <t0 ms>"""
import os
import sys

import numpy as np

ecg_dir, best_npz, vt_npz, t0 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CHEST = NAMES[6:]
NOT_JUDGED = ("III", "aVF", "aVR")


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


def first_wave(x, frac=0.03):
    pp = x.max() - x.min()
    lobes, sign, peak = [], 0.0, 0.0
    for v in x:
        sg = np.sign(v)
        if sg == 0 or sg == sign:
            peak = v if abs(v) > abs(peak) else peak
        else:
            if sign != 0:
                lobes.append(peak)
            sign, peak = sg, v
    lobes.append(peak)
    merged = []
    for p in (p for p in lobes if abs(p) >= frac * pp):
        if merged and np.sign(merged[-1]) == np.sign(p):
            merged[-1] = p if abs(p) > abs(merged[-1]) else merged[-1]
        else:
            merged.append(p)
    f, R = merged[0], max([p for p in merged if p > 0], default=0.0)
    wave = "r" if f > 0 else "QS" if R <= 0 else "q" if R > -f else "Q"
    return dict(wave=wave, qR=-f / R if wave == "q" else None)


def score(t, L, t0):
    sv = np.sqrt(sum(deriv(L[k], t) ** 2 for k in NAMES))
    win = (t >= t0) & (t <= 300.0)
    thr = 0.05 * sv[win].max()
    on = t[np.argmax(win & (sv > thr))]
    kpk = np.argmax(np.where(win, sv, -np.inf))
    need = int(round(30.0 / np.median(np.diff(t))))
    off, cnt = None, 0
    for k in range(kpk, len(t)):
        cnt = cnt + 1 if sv[k] < thr else 0
        if cnt >= need:
            off = t[k - need + 1]
            break
    q = (t >= on) & (t <= off)
    axis = np.degrees(np.arctan2(area(L["aVF"][q], t[q]), area(L["I"][q], t[q])))
    rs = {k: L[k][q].max() / max(-L[k][q].min(), 1e-12) for k in CHEST}
    trans = next((k for k in rs if rs[k] >= 1.0), "none")
    x6 = L["V6"][q]
    i6 = int(np.argmax(x6))
    q6 = max(0.0, -x6[:i6].min()) / x6.max() if i6 > 0 else 0.0
    tw = (t >= max(200.0, off + 50.0)) & (t <= t[-1] - 5.0)
    pol = {}
    for k in NAMES:
        pos, neg = area(np.clip(L[k][tw], 0, None), t[tw]), area(np.clip(-L[k][tw], 0, None), t[tw])
        pol[k] = "up" if pos >= 0.8 * (pos + neg) else "inv" if neg >= 0.8 * (pos + neg) else "biph"
    tchk = sum(pol[k] == "up" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6")) + (pol["aVR"] == "inv")
    bad_t = [f"{k} {pol[k]}" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6") if pol[k] != "up"] + \
        ([f"aVR {pol['aVR']}"] if pol["aVR"] != "inv" else [])
    fw = {k: first_wave(L[k][(t >= t0) & (t <= off)]) for k in NAMES}
    why = []
    if "r" not in (fw["V1"]["wave"], fw["V2"]["wave"]):
        why.append("no r first in V1 or V2")
    why += [f"{k} starts with {fw[k]['wave']}" for k in ("V2", "V3") if fw[k]["wave"] != "r"]
    deep = [f"{k} ({100 * v['qR']:.0f}%)" for k, v in fw.items()
            if k not in NOT_JUDGED and v["qR"] is not None and v["qR"] >= 0.25]
    if deep:
        why.append("q >= 25% of R in " + ", ".join(deep))
    lat = [k for k in ("V4", "V5", "V6") if fw[k]["wave"] in ("Q", "QS")]
    if lat:
        why.append("Q larger than the R in " + ", ".join(lat))
    crit = dict(qrs=60 <= off - on <= 100, axis=-30 <= axis <= 90, v1=rs["V1"] < 1, trans=trans in ("V3", "V4"),
                q6=q6 < 0.25, t=tchk == 9, start=not why)
    return dict(on=on, off=off, qrs=off - on, axis=axis, rs=rs, trans=trans, q6=q6, tchk=tchk, bad_t=bad_t, fw=fw,
                why=why, crit=crit, met=sum(crit.values()))


def show(name, s):
    first = " · ".join(f"{k} {s['fw'][k]['wave']}" + (f" {100 * s['fw'][k]['qR']:.0f}%" if s['fw'][k]['qR'] else "")
                       for k in CHEST)
    print(f"{name}: QRS {s['qrs']:.1f} ms ({s['on']:.1f}-{s['off']:.1f}); axis {s['axis']:.0f}; R/S V1 "
          f"{s['rs']['V1']:.2f}; transition {s['trans']}; V6 q/R {s['q6']:.2f}; T {s['tchk']}/9 (not normal: "
          f"{', '.join(s['bad_t']) or 'none'}); QRS start {first} ({'normal' if not s['why'] else '; '.join(s['why'])})"
          f"\n   criteria met: {s['met']} of 7 (" + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in
                                                       s["crit"].items()) + ")")


D = [np.loadtxt(os.path.join(ecg_dir, f"ecglead_{i}.txt"), delimiter=",") for i in range(1, 11)]
assert len({len(d) for d in D}) == 1
t = D[0][:, 0]
print(f"simulation: {len(t)} samples, {t[0]:g} to {t[-1]:g} ms, step {np.median(np.diff(t)):g} ms; t0 = {t0:g} ms")
L_sim = twelve(np.stack([d[:, 1] for d in D], 1))
show("simulation", score(t, L_sim, t0))
Z = np.load(best_npz)
show("search_best", score(Z["t"], {k: Z["best"][:, i] for i, k in enumerate(NAMES)}, t0))
V = np.load(vt_npz, allow_pickle=True)
cases = [str(c) for c in V["cases"]]
Xc = V["X"][cases.index("R28_measured")]
show("R28_measured", score(V["t"], {k: Xc[:, i] for i, k in enumerate(NAMES)}, t0))
