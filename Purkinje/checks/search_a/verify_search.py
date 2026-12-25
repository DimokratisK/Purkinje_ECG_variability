"""verify_search.py -- independent check of search_network.py's part (a) output (log.md section 16), 18 Nov 2026.

Separate code: it imports neither search_network.py nor virtual_test.py, and works from the written files only.
  1. The best case's 12 leads (search_a_best_ecg.npz) re-scored with the run log's written rules (as
     dev_test/full_beat/verify_beat.py): QRS onset and end, axis, R/S V1-V6, transition, V6 q/R, T checks, the sign
     of each chest lead's first wave; compared with search_a.json.
  2. Every case of search_a_cases.csv: the distance to normal recomputed from the table's own columns and compared;
     the ranking redone (criteria met, then distance) and its first case compared with the reported best; the counts
     of criteria met compared with search_a.json.
  3. The start times: in search_a_activation.vtu, the muscle node at each of the five sites activates at the tree's
     start + launch + junction delay (search_a.json), or earlier if reached from elsewhere; RV start times equal the
     earliest LV start plus the searched delay; every case inside the box.
Usage: python3 verify_search.py <search folder> <healthy_01_5pt/healthy01_5pt_sites.csv>"""
import csv
import json
import os
import re
import sys

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

folder, sites_csv = sys.argv[1:3]
NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
J = json.load(open(os.path.join(folder, "search_a.json")))
bad = []


def ok(name, cond, detail):
    print(f"  [{'pass' if cond else 'FAIL'}] {name}: {detail}")
    if not cond:
        bad.append(name)


def area(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def deriv(y, x):
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    d[0] = (y[1] - y[0]) / (x[1] - x[0])
    d[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return d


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
    rs = {k: L[k][q].max() / max(-L[k][q].min(), 1e-12) for k in ("V1", "V2", "V3", "V4", "V5", "V6")}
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
    first = {}
    for k in ("V1", "V2", "V3", "V4", "V5", "V6"):
        x = L[k][q]
        i = np.where(np.abs(x) > 0.05 * np.abs(x).max())[0][0]
        first[k] = "+" if x[i] > 0 else "-"
    return dict(on=on, off=off, qrs=off - on, axis=axis, rs=rs, trans=trans, q6=q6, tchk=tchk, first=first)


# ---- 1. the best case's leads
print("1. The best case's 12 leads, re-scored")
Z = np.load(os.path.join(folder, "search_a_best_ecg.npz"))
t = Z["t"]
best = J["result"]["best"]
t0 = min(best["start"].values())
s = score(t, {k: Z["best"][:, i] for i, k in enumerate(NAMES)}, t0)
r = best["rules"]
ok("QRS", abs(s["on"] - r["qrs_on"]) < 0.051 and abs(s["off"] - r["qrs_off"]) < 0.051,
   f"{s['qrs']:.1f} ms ({s['on']:.1f}-{s['off']:.1f}) against {r['qrs_ms']:.1f} ({r['qrs_on']:.1f}-{r['qrs_off']:.1f})")
ok("axis", abs(s["axis"] - r["axis"]) < 0.5, f"{s['axis']:.1f} against {r['axis']:.1f} deg")
ok("R/S", all(abs(s["rs"][k] - r["rs"][k]) < 0.005 for k in s["rs"]),
   " ".join(f"{k} {s['rs'][k]:.2f}/{r['rs'][k]:.2f}" for k in s["rs"]))
ok("transition, V6 q/R, T", s["trans"] == r["transition"] and abs(s["q6"] - r["v6_qR"]) < 0.005
   and s["tchk"] == r["t_checks"], f"{s['trans']} / {r['transition']}; {s['q6']:.3f} / {r['v6_qR']:.3f}; "
                                   f"{s['tchk']}/9 / {r['t_checks']}/9")
wave = {k: v["wave"] for k, v in best["first"].items()}
sign_ok = all((s["first"][k] == "+") == (wave[k] == "r") for k in s["first"])
ok("first waves", sign_ok, " ".join(f"{k} {s['first'][k]}/{wave[k]}" for k in s["first"]))

# ---- 2. the table
print("2. Every case of search_a_cases.csv")
rows = list(csv.DictReader(open(os.path.join(folder, "search_a_cases.csv"))))


def findings(text):
    n = 0
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        if part.startswith("no r first"):
            n += 1
        elif re.match(r"V[23] starts with", part):
            n += 1
        elif part.startswith("q >= 25% of R in"):
            n += len(re.findall(r"\(\d+%\)", part))
        elif part.startswith("Q larger than the R in"):
            n += len(part.split("in", 1)[1].split(","))
        else:
            raise ValueError(f"unknown finding: {part}")
    return n


def dist(row):
    qrs, ax = float(row["QRS (ms)"]), float(row["axis (deg)"])
    p = max(0.0, 60 - qrs, qrs - 100) / 10.0
    if not -30 <= ax <= 90:
        da = min(min(abs(ax + 30) % 360, 360 - abs(ax + 30) % 360), min(abs(ax - 90) % 360, 360 - abs(ax - 90) % 360))
        p += da / 30.0
    rs1 = float(row["R/S V1"])
    p += 0.0 if rs1 < 1 else max(np.log2(rs1), 0.01)
    i = ["V1", "V2", "V3", "V4", "V5", "V6", "none"].index(row["transition"]) + 1
    p += max(0, 3 - i, i - 4)
    q6 = float(row["V6 q/R"])
    p += 0.0 if q6 < 0.25 else max((q6 - 0.25) / 0.25, 0.01)
    p += 9 - int(row["T checks"])
    p += findings(row["QRS-start findings"])
    return p


valid = [w for w in rows if w["distance"] not in ("", None)]
errs = [abs(dist(w) - float(w["distance"])) for w in valid]
# the table rounds R/S, V6 q/R and axis: allow for that
ok("distance", max(errs) < 0.02, f"{len(valid)} cases; largest difference {max(errs):.4f} (table values rounded)")
rank = sorted(valid, key=lambda w: (-int(w["criteria met"]), float(w["distance"])))
xb =[float(rank[0][k]) for k in rows[0] if k in (
    "network speed (m/s)", "LV_sept start (ms)", "LV_ant start (ms)", "LV_post start (ms)",
    "RV_sept after the first LV tree (ms)", "RV_mod after the first LV tree (ms)")]
ok("best case", np.allclose(xb, best["x"], atol=1e-3), f"first of the re-ranked table {np.round(xb, 3).tolist()}; "
                                                         f"reported {np.round(best['x'], 3).tolist()}")
cnt = np.bincount([int(w["criteria met"]) for w in rows], minlength=8)
rep = J["result"]["criteria_met_counts"]
ok("counts", all(int(rep[str(k)]) == int(cnt[k]) for k in range(8)),
   ", ".join(f"{k}/7: {cnt[k]}" for k in range(8) if cnt[k]) + f" ({len(rows)} cases)")

# ---- 3. start times
print("3. Start times")
box = J["settings"]["box"]
P = ["network speed (m/s)", "LV_sept start (ms)", "LV_ant start (ms)", "LV_post start (ms)",
     "RV_sept after the first LV tree (ms)", "RV_mod after the first LV tree (ms)"]
B = [box["cv"], box["LV_sept"], box["LV_ant"], box["LV_post"], box["RV_sept_after"], box["RV_mod_after"]]
inside = all(lo - 1e-9 <= float(w[p]) <= hi + 1e-9 for w in rows for p, (lo, hi) in zip(P, B))
rv_ok = all(abs(float(w["RV_sept start (ms)"]) - (min(float(w[f"{s} start (ms)"]) for s in ("LV_sept", "LV_ant", "LV_post"))
                                                  + float(w[P[4]]))) < 1e-3 and
            abs(float(w["RV_mod start (ms)"]) - (min(float(w[f"{s} start (ms)"]) for s in ("LV_sept", "LV_ant", "LV_post"))
                                                 + float(w[P[5]]))) < 1e-3 for w in rows)
ok("box", inside and rv_ok, f"every case inside the box; RV starts = earliest LV start + delay: {rv_ok}")
rdr = vtkXMLUnstructuredGridReader()
rdr.SetFileName(os.path.join(folder, "search_a_activation.vtu"))
rdr.Update()
A = {n: vtk_to_numpy(rdr.GetOutput().GetPointData().GetArray(n)).astype(float)
     for n in ("best_ms", "R28_timing_2mps_ms")}
node = {w["site"]: int(w["node"]) for w in csv.DictReader(open(sites_csv))}
launch, pmj = J["coupling"]["launch_ms"], J["coupling"]["junction_delay_ms"]
ref = J["reference"][0]
for name, case in (("best_ms", best), ("R28_timing_2mps_ms", ref)):
    lines, good = [], True
    for site, n in node.items():
        want = case["start"][site] + launch[site] + pmj
        got = A[name][n]
        good &= got <= want + 1e-3
        lines.append(f"{site} {got:.2f}/{want:.2f}")
    ok(f"sites, {name}", good, "activation at the site node / start + launch + junction delay: " + ", ".join(lines))
print("\n" + ("all passed" if not bad else "FAILED: " + ", ".join(bad)))
