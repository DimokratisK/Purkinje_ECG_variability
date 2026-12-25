#!/usr/bin/env python3
"""
verify_ensemble.py -- independent check of ensemble.py (log.md section 23, A3 and B), with code of its own.

  1. Each member's beat scores from its beat.json (make_purkinje_run.py beat) and its prediction's from robust.json
     (the robust search's own scoring of that network): criteria met and QRS against ensemble_members.csv.
  2. Check E recomputed: the same criteria (beat.json against robust.json), the QRS difference, the correlation of
     each lead over 0-130 ms (Pearson's formula written out, from the ecglead files and robust_ecg.npz); pass or fail
     against ensemble_members.csv; rule 3's count against ensemble.json.
  3. B: each beat's SD over the placements and the SD over the networks at the standard placement, recomputed from
     ensemble_placements.csv and ensemble_members.csv, against ensemble.json.
Usage (from SimVascular_project_files): python3 Purkinje/scripts/verify_ensemble.py [--out Purkinje/ensemble_E1]
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FAILED = []


def check(name, ok, detail):
    print(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)
    return ok


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def leads_from_files(pdir):
    cols = []
    for k in range(1, 11):
        rows = [ln.split(",") for ln in open(os.path.join(pdir, f"ecglead_{k}.txt")) if ln.strip()]
        cols.append([float(r[1]) for r in rows])
        t = [float(r[0]) for r in rows]
    ra, la, ll = cols[0], cols[1], cols[2]
    out = []
    for i in range(len(t)):
        w = (ra[i] + la[i] + ll[i]) / 3.0
        out.append([la[i] - ra[i], ll[i] - ra[i], ll[i] - la[i], ra[i] - (la[i] + ll[i]) / 2, la[i] - (ra[i] + ll[i]) / 2,
                    ll[i] - (ra[i] + la[i]) / 2] + [cols[4 + k][i] - w for k in range(6)])
    return t, out


def sd(name, v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return None
    if name.startswith("axis"):
        c = [math.cos(math.radians(x)) for x in v]
        s = [math.sin(math.radians(x)) for x in v]
        var = lambda u: sum((a - sum(u) / len(u)) ** 2 for a in u) / (len(u) - 1)
        return math.sqrt(var(c) + var(s)) * 180.0 / math.pi
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Purkinje/ensemble_E1")
    a = ap.parse_args()
    J = json.load(open(os.path.join(a.out, "ensemble.json"), encoding="utf-8"))
    R = json.load(open(J["inputs"]["robust"]["path"], encoding="utf-8"))
    part = J["settings"]["set"]
    nets = {n["network"]["md5"]["purkinje.vtu"]: n for n in R["result"][part]["networks"] if n.get("network")}
    rows = list(csv.DictReader(open(os.path.join(a.out, "ensemble_members.csv"), encoding="utf-8")))
    lim = J["settings"]["check_E"]
    print(f"verify_ensemble.py: {a.out}, {len(rows)} members")
    n_pass = 0
    print("\n1-2. Scores and check E")
    for r in rows:
        folder = r["folder"]
        bj = json.load(open(os.path.join(folder, "beat.json"), encoding="utf-8"))["result"]["scores"]["simulation"]
        c = nets[r["network md5"]]
        ok1 = (int(float(r["beat: criteria met"])) == bj["met"] and int(float(r["prediction: criteria met"])) == c["met"]
               and abs(float(r["beat: QRS (ms)"]) - bj["rules"]["qrs_ms"]) < 1e-5
               and abs(float(r["prediction: QRS (ms)"]) - c["rules"]["qrs_ms"]) < 1e-5)
        same = all(bj["crit"][k] == c["crit"][k] for k in c["crit"])
        dq = c["rules"]["qrs_ms"] - bj["rules"]["qrs_ms"]
        pdir = [d for d in os.listdir(folder) if d.endswith("-procs")][0]
        t, X = leads_from_files(os.path.join(folder, pdir))
        Z = np.load(c["prediction"]["ecg"])
        tp, Xp = Z["t"].tolist(), Z[c["prediction"]["ecg_key"]].tolist()
        if len(tp) != len(t) or max(abs(u - v) for u, v in zip(tp, t)) > 1e-9:
            sys.exit(f"{folder}: the prediction is not on the ecglead grid (this check needs the same grid)")
        w = [i for i, x in enumerate(t) if x <= lim["window_ms"]]
        corr = [pearson([X[i][j] for i in w], [Xp[i][j] for i in w]) for j in range(12)]
        med = sorted(corr)[5] / 2 + sorted(corr)[6] / 2
        ok = same and abs(dq) <= lim["qrs_ms"] and med >= lim["median_corr"]
        n_pass += ok
        ok2 = (int(r["check E"]) == int(ok) and int(r["same criteria"]) == int(same)
               and abs(float(r["QRS prediction minus beat (ms)"]) - dq) < 1e-5
               and abs(float(r["median correlation"]) - med) < 1e-6
               and all(abs(float(r[f"r {ld}"]) - corr[j]) < 1e-6 for j, ld in enumerate(LEADS)))
        check(f"seed {r['seed']}", ok1 and ok2, f"beat {bj['met']}/7 (beat.json), prediction {c['met']}/7 (robust.json); "
                                                f"same criteria {same}, QRS {dq:+.2f} ms, median r {med:.4f}: "
                                                f"{'pass' if ok else 'fail'}; the file agrees: {ok1 and ok2}")
    r3 = J["rule3"]
    check("rule 3", r3["passed"] == n_pass and r3["members"] == len(rows),
          f"{n_pass} of {len(rows)} pass (ensemble.json: {r3['passed']} of {r3['members']})")
    if J.get("B"):
        print("\n3. B recomputed")
        pr = list(csv.DictReader(open(os.path.join(a.out, "ensemble_placements.csv"), encoding="utf-8")))
        names = list(J["B"]["spread"])
        for name in names:
            per = []
            for s in sorted({p["seed"] for p in pr}, key=int):
                v = [float(p[name]) if p[name] != "" else None for p in pr if p["seed"] == s and p["placement"] != "standard"]
                x = sd(name, v)
                if x is not None:
                    per.append(x)
            net = sd(name, [float(r[f"beat: {name}"]) if r[f"beat: {name}"] != "" else None for r in rows])
            want = J["B"]["spread"][name]
            ok = (len(per) == len(want["placement_sd_per_beat"])
                  and all(abs(x - y) < 1e-5 * max(1, abs(y)) for x, y in zip(per, want["placement_sd_per_beat"]))
                  and ((net is None and want["network_sd"] is None) or abs(net - want["network_sd"]) < 1e-5 * max(1, net)))
            check(f"B {name}", ok, f"placement SD per beat {', '.join(f'{x:.4f}' for x in per)}; network SD "
                                   f"{'-' if net is None else f'{net:.4f}'}")
    print("\n" + ("all checks passed" if not FAILED else f"FAILED: {', '.join(FAILED)}"))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
