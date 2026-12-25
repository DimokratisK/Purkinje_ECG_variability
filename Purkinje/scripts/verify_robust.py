#!/usr/bin/env python3
"""
verify_robust.py -- independent check of search_network.py --part robust (log.md section 23, A1 and A2), from its
                    files only, with code of its own (loops, no import of search_network.py).

  1. Each network's "counted" from its own row (dropped, no distance, or a tree under 100 mm -> counts 0).
  2. Each case's median criteria met, median distance, networks reaching 6 or more and its counts, recomputed from
     robust_cases.csv, against robust_by_case.csv; the ranking (median met, then median distance) and its best case
     against robust.json; rule 2 recomputed (the best case against the reference).
  3. A1 recomputed from robust_cases.csv with loops: per result, over stage 1's cases with every network scored, the
     seed's variance (mean of the cases' sample variances), the set-up's (variance of the cases' means less the seed's
     part over the number of seeds, at least 0), the seed's share; the axis as its unit vector. Against
     robust_split.csv: whole-number results exactly, the others to 1e-5 (the file keeps 8 significant digits). The
     bootstrap interval redrawn with the same generator and seed, each resample computed in a loop.
  4. The estimator on planted data (known set-up and seed variances, 400 cases x 10 seeds): recovers them; agrees
     with a mixed model fitted by statsmodels (REML) where available.
  5. Checks R and H recorded as passed; the prediction files: one ECG key and one activation array per kept network,
     the ECG keys equal to the stacked leads.
Usage (from SimVascular_project_files): python3 Purkinje/scripts/verify_robust.py [--out Purkinje/robust]
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

TRANSITIONS = ("V1", "V2", "V3", "V4", "V5", "V6", "none")
FAILED = []


def check(name, ok, detail):
    print(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)
    return ok


def fnum(v):
    return None if v in ("", None) else float(v)


def counted_row(r, grown_col):
    return r["dropped"] == "" and r["distance"] != "" and r[grown_col] == ""


def median(v):
    v = sorted(v)
    n = len(v)
    if n % 2:
        return v[n // 2]
    a, b = v[n // 2 - 1], v[n // 2]
    return a if a == b else (a + b) / 2.0


def components(Y):
    """Y: list of cases, each a list of seeds, each a tuple (d values). Loops only."""
    m, n = len(Y), len(Y[0])
    d = len(Y[0][0])
    within_cases, means = [], []
    for case in Y:
        mu = [sum(s[k] for s in case) / n for k in range(d)]
        var = sum(sum((s[k] - mu[k]) ** 2 for s in case) / (n - 1) for k in range(d))
        within_cases.append(var)
        means.append(mu)
    within = sum(within_cases) / m
    gm = [sum(mu[k] for mu in means) / m for k in range(d)]
    var_means = sum(sum((mu[k] - gm[k]) ** 2 for mu in means) / (m - 1) for k in range(d))
    between = max(0.0, var_means - within / n)
    return within, between


def measure_value(name, r):
    if name == "QRS (ms)":
        return fnum(r["QRS (ms)"])
    if name == "axis (deg)":
        return fnum(r["axis (deg)"])
    if name == "log2 R/S V1":
        return math.log2(max(float(r["R/S V1"]), 1e-6))
    if name == "transition (lead number)":
        return float(TRANSITIONS.index(r["transition"]) + 1)
    if name == "V6 q/R":
        return fnum(r["V6 q/R"])
    if name == "T checks passed":
        return float(r["T checks"] or 0)
    if name == "QT (ms)":
        return fnum(r["QT (ms)"])
    if name == "criteria met":
        return float(r["criteria met"])
    if name == "distance to normal":
        return fnum(r["distance"])
    raise KeyError(name)


def as_vec(name, v):
    return (math.cos(math.radians(v)), math.sin(math.radians(v))) if name.startswith("axis") else (v,)


def planted(seed=7):
    """Known components: set-up variance 4, seed variance 1 (one-dimensional), 400 cases x 10 seeds."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 2.0, 400)
    Y = a[:, None] + rng.normal(0, 1.0, (400, 10))
    w, b = components([[(float(y),) for y in row] for row in Y])
    ok = check("planted data", abs(w - 1.0) < 0.1 and abs(b - 4.0) < 0.8,
               f"seed variance {w:.3f} (true 1), set-up variance {b:.3f} (true 4), seed share {w / (w + b):.3f} "
               "(true 0.2)")
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        df = pd.DataFrame(dict(y=Y.ravel(), g=np.repeat(np.arange(400), 10)))
        fit = smf.mixedlm("y ~ 1", df, groups=df["g"]).fit(reml=True)
        b2, w2 = float(fit.cov_re.iloc[0, 0]), float(fit.scale)
        check("against a mixed model (statsmodels, REML)", abs(w2 - w) < 1e-3 * w and abs(b2 - b) < 1e-3 * b,
              f"seed variance {w2:.5f} vs {w:.5f}, set-up variance {b2:.5f} vs {b:.5f} (balanced data: the same "
              "estimates when positive)")
    except ImportError:
        print("  (statsmodels not installed: the mixed-model comparison is skipped)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Purkinje/robust")
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()
    J = json.load(open(os.path.join(a.out, "robust.json"), encoding="utf-8"))
    S = J["settings"]
    rows = list(csv.DictReader(open(os.path.join(a.out, "robust_cases.csv"), encoding="utf-8")))
    by = list(csv.DictReader(open(os.path.join(a.out, "robust_by_case.csv"), encoding="utf-8")))
    split = list(csv.DictReader(open(os.path.join(a.out, "robust_split.csv"), encoding="utf-8")))
    grown_col = [k for k in rows[0] if k.startswith("trees under")][0]
    seeds = J["result"]["seeds"]
    n1 = int(S["n1"])
    print(f"verify_robust.py: {a.out} ({len(rows)} networks, {len(by) - 1} cases, seeds {seeds[0]}-{seeds[-1]})")

    print("\n1-2. Counted networks, per-case medians, ranking, rule 2")
    bad = [r for r in rows if int(r["counted"]) != int(counted_row(r, grown_col))]
    check("counted", not bad, f"{len(rows) - len(bad)} of {len(rows)} rows agree with their own fields")
    cases = {}
    for r in rows:
        cases.setdefault(r["case"], []).append(r)
    worst, ranked = 0, []
    for b in by:
        rs = sorted(cases[b["case"]], key=lambda r: int(r["seed"]))
        mets = [int(r["criteria met"]) if counted_row(r, grown_col) else 0 for r in rs]
        dist = [float(r["distance"]) if counted_row(r, grown_col) else math.inf for r in rs]
        mm, md = median(mets), median(dist)
        want = (float(b["median criteria met"]), math.inf if b["median distance"] == "" else float(b["median distance"]),
                int(b["6 or more"]), int(b["networks"]), int(b["counted"]),
                [int(b[f"seed {s}"]) for s in seeds])
        got = (float(mm), md, sum(m >= 6 for m in mets), len(rs), sum(counted_row(r, grown_col) for r in rs), mets)
        same = want[0] == got[0] and (want[1] == got[1] or abs(want[1] - got[1]) < 1e-6) and want[2:] == got[2:]
        worst += not same
        if b["rank"] != "reference":
            ranked.append((-mm, md, int(b["case"]), b))
    check("per-case medians", worst == 0, f"{len(by) - worst} of {len(by)} rows of robust_by_case.csv recomputed")
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    order_ok = all(int(t[3]["rank"]) == i + 1 for i, t in enumerate(ranked))
    best = ranked[0][3]
    jb = J["result"]["best"]["summary"]
    check("ranking", order_ok and int(best["case"]) == int(jb["case"]),
          f"best case {best['case']} (median {best['median criteria met']}/7, distance {best['median distance']}); "
          f"robust.json: case {jb['case']}")
    ref = [b for b in by if b["rank"] == "reference"][0]
    rd = lambda b: math.inf if b["median distance"] == "" else float(b["median distance"])
    wins = (-float(best["median criteria met"]), rd(best)) < (-float(ref["median criteria met"]), rd(ref))
    check("rule 2", wins == J["result"]["rule2"]["wins"],
          f"best {best['median criteria met']}/7 against the reference's {ref['median criteria met']}/7: "
          + ("the best case becomes the case of record" if wins else "run_b's set-up stays"))

    print("\n3. A1 recomputed from robust_cases.csv")
    names = [s["result"] for s in split]
    full = []
    for i in range(n1):
        rs = cases.get(str(i), [])
        if len(rs) == len(seeds) and all(r["dropped"] == "" and r["distance"] != "" for r in rs):
            full.append(sorted(rs, key=lambda r: int(r["seed"])))
    rng = np.random.default_rng(int(S["boot_seed"]))
    for s in split:
        name = s["result"]
        Y = []
        for rs in full:
            v = [measure_value(name, r) for r in rs]
            if any(y is None for y in v):
                continue
            Y.append([as_vec(name, y) for y in v])
        if len(Y) < 3:                          # the script draws no bootstrap for these
            check(f"A1 {name}", s["seed share"] == "" and s["cases"] == str(len(Y)), f"too few cases ({len(Y)})")
            continue
        w, b = components(Y)
        m = len(Y)
        idx = rng.integers(0, m, size=(int(S["boot"]), m))
        if w + b == 0:
            check(f"A1 {name}", s["seed share"] == "", f"{m} cases: no variance, no share written")
            continue
        share = w / (w + b)
        whole = name in ("transition (lead number)", "T checks passed", "criteria met")
        tol = 1e-12 if whole else a.tol
        rel = lambda x, y: abs(x - y) <= tol * max(1.0, abs(y))
        ok = (int(s["cases"]) == len(Y) and rel(w, float(s["seed variance"])) and rel(b, float(s["set-up variance"]))
              and abs(share - float(s["seed share"])) <= tol)
        # bootstrap: the same draws, each resample in a loop
        sh = []
        for row in idx:
            wb, bb = components([Y[j] for j in row])
            if wb + bb > 0:
                sh.append(wb / (wb + bb))
        lo, hi = np.percentile(sh, [2.5, 97.5])
        ok_ci = abs(lo - float(s["share 2.5%"])) <= 10 * tol and abs(hi - float(s["share 97.5%"])) <= 10 * tol
        check(f"A1 {name}", ok and ok_ci, f"{m} cases: seed share {share:.6f} (file {float(s['seed share']):.6f}), "
                                          f"interval {lo:.4f}-{hi:.4f} (file {float(s['share 2.5%']):.4f}-"
                                          f"{float(s['share 97.5%']):.4f})" + (" exact" if whole else ""))

    print("\n4. The estimator on planted data")
    planted()

    print("\n5. Checks and prediction files")
    for k in ("R", "H"):
        c = J["checks"].get(k, {})
        check(f"check {k}", c.get("passed") is True, f"robust.json: {c.get('passed')}")
    Z = np.load(os.path.join(a.out, "robust_ecg.npz"))
    labels = [str(v) for v in Z["labels"]]
    same = all(np.array_equal(Z[lb], Z["X"][i]) for i, lb in enumerate(labels))
    preds = [n.get("prediction") for part in ("reference", "best") for n in J["result"][part]["networks"]]
    keys_ok = all(p and p["ecg_key"] in Z.files for p in preds if p)
    check("ECG keys", same and keys_ok and len(labels) == len([p for p in preds if p]),
          f"{len(labels)} networks: one key each, equal to the stacked leads; every prediction's key present")
    act = os.path.join(a.out, "robust_activation.vtu")
    if os.path.isfile(act):
        import vtk
        rd_ = vtk.vtkXMLUnstructuredGridReader()
        rd_.SetFileName(act)
        rd_.Update()
        pd_ = rd_.GetOutput().GetPointData()
        arrs = {pd_.GetArrayName(i) for i in range(pd_.GetNumberOfArrays())}
        need = {p["activation_array"] for p in preds if p and p.get("activation")}
        check("activation arrays", need <= arrs, f"{len(need)} arrays needed, {len(arrs)} in the file")
    print("\n" + ("all checks passed" if not FAILED else f"FAILED: {', '.join(FAILED)}"))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
