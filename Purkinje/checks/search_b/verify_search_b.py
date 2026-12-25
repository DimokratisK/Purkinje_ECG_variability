"""verify_search_b.py -- independent check of search_network.py's part (b) output (log.md section 16), 23 Nov 2026.

Separate code: it imports neither search_network.py, virtual_test.py nor make_purkinje.py; it works from the written
files, and regrows networks with make_purkinje.py's command line, as you would.
  1. The best case's 12 leads (search_b_best_ecg.npz) re-scored with the run log's written rules (as
     dev_test/search_a/verify_search.py): QRS onset and end, axis, R/S V1-V6, transition, V6 q/R, T checks, and each
     chest lead's first wave by the QRS-start rule (r, q with its q/R, Q, QS); compared with search_b.json.
  2. Every case of search_b_cases.csv: inside the box and on the grid (DECIMALS); the distance to normal recomputed
     from the table's own columns; the trees under 100 mm counted from the table's cable per tree; the ranking redone
     (with --rank complete: every tree grown first; then criteria met, then distance) and its first case compared with
     the reported best; the counts of criteria met; stage 1 regenerated (Latin hypercube, the sample seed, the grid)
     and stages 2 and 3 regenerated from the table's own ranking (their centres and boxes).
  3. The networks: make_purkinje.py's command line, with the report's options for the best case (and for the other
     ranking's best, if reported) and with none (check G's network), into a temporary folder; the md5 of the three
     network files against the search's best_network*/seedNN and search_b.json; from the regrown purkinje_view.vtu,
     with this script's own graph code: each tree's cable and its first branch as grown (root to the first branch
     point), against search_b.json; network.json's first_branch against the asked values.
  4. Start times: in search_b_activation.vtu, the muscle node at each of the five sites activates at the tree's start
     + launch + junction delay (search_b.json), or earlier if reached from elsewhere.
Usage (from SimVascular_project_files):
  python3 verify_search_b.py <search folder> <healthy_01_5pt/healthy01_5pt_sites.csv> [--skip-networks]
                             [make_purkinje.py options...]
  e.g. python3 Purkinje/dev_test/search_b/verify_search_b.py Purkinje/search_b healthy_01_5pt/healthy01_5pt_sites.csv"""
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import qmc
from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

args = sys.argv[1:]
skip_networks = "--skip-networks" in args        # part 3 needs the machine that grew the networks
args = [x for x in args if x != "--skip-networks"]
folder, sites_csv = args[:2]
mp_extra = args[2:]
NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SITES = ["LV_sept", "LV_ant", "LV_post", "RV_sept", "RV_mod"]
J = json.load(open(os.path.join(folder, "search_b.json")))
ST = J["settings"]
bad = []


def ok(name, cond, detail):
    print(f"  [{'pass' if cond else 'FAIL'}] {name}: {detail}")
    if not cond:
        bad.append(name)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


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
    first = {k: first_wave(L[k][(t >= t0) & (t <= off)]) for k in ("V1", "V2", "V3", "V4", "V5", "V6")}
    return dict(on=on, off=off, qrs=off - on, axis=axis, rs=rs, trans=trans, q6=q6, tchk=tchk, first=first)


def first_wave(x, frac=0.03):
    """The run log's QRS-start rule (Methods 'QRS start'), written here: the lead from the first stimulus to the QRS
    end cut into lobes of one sign; lobes under frac of its peak-to-peak dropped; neighbouring lobes of one sign
    merged; the first lobe gives r (positive), or q (negative and smaller than the largest R), Q, or QS (no R)."""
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


# ---- 1. the best case's leads
print("1. The best case's 12 leads, re-scored")
Z = np.load(os.path.join(folder, "search_b_best_ecg.npz"))
t = Z["t"]
best = J["result"]["best"]
s = score(t, {k: Z["best"][:, i] for i, k in enumerate(NAMES)}, min(best["start"].values()))
r = best["rules"]
ok("QRS", abs(s["on"] - r["qrs_on"]) < 0.051 and abs(s["off"] - r["qrs_off"]) < 0.051,
   f"{s['qrs']:.1f} ms ({s['on']:.1f}-{s['off']:.1f}) against {r['qrs_ms']:.1f} ({r['qrs_on']:.1f}-{r['qrs_off']:.1f})")
ok("axis", abs(s["axis"] - r["axis"]) < 0.5, f"{s['axis']:.1f} against {r['axis']:.1f} deg")
ok("R/S", all(abs(s["rs"][k] - r["rs"][k]) < 0.005 for k in s["rs"]),
   " ".join(f"{k} {s['rs'][k]:.2f}/{r['rs'][k]:.2f}" for k in s["rs"]))
ok("transition, V6 q/R, T", s["trans"] == r["transition"] and abs(s["q6"] - r["v6_qR"]) < 0.005
   and s["tchk"] == r["t_checks"], f"{s['trans']} / {r['transition']}; {s['q6']:.3f} / {r['v6_qR']:.3f}; "
                                   f"{s['tchk']}/9 / {r['t_checks']}/9")
fw = best["first"]
ok("first waves", all(s["first"][k]["wave"] == fw[k]["wave"] and
                      (fw[k]["qR"] is None or abs(s["first"][k]["qR"] - fw[k]["qR"]) < 0.005) for k in s["first"]),
   " ".join(f"{k} {s['first'][k]['wave']}/{fw[k]['wave']}" + (f" {100 * s['first'][k]['qR']:.0f}%/"
                                                              f"{100 * fw[k]['qR']:.0f}%" if fw[k]["qR"] else "")
            for k in s["first"]))

# ---- 2. the table
print("2. Every case of search_b_cases.csv")
rows = list(csv.DictReader(open(os.path.join(folder, "search_b_cases.csv"))))
hdr = list(rows[0].keys())
PCOL = hdr[1:17]                       # the 16 parameters, in the box's order
box = list(ST["box"].values())
dec = list(ST["decimals"].values())
X = np.array([[float(w[p]) for p in PCOL] for w in rows])
inside = bool(np.all((X >= np.array([b[0] for b in box]) - 1e-9) & (X <= np.array([b[1] for b in box]) + 1e-9)))
on_grid = bool(np.all(np.abs(X * 10.0 ** np.array(dec) - np.round(X * 10.0 ** np.array(dec))) < 1e-6))
ok("box and grid", inside and on_grid, f"{len(rows)} cases, 16 parameters: inside the box {inside}, on the grid "
                                       f"{on_grid} (decimals " + ", ".join(str(d) for d in dec) + ")")
rv_ok = all(abs(float(w[f"{s_} start (ms)"]) - (min(float(w[f"{v} start (ms)"]) for v in SITES[:3])
                                                + float(w[PCOL[4 + i]]))) < 1e-3
            for w in rows for i, s_ in enumerate(SITES[3:]))
ok("RV start times", rv_ok, "RV_sept and RV_mod start = earliest LV start + their delay, every case")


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


grown_mm = float(ST["grown_mm"])
valid = [w for w in rows if not w["dropped"]]
scored = [w for w in valid if w["distance"] not in ("", None)]
errs = [abs(dist(w) - float(w["distance"])) for w in scored]
ok("distance", max(errs) < 0.02, f"{len(scored)} cases; largest difference {max(errs):.4f} (table values rounded)")
under = [sum(float(w[f"{s_} cable (mm)"]) < grown_mm for s_ in SITES) for w in valid]
ok("trees under 100 mm", all(u == int(w[f"trees under {grown_mm:g} mm"]) for u, w in zip(under, valid)),
   f"recounted from the cable per tree: {sum(u == 0 for u in under)} of {len(valid)} cases with every tree grown")
complete = ST.get("rank", "criteria") == "complete"


def key(w):
    """search_network.py's ranking, from the table: (with --rank complete: a tree under 100 mm or no distance),
    criteria met, distance."""
    nd = w["distance"] in ("", None)
    k = (-int(w["criteria met"]), 1e9 if nd else float(w["distance"]))
    if complete:
        return (nd or sum(float(w[f"{s_} cable (mm)"]) < grown_mm for s_ in SITES) > 0,) + k
    return k


rank = sorted(scored, key=key)
xb = [float(rank[0][p]) for p in PCOL]
ok("best case", np.allclose(xb, best["x"], atol=1e-6), f"first of the re-ranked table ({ST.get('rank', 'criteria')}) "
                                                       f"{np.round(xb, 2).tolist()}; reported "
                                                       f"{np.round(best['x'], 2).tolist()}")
cnt = np.bincount([int(w["criteria met"]) for w in valid], minlength=8)
rep = J["result"]["criteria_met_counts"]
ok("counts", all(int(rep[str(k)]) == int(cnt[k]) for k in range(8)) and
   len(rows) - len(valid) == J["result"]["n_dropped"],
   ", ".join(f"{k}/7: {cnt[k]}" for k in range(8) if cnt[k]) + f" ({len(valid)} cases; {len(rows) - len(valid)} "
                                                                f"dropped)")
lo, hi = np.array([b[0] for b in box]), np.array([b[1] for b in box])


def lhs(n, l_, h_, seed):
    U = qmc.LatinHypercube(d=len(l_), seed=seed).random(n)
    return np.array([[float(f"{v:.{d}f}") for v, d in zip(row, dec)] for row in l_ + U * (h_ - l_)])


stage = np.array([int(w["stage"]) for w in rows])
n1, n2, k = int(ST["n1"]), int(ST["n2"]), int(ST["centers"])
ok("stage 1", np.array_equal(lhs(n1, lo, hi, int(ST["sample_seed"])), X[stage == 1]),
   f"{n1} Latin-hypercube cases (seed {ST['sample_seed']}), on the grid, regenerated: the same values in order")
good23 = True
for st, frac in ((2, 0.25), (3, 0.10)):
    prior = [w for w, s_ in zip(rows, stage) if s_ < st and not w["dropped"]]
    chosen = []
    for w in sorted(prior, key=key):
        u = (np.array([float(w[p]) for p in PCOL]) - lo) / (hi - lo)
        if all(np.max(np.abs(u - v)) >= 0.1 for v in chosen):
            chosen.append(u)
        if len(chosen) == k:
            break
    Xs = []
    for i, u in enumerate(chosen):
        c = lo + u * (hi - lo)
        Xs.append(lhs(n2, np.maximum(lo, c - frac * (hi - lo)), np.minimum(hi, c + frac * (hi - lo)),
                      int(ST["sample_seed"]) + 100 * st + i))
    same = np.array_equal(np.concatenate(Xs), X[stage == st])
    good23 &= same
    print(f"    stage {st}: {len(chosen)} centres from the table's ranking; regenerated cases the same: {same}")
ok("stages 2 and 3", good23, "centres (at least 10% of each range apart) and boxes (+-25%, +-10%) from the table")

# ---- 3. the networks
print("3. The networks, regrown with make_purkinje.py's command line")
if skip_networks:
    print("  skipped (--skip-networks): the growth differs between machines, so this part runs where the search ran")
if not skip_networks:
    seed = int(ST["seed"])
    tmp = tempfile.mkdtemp(prefix="verify_b_")


    def regrow(cmd, name):
        """Run make_purkinje.py as the report says, into tmp/name; returns the seed folder."""
        argv = shlex.split(cmd)
        i = argv.index("--out")
        argv[i + 1] = os.path.join(tmp, name)
        argv = [sys.executable] + argv[1:] + mp_extra
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], res.stderr[-2000:])
        return os.path.join(tmp, name, f"seed{seed:02d}"), res.returncode


    def graph(seed_dir):
        """Own reading of purkinje_view.vtu: per tree (root: path 0) its cable and its first branch as grown."""
        rd = vtkXMLUnstructuredGridReader()
        rd.SetFileName(os.path.join(seed_dir, "purkinje_view.vtu"))
        rd.Update()
        g = rd.GetOutput()
        P = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
        E = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 2)
        path = vtk_to_numpy(g.GetPointData().GetArray("path_mm"))
        site = vtk_to_numpy(g.GetPointData().GetArray("site"))
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        adj = [[] for _ in range(len(P))]
        for e, (p, q) in enumerate(E):
            adj[p].append((q, e))
            adj[q].append((p, e))
        out = {}
        for rt in np.flatnonzero(path == 0):
            name = SITES[int(site[rt])]
            seen, stack, cable = {rt}, [rt], 0.0          # the tree: every node reached from the root
            while stack:
                u = stack.pop()
                for v, e in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        cable += L[e]
                        stack.append(v)
            cur, prev, fl = rt, -1, 0.0                   # the first branch: up to the first node that is not a chain
            while True:
                nxt = [(v, e) for v, e in adj[cur] if v != prev]
                if len(nxt) != 1:
                    break
                v, e = nxt[0]
                fl += L[e]
                prev, cur = cur, v
            out[name] = dict(cable=cable, first=fl)
        return out


    NET = ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")
    cands = [("best", J["result"]["make_purkinje_command"], "best_network", best)]
    if J["result"].get("other"):
        o = J["result"]["other"]
        cands.append((o["title"], o["make_purkinje_command"], o["folder"], o["case"]))
    for name, cmd, sub, case in cands:
        d, rc = regrow(cmd, name.split()[0] + str(len(name)))
        if rc != 0:
            ok(f"network, {name}", False, f"make_purkinje.py stopped with exit code {rc}")
            continue
        got = {f: md5(os.path.join(d, f)) for f in NET}
        want = {f: md5(os.path.join(folder, sub, f"seed{seed:02d}", f)) for f in NET}
        ok(f"network, {name}", got == want and got == case["network"]["md5"],
           f"the command line's network against {sub}/seed{seed:02d} and search_b.json, md5 of " + ", ".join(NET)
           + f": {got == want}, {got == case['network']['md5']}")
        gr = graph(d)
        rep_c = {s_: case["network"]["per_site"][s_]["cable_mm"] for s_ in SITES}
        rep_f = case["network"]["first_grown_mm"]
        ok(f"trees, {name}", all(abs(gr[s_]["cable"] - rep_c[s_]) < 0.01 and abs(gr[s_]["first"] - rep_f[s_]) < 1e-6
                                 for s_ in SITES),
           "cable / first branch as grown (mm), own count against search_b.json: "
           + ", ".join(f"{s_} {gr[s_]['cable']:.0f}/{rep_c[s_]:.0f}, {gr[s_]['first']:.2f}/{rep_f[s_]:.2f}" for s_ in SITES))
        fb = json.load(open(os.path.join(d, "network.json"))).get("first_branch", {})
        asked = case["x"]
        ok(f"network.json, {name}", all(abs(fb[s_]["length_mm"] - asked[6 + i]) < 1e-9
                                        and abs(fb[s_]["angle_deg"] - asked[11 + i]) < 1e-9
                                        and abs(fb[s_]["grown_mm"] - rep_f[s_]) < 1e-9 for i, s_ in enumerate(SITES)),
           "first_branch length, angle and grown as asked and as searched")
    mp_path = shlex.split(J["result"]["make_purkinje_command"])[1]
    d0, rc = regrow(f"python3 {mp_path} --seeds {seed} --out x", "default")
    g0 = {f: md5(os.path.join(d0, f)) for f in NET} if rc == 0 else None
    ok("default network (check G)", g0 == J["checks"]["G"]["expected"],
       f"the command line without first-branch options against the network check G compared with: {g0 == J['checks']['G']['expected']}")
    shutil.rmtree(tmp, ignore_errors=True)

# ---- 4. start times
print("4. Start times")
rdr = vtkXMLUnstructuredGridReader()
rdr.SetFileName(os.path.join(folder, "search_b_activation.vtu"))
rdr.Update()
node = {w["site"]: int(w["node"]) for w in csv.DictReader(open(sites_csv))}
launch, pmj = J["coupling"]["launch_ms"], J["coupling"]["junction_delay_ms"]
arrays = [("best_ms", best), ("part_a_best_ms", J["result"]["reference"])]
if J["result"].get("other"):
    arrays.append((J["result"]["other"]["key"] + "_ms", J["result"]["other"]["case"]))
for name, case in arrays:
    A = vtk_to_numpy(rdr.GetOutput().GetPointData().GetArray(name)).astype(float)
    lines, good = [], True
    for site, n in node.items():
        want = case["start"][site] + launch[site] + pmj
        good &= A[n] <= want + 1e-3
        lines.append(f"{site} {A[n]:.2f}/{want:.2f}")
    ok(f"sites, {name}", good, "activation at the site node / start + launch + junction delay: " + ", ".join(lines))
print("\n" + ("all passed" if not bad else "FAILED: " + ", ".join(bad)))
