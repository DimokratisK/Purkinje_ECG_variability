"""Independent check of your growth-order run (log.md section 22), with code separate from search_network.py's.
Usage, from SimVascular_project_files: python3 Purkinje/dev_test/order_test/verify_order_run.py Purkinje
Reads Purkinje/order_test (report, csv, json, ecg npz, the 20 networks), Purkinje/case01_b/seed01 and
Purkinje/search_b/search_b_best_ecg.npz; writes nothing."""
import sys, csv, hashlib, json, itertools, re
import numpy as np

P = sys.argv[1].rstrip("/")
OT = P + "/order_test"
fails = []
import datetime
print("verify_order_run.py, %s" % datetime.date.today().isoformat())
for f in ("order_test/order_test_report.txt", "order_test/order_test_cases.csv", "order_test/order_test.json",
          "order_test/order_test_ecg.npz", "case01_b/seed01/purkinje.vtu", "search_b/search_b_best_ecg.npz"):
    print("  input %-40s md5 %s" % (f, hashlib.md5(open(P + "/" + f, "rb").read()).hexdigest()))
def check(name, ok, detail=""):
    print(("[ok]   " if ok else "[FAIL] ") + name + (": " + detail if detail else ""))
    if not ok: fails.append(name)

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
rows = list(csv.DictReader(open(OT + "/order_test_cases.csv")))
check("20 rows, 10 per order", len(rows) == 20 and sum(r["order"] == "fixed" for r in rows) == 10)

# 1. each row's md5 is the md5 of the network file in its folder
for r in rows:
    f = "%s/networks/%s/seed%02d/purkinje.vtu" % (OT, r["order"], int(r["seed"]))
    r["md5_file"] = md5(f)
check("csv md5 = file md5 for all 20 networks", all(r["md5_file"] == r["purkinje.vtu md5"] for r in rows))

# 2. check O (file part): fixed seed 1 = case01_b/seed01, and network records identical
fx = {int(r["seed"]): r for r in rows if r["order"] == "fixed"}
sh = {int(r["seed"]): r for r in rows if r["order"] == "shuffled"}
ref = md5(P + "/case01_b/seed01/purkinje.vtu")
check("O: fixed seed 1 purkinje.vtu = case01_b/seed01", fx[1]["md5_file"] == ref, ref)
jf = json.load(open(OT + "/networks/fixed/seed01/network.json")); jc = json.load(open(P + "/case01_b/seed01/network.json"))
check("O: fixed seed 1 network.json = case01_b/seed01 network.json (all fields)", jf == jc)
js = json.load(open(OT + "/networks/shuffled/seed01/network.json"))
check("shuffled seed 1 records growth_order 'shuffled'; fixed records none", js.get("growth_order") == "shuffled" and "growth_order" not in jf)

# 3. check P: every shuffled network differs from its fixed one (and from every fixed one)
check("P: shuffled differs from fixed, same seed", all(sh[s]["md5_file"] != fx[s]["md5_file"] for s in range(1, 11)))
check("P: no two of the 20 networks identical", len({r["md5_file"] for r in rows}) == 20)

# 4. check O (leads): fixed seed 1 leads vs stored best of part (b)
E = np.load(OT + "/order_test_ecg.npz"); B = np.load(P + "/search_b/search_b_best_ecg.npz")
lab = [str(l) for l in E["labels"]]; i = [k for k, l in enumerate(lab) if l == "fixed_seed01"]
check("labels: 20, in csv order", lab == ["%s_seed%02d" % (r["order"], int(r["seed"])) for r in rows])
X = E["X"][i[0]]; Bb = B["best"]
check("same time axis and lead order", np.array_equal(E["t"], B["t"]) and list(E["leads"]) == list(B["leads"]))
rel = np.max(np.abs(X - Bb) / (Bb.max(0) - Bb.min(0)))
check("O: fixed seed 1 leads = search_b best leads", rel == 0.0, "largest difference %.1e of a lead's range" % rel)
cx = json.load(open(OT + "/order_test.json"))["result"]["case"]["x"]
check("tested case = part (b)'s best set-up (x)", np.allclose(cx, B["x"], atol=1e-9), ", ".join("%g" % v for v in np.round(B["x"], 2)))

# 5. decision recomputed from the csv
v = lambda d, k: np.array([float(d[s][k]) for s in range(1, 11)])
cf, cs = v(fx, "criteria met"), v(sh, "criteria met")
qf, qs = v(fx, "QRS (ms)"), v(sh, "QRS (ms)")
af, as_ = v(fx, "axis (deg)"), v(sh, "axis (deg)")
def circ_median(a):
    m = np.degrees(np.arctan2(np.mean(np.sin(np.radians(a))), np.mean(np.cos(np.radians(a)))))
    return m + np.median((a - m + 180) % 360 - 180)
dq = np.median(qs) - np.median(qf)
da = abs((circ_median(as_) - circ_median(af) + 180) % 360 - 180)
crit_same = np.median(cf) == np.median(cs)
material = (not crit_same) or abs(dq) > 5.0 or da > 15.0
print("criteria median fixed %.1f shuffled %.1f; QRS median fixed %.2f shuffled %.2f (diff %+.2f ms); axis median fixed %.2f shuffled %.2f (%.2f deg apart)"
      % (np.median(cf), np.median(cs), np.median(qf), np.median(qs), dq, circ_median(af), circ_median(as_), da))
check("verdict recomputed = not material", not material)
D = json.load(open(OT + "/order_test.json"))["result"]["decision"]
# the csv rounds QRS and axis to 0.1, so a median from it can differ by up to 0.05 (0.1 for a difference)
check("report's QRS and axis differences match the csv's (within its 0.1 rounding)", abs(D["qrs_median_difference_ms"] - dq) <= 0.1 and abs(D["axis_median_difference_deg"] - da) <= 0.1,
      "report %.3f ms / %.3f deg" % (D["qrs_median_difference_ms"], D["axis_median_difference_deg"]))
# and exactly, from the full-precision values in order_test.json
N = sorted(json.load(open(OT + "/order_test.json"))["result"]["networks"], key=lambda n: (n["order"], n["seed"]))
gf = lambda o, k: np.array([float(n["rules"][k]) for n in N if n["order"] == o])
dq_full = np.median(gf("shuffled", "qrs_ms")) - np.median(gf("fixed", "qrs_ms"))
da_full = abs((circ_median(gf("shuffled", "axis")) - circ_median(gf("fixed", "axis")) + 180) % 360 - 180)
check("full precision: same differences as the report", abs(dq_full - D["qrs_median_difference_ms"]) < 1e-9 and abs(da_full - D["axis_median_difference_deg"]) < 1e-9,
      "%.4f ms / %.4f deg" % (dq_full, da_full))
for k in (6, 5, 4, 3):
    print("  %d/7: fixed %d, shuffled %d" % (k, int((cf == k).sum()), int((cs == k).sum())))

# 6. Mann-Whitney, exact permutation over all 184,756 splits (two-sided, mid-ranks), for information
def mw_exact(a, b):
    z = np.concatenate([a, b]); order = np.argsort(z, kind="mergesort"); ranks = np.empty(len(z))
    zs = z[order]; i = 0
    while i < len(z):
        j = i
        while j + 1 < len(z) and zs[j + 1] == zs[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n = len(a); R = ranks; obs = R[:n].sum(); mu = n * (len(z) + 1) / 2
    sums = np.array([R[list(c)].sum() for c in itertools.combinations(range(len(z)), n)])
    return np.mean(np.abs(sums - mu) >= abs(obs - mu) - 1e-9)
for name, key in [("criteria met", "criteria met"), ("QRS", "QRS (ms)"), ("axis", "axis (deg)"), ("QT", "QT (ms)"),
                  ("RV septal face median", "RV septal face median (ms)"), ("cable", "cable (mm)")]:
    print("  Mann-Whitney exact p, %-22s %.3f" % (name, mw_exact(v(fx, key), v(sh, key))))

# 7. report lines agree with the csv
rep = open(OT + "/order_test_report.txt").read()
bad = 0
for r in rows:
    m = re.search(r"%s\s+seed\s+%d: QRS\s+([\d.]+) ms, axis\s+(-?\d+).*\| (\d)/7 \|" % (r["order"], int(r["seed"])), rep)
    if not m or abs(float(m.group(1)) - float(r["QRS (ms)"])) > 0.051 or abs(int(m.group(2)) - float(r["axis (deg)"])) > 0.55 or int(m.group(3)) != int(r["criteria met"]):
        bad += 1; print("   mismatch:", r["order"], r["seed"])
check("report lines (QRS, axis, criteria) = csv for all 20", bad == 0)
print("\n%d failed" % len(fails) if fails else "\nall checks agree")
