#!/usr/bin/env python3
"""Recount of search_network.py --part seeds (the 200-seed run of 14 Dec 2026) from its per-network table.

1. Independent recount (this file's own code, not search_network.py's): per set-up the networks dropped, scored,
   with a tree under 100 mm and counted; criteria met by the search's rule (0 if dropped, without a QRS end or with a
   tree under 100 mm), its distribution and median, the share meeting 6 or more with Wilson's 95% interval (Wilson EB,
   J Am Stat Assoc 1927;22:209-212), seed 1; each result's SD over the scored networks (the axis as a unit vector,
   Mardia & Jupp 2000). Every number is compared with seeds.json.
2. The SD ratio case 413 / run_b's set-up with a percentile bootstrap of this file's own (2,000 resamples, seed 99, a
   different stream from the run's 2027): its verdict on the percentile interval must agree with the run's.
3. Post hoc (not in the plan): the medians on seeds 1-10 and 11-200 separately, and the ratios and verdicts on seeds
   11-200, the seeds case 413's search did not use, with the run's own sd_ratio and rule (copied from
   search_network.py by reading its source; 2,000 resamples, seed 2027). Seeds 1-200 first, to reproduce the report.
The table carries 8 significant digits, so numbers are compared with seeds.json to a relative 1e-6.

Usage, from SimVascular_project_files:
  python3 Purkinje/dev_test/checks_2026-12-14/seeds_recount.py
     [--cases Purkinje/seed_ensembles/seeds_cases.csv] [--json Purkinje/seed_ensembles/seeds.json]
     [--script Purkinje/scripts/search_network.py]
"""
import argparse, ast, csv, json, math, statistics
import numpy as np
from scipy.stats import norm

MEASURES = ("QRS (ms)", "axis (deg)", "log2 R/S V1", "transition (lead number)", "V6 q/R", "T checks passed",
            "QT (ms)", "criteria met", "distance to normal")
SETUPS = ("one-seed set-up", "ten-seed set-up")


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sd(name, v):
    v = np.asarray(v, dtype=np.float64)
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(((u - u.mean(0)) ** 2).sum() / (len(v) - 1)) * 180.0 / np.pi)
    return float(np.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="Purkinje/seed_ensembles/seeds_cases.csv")
    ap.add_argument("--json", default="Purkinje/seed_ensembles/seeds.json")
    ap.add_argument("--script", default="Purkinje/scripts/search_network.py")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.cases, newline="", encoding="utf-8")))
    J = json.load(open(a.json, encoding="utf-8"))["result"]
    js = {s["setup"]: s for s in J["setups"]}
    jr = {r["result"]: r for r in J["ratios"]}
    fails = []

    def same(what, mine, theirs, tol=1e-9):
        ok = (mine == theirs) if isinstance(mine, (int, str)) else abs(mine - theirs) <= tol * max(1.0, abs(theirs))
        if not ok:
            fails.append(f"{what}: {mine} here, {theirs} in seeds.json")
        return ok

    def scored_of(name, lo=1, hi=10 ** 9):
        return [r for r in rows if r["set-up"] == name and lo <= int(r["seed"]) <= hi
                and not r["dropped"].strip() and r["distance to normal"] != ""]

    def by_rule(r):
        return int(float(r["criteria met"])) if r["counted"] == "1" else 0

    print("1. Recount per set-up (this file's code), against seeds.json")
    for name in SETUPS:
        rs = [r for r in rows if r["set-up"] == name]
        sc = scored_of(name)
        short = [r for r in sc if r["trees under 100 mm"].strip()]
        counted = [r for r in rs if r["counted"] == "1"]
        rule = [by_rule(r) for r in rs]
        counts = [rule.count(k) for k in range(8)]
        k6 = sum(m >= 6 for m in rule)
        lo, hi = wilson(k6, len(rule))
        seed1 = [by_rule(r) for r in rs if int(r["seed"]) == 1][0]
        j = js[name]
        ok = all([same(f"{name} networks", len(rs), j["networks"]), same(f"{name} scored", len(sc), j["scored"]),
                  same(f"{name} counted", len(counted), j["counted"]), same(f"{name} short", len(short), j["short"]),
                  same(f"{name} counted = scored - short", len(counted), len(sc) - len(short)),
                  same(f"{name} counts", str(counts), str(j["criteria_met_counts"])),
                  same(f"{name} median", float(statistics.median(rule)), float(j["median_met"])),
                  same(f"{name} 6 or more", k6, j["at_least_6"]),
                  same(f"{name} Wilson low", lo, j["share_at_least_6_interval"][0], 1e-6),
                  same(f"{name} Wilson high", hi, j["share_at_least_6_interval"][1], 1e-6),
                  same(f"{name} seed 1", seed1, j["seed1_met"])])
        print(f"  {name} (case {rs[0]['case']}): {len(rs)} networks; dropped {len(rs) - len(sc)}, scored {len(sc)}, "
              f"a tree under 100 mm {len(short)} ({100 * len(short) / len(rs):.1f}%), counted {len(counted)}")
        print(f"    criteria met by the rule 0-7: {counts}; median {statistics.median(rule):g}; 6 or more {k6} of "
              f"{len(rule)} = {100 * k6 / len(rule):.1f}% (Wilson {100 * lo:.1f}-{100 * hi:.1f}%); seed 1: {seed1}"
              f"  [{'same as seeds.json' if ok else 'DIFFERS'}]")
        sds = []
        for m in MEASURES:
            v = [float(r[m]) for r in sc if r[m] != ""]
            s = sd(m, v)
            same(f"{name} SD {m}", s, j["sd"][m]["sd"], 1e-6)
            sds.append(f"{m} {s:.4g}")
        print(f"    SD over the scored networks: " + "; ".join(sds))
        for part, (p0, p1) in (("seeds 1-10", (1, 10)), ("seeds 11-200", (11, 200))):
            sub = [by_rule(r) for r in rs if p0 <= int(r["seed"]) <= p1]
            n6 = sum(m >= 6 for m in sub)
            ns = sum(1 for r in rs if p0 <= int(r["seed"]) <= p1 and r["trees under 100 mm"].strip())
            print(f"    {part} (post hoc): median by the rule {statistics.median(sub):g}; 6 or more {n6} of {len(sub)} "
                  f"({100 * n6 / len(sub):.1f}%); a tree under 100 mm {ns} ({100 * ns / len(sub):.1f}%)")

    print("\n2. Ratio case 413 / run_b's set-up: percentile bootstrap of this file's own (2,000 resamples, seed 99)")
    rng = np.random.default_rng(99)
    for m in MEASURES:
        x = np.array([float(r[m]) for r in scored_of(SETUPS[0]) if r[m] != ""])
        y = np.array([float(r[m]) for r in scored_of(SETUPS[1]) if r[m] != ""])
        ratio = sd(m, y) / sd(m, x)
        bs = np.array([sd(m, rng.choice(y, len(y))) / sd(m, rng.choice(x, len(x))) for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        mine = "above" if lo > 1 else "below" if hi < 1 else "includes 1"
        p = jr[m]["percentile"]
        theirs = "above" if p[0] > 1 else "below" if p[1] < 1 else "includes 1"
        same(f"ratio {m}", ratio, jr[m]["ratio"], 1e-6)
        same(f"percentile verdict {m}", mine, theirs)
        print(f"  {m:26s} {ratio:6.3f}  here {lo:.3f}-{hi:.3f} ({mine}); run {p[0]:.3f}-{p[1]:.3f} ({theirs})")

    print("\n3. Post hoc: the run's own sd_ratio and rule (from search_network.py), seeds 1-200 and 11-200")
    tree = ast.parse(open(a.script, encoding="utf-8").read())
    ns = {"np": np, "norm": norm}
    got = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("sd_over", "sd_ratio")]
    exec(compile(ast.Module(got, []), a.script, "exec"), ns)
    for p0, p1 in ((1, 200), (11, 200)):
        n1, n10 = len(scored_of(SETUPS[0], p0, p1)), len(scored_of(SETUPS[1], p0, p1))
        print(f"  seeds {p0}-{p1} (scored networks: {n1} and {n10})")
        for m in MEASURES:
            x = [float(r[m]) for r in scored_of(SETUPS[0], p0, p1) if r[m] != ""]
            y = [float(r[m]) for r in scored_of(SETUPS[1], p0, p1) if r[m] != ""]
            r = ns["sd_ratio"](m, x, y, 2000, 2027)
            if p0 == 1:
                same(f"run's ratio {m}", r["ratio"], jr[m]["ratio"], 1e-6)
                same(f"run's percentile {m}", r["percentile"][0], jr[m]["percentile"][0], 1e-6)
                same(f"run's BCa {m}", r["bca"][1], jr[m]["bca"][1], 1e-6)
                same(f"run's verdict {m}", r["verdict"], jr[m]["verdict"])
            print(f"    {m:26s} {r['ratio']:6.3f}  percentile {r['percentile'][0]:.3f}-{r['percentile'][1]:.3f}  "
                  f"BCa {r['bca'][0]:.3f}-{r['bca'][1]:.3f}  {r['verdict']}")

    print("\n" + ("all numbers agree with seeds.json" if not fails else "DIFFERENCES:\n  " + "\n  ".join(fails)))


if __name__ == "__main__":
    main()
