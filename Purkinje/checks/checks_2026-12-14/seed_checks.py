# Post-hoc checks approved 14 Dec 2026 (items 1-3 of that day's plan). Names: E1 = the one-seed set-up's ensemble (run_b's
# set-up, tuned on seed 1, on seeds 1-10); E2 = the ten-seed set-up's ensemble (case 413, tuned on the median over seeds
# 1-10, on seeds 1-10).
#
# 1. Does the surrogate reproduce the spread over seeds? Per ensemble and measure: the SD over the ten networks in the full
#    beats against the SD of the surrogate's predictions for the same networks. Ratio beats / predictions; the networks are
#    resampled together (paired); percentile and BCa 95% intervals (Efron & Tibshirani 1993, ch. 13-14; 2,000 resamples,
#    seed 2027; 20,000 as a Monte Carlo check). Pearson r between beats and predictions across the networks.
# 2. Does E2 spread less than E1? Ratio SD(E2 beats) / SD(E1 beats); the ensembles resampled independently; BCa with the
#    jackknife over all twenty beats.
#    Rule for 1 and 2 (as on 11 Dec): "above 1" or "below 1" only if both intervals exclude 1 on that side; "consistent
#    with 1" if both include 1; otherwise "not separated".
# 3. The seed's share near the optimum. First robust_split.csv (the paper's shares) is recomputed from robust_cases.csv with
#    search_network.py's own definitions (SPLIT_MEASURES, variance_split; copied) and must reproduce. Then the same split,
#    fixed before running: primary, the stage-3 set-ups (the search's last and narrowest boxes around its four best);
#    secondary, stages 2-3 together, and the stage 2-3 set-ups whose median criteria met (raw, as in the split) is >= 5.
#    The share is relative to the range of set-ups compared, so a narrower range is expected to raise it; the check says by
#    how much.
#
# Usage: python3 seed_checks.py <Purkinje folder>
import csv, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import norm

R = sys.argv[1]
MEASURES = ("QRS (ms)", "axis (deg)", "log2 R/S V1", "transition (lead number)", "V6 q/R", "T checks passed",
            "QT (ms)", "criteria met", "distance to normal")
FLOOR = float(np.log2(1e-6))                           # log2 R/S of a beat with no R wave (QS), as SPLIT_MEASURES


def sd_of(name, v):                                    # ensemble.py's definition (copied, as in ratio_ci.py)
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) < 2:
        return np.nan
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(u.var(axis=0, ddof=1).sum()) * 180.0 / np.pi)
    return float(v.std(ddof=1))


def ratio_(num, den):                                # an SD of 0 below gives an infinite ratio, 0/0 none
    return num / den if den > 0 else (np.inf if num > 0 else np.nan)


def bca(stat, boot, jack, full):
    boot = boot[~np.isnan(boot)]                       # an infinite ratio stays: it is a large one
    pct = np.percentile(boot, [2.5, 97.5], method="inverted_cdf")   # no interpolation: an infinite tail reads inf
    z0 = norm.ppf((np.sum(boot < full) + 0.5 * np.sum(boot == full)) / len(boot))
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack
    a = np.sum(d ** 3) / (6.0 * np.sum(d ** 2) ** 1.5) if np.sum(d ** 2) > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    return pct, np.percentile(boot, [100 * q[0], 100 * q[1]], method="inverted_cdf")


def verdict(pct, b):
    if pct[0] > 1 and b[0] > 1:
        return "above 1"
    if pct[1] < 1 and b[1] < 1:
        return "below 1"
    if pct[0] <= 1 <= pct[1] and b[0] <= 1 <= b[1]:
        return "consistent with 1"
    return "not separated"


def paired(name, x, y, n, seed=2027):                 # item 1: SD(x)/SD(y), pairs resampled together
    keep = [i for i in range(len(x)) if x[i] is not None and y[i] is not None]
    x, y = np.array([x[i] for i in keep], float), np.array([y[i] for i in keep], float)
    m = len(x)
    f = lambda idx: ratio_(sd_of(name, x[idx]), sd_of(name, y[idx]))
    full = f(np.arange(m))
    rng = np.random.default_rng(seed)
    boot = np.array([f(rng.integers(0, m, m)) for _ in range(n)])
    jack = np.array([f(np.delete(np.arange(m), i)) for i in range(m)])
    pct, b = bca(f, boot, jack, full)
    return full, pct, b, m


def twosample(name, a, b_, n, seed=2027):            # item 2: SD(b_)/SD(a), the samples resampled independently
    a = np.array([v for v in a if v is not None], float); b_ = np.array([v for v in b_ if v is not None], float)
    f = lambda ia, ib: ratio_(sd_of(name, b_[ib]), sd_of(name, a[ia]))
    ma, mb = len(a), len(b_)
    full = f(np.arange(ma), np.arange(mb))
    rng = np.random.default_rng(seed)
    boot = np.array([f(rng.integers(0, ma, ma), rng.integers(0, mb, mb)) for _ in range(n)])
    jack = np.array([f(np.delete(np.arange(ma), i), np.arange(mb)) for i in range(ma)]
                    + [f(np.arange(ma), np.delete(np.arange(mb), i)) for i in range(mb)])
    pct, bb = bca(f, boot, jack, full)
    return full, pct, bb


fmt = lambda v: "inf" if np.isinf(v) else (f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
fails = 0
ens = {}
for e in ("E1", "E2"):
    J = json.load(open(f"{R}/ensemble_{e}/ensemble.json"))
    ens[e] = J
    for name in MEASURES:                              # inputs: the SDs ensemble.py stored
        bv = [m["beat_values"][name] for m in J["members"]]
        pv = [m["prediction_values"][name] for m in J["members"]]
        ok = (np.isclose(sd_of(name, bv), J["statistics"][name]["beats"]["sd"], rtol=1e-9)
              and np.isclose(sd_of(name, pv), J["statistics"][name]["predictions"]["sd"], rtol=1e-9)
              and np.isclose(sd_of(name, bv), J["B"]["spread"][name]["network_sd"], rtol=1e-9))
        if not ok:
            fails += 1
            print(f"{e} {name}: INPUTS DO NOT REPRODUCE")

print("1. Spread over the ten networks: full beats against the surrogate's predictions (ratio = SD beats / SD predictions)")
for e, label in (("E1", "E1, one-seed set-up"), ("E2", "E2, ten-seed set-up")):
    J = ens[e]
    print(f"\n{label}: seeds {[m['seed'] for m in J['members']]}")
    print(f"  {'measure':26s} {'SD beats':>9s} {'SD pred.':>9s} {'ratio':>6s}  {'percentile 95%':>15s}  {'BCa 95%':>15s}  "
          f"{'20,000: BCa':>13s}  {'r':>5s}  verdict")
    rows = [(n, [m["beat_values"][n] for m in J["members"]], [m["prediction_values"][n] for m in J["members"]], "")
            for n in MEASURES]
    if e == "E2":
        bv = [m["beat_values"]["log2 R/S V1"] for m in J["members"]]
        keep = [i for i, v in enumerate(bv) if v is not None and v > FLOOR + 1e-9]
        rows.append(("log2 R/S V1", [bv[i] for i in keep],
                     [J["members"][i]["prediction_values"]["log2 R/S V1"] for i in keep], " (no QS beat)"))
    for name, bv, pv, tag in rows:
        full, pct, b, m = paired(name, bv, pv, 2000)
        _, _, b2, _ = paired(name, bv, pv, 20000)
        x = np.array([u for u, w in zip(bv, pv) if u is not None and w is not None], float)
        y = np.array([w for u, w in zip(bv, pv) if u is not None and w is not None], float)
        r = float(np.corrcoef(x, y)[0, 1])
        print(f"  {name + tag:26s} {fmt(sd_of(name, bv)):>9s} {fmt(sd_of(name, pv)):>9s} {fmt(full):>6s}  "
              f"{fmt(pct[0]):>6s}-{fmt(pct[1]):<8s}  {fmt(b[0]):>6s}-{fmt(b[1]):<8s}  {fmt(b2[0]):>5s}-{fmt(b2[1]):<7s}  "
              f"{r:5.2f}  {verdict(pct, b)}")

print("\n2. Spread of E2 (ten-seed set-up) against E1 (one-seed set-up), full beats (ratio = SD E2 / SD E1)")
print(f"  {'measure':26s} {'SD E1':>8s} {'SD E2':>8s} {'ratio':>6s}  {'percentile 95%':>15s}  {'BCa 95%':>15s}  "
      f"{'20,000: BCa':>13s}  verdict")
for name in MEASURES + ("log2 R/S V1 (no QS beat)",):
    base = name[:-len(" (no QS beat)")] if name.endswith(" (no QS beat)") else name
    a = [m["beat_values"][base] for m in ens["E1"]["members"]]
    b_ = [m["beat_values"][base] for m in ens["E2"]["members"]]
    if "no QS" in name:
        b_ = [v for v in b_ if v is not None and v > FLOOR + 1e-9]
    full, pct, bb = twosample(base, a, b_, 2000)
    _, _, bb2 = twosample(base, a, b_, 20000)
    print(f"  {name:26s} {fmt(sd_of(base, a)):>8s} {fmt(sd_of(base, b_)):>8s} {fmt(full):>6s}  {fmt(pct[0]):>6s}-"
          f"{fmt(pct[1]):<8s}  {fmt(bb[0]):>6s}-{fmt(bb[1]):<8s}  {fmt(bb2[0]):>5s}-{fmt(bb2[1]):<7s}  {verdict(pct, bb)}")

# ---- 3. the seed's share --------------------------------------------------------------------------------------------
TRANSITIONS = ("V1", "V2", "V3", "V4", "V5", "V6", "none")      # search_network.py line 895
F = {"QRS (ms)": lambda r: float(r["QRS (ms)"]),
     "axis (deg)": lambda r: float(r["axis (deg)"]),
     "log2 R/S V1": lambda r: float(np.log2(max(float(r["R/S V1"]), 1e-6))),
     "transition (lead number)": lambda r: float(TRANSITIONS.index(r["transition"]) + 1),
     "V6 q/R": lambda r: float(r["V6 q/R"]),
     "T checks passed": lambda r: float(r["T checks"] or 0),
     "QT (ms)": lambda r: float(r["QT (ms)"]) if r["QT (ms)"] != "" else None,
     "criteria met": lambda r: float(r["criteria met"]),
     "distance to normal": lambda r: float(r["distance"])}


def split_components(Y):                               # search_network.py, copied
    n = Y.shape[1]
    w = Y.var(axis=1, ddof=1).sum(-1)
    mu = Y.mean(axis=1)
    within = float(w.mean())
    between = max(0.0, float(mu.var(axis=0, ddof=1).sum()) - within / n)
    return within, between, w, mu


def variance_split(cases, boot=2000, boot_seed=2027):  # search_network.py's variance_split on csv rows, copied
    rng = np.random.default_rng(boot_seed)
    out = {}
    for name in MEASURES:
        Ys = []
        for nets in cases.values():
            v = [F[name](r) for r in sorted(nets, key=lambda r: int(r["seed"]))]
            if any(y is None for y in v):
                continue
            v = np.asarray(v, dtype=np.float64)
            Ys.append(np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], -1) if name.startswith("axis")
                      else v[:, None])
        Y = np.stack(Ys)
        m, n, _ = Y.shape
        within, between, w, mu = split_components(Y)
        tot = within + between
        idx = rng.integers(0, m, size=(boot, m))
        wb = w[idx].mean(1)
        tb = wb + np.maximum(0.0, mu[idx].var(axis=1, ddof=1).sum(-1) - wb / n)
        sb = wb[tb > 0] / tb[tb > 0]
        unit = 180.0 / np.pi if name.startswith("axis") else 1.0
        out[name] = dict(cases=m, within=within, between=between, share=within / tot if tot > 0 else np.nan,
                         ci=np.percentile(sb, [2.5, 97.5]), seed_sd=np.sqrt(within) * unit,
                         setup_sd=np.sqrt(between) * unit)
    return out


rows = list(csv.DictReader(open(f"{R}/robust/robust_cases.csv", encoding="utf-8")))
by = defaultdict(list)
for r in rows:
    if r["stage"] in ("1", "2", "3"):
        by[(r["stage"], int(r["case"]))].append(r)
full = {k: v for k, v in by.items() if len(v) == 10 and all(x["dropped"] == "" and x["distance"] != "" for x in v)}
stage = lambda s: {k: v for k, v in full.items() if k[0] in s}

ref = {r["result"]: r for r in csv.DictReader(open(f"{R}/robust/robust_split.csv", encoding="utf-8"))}
s1 = variance_split(stage("1"))
print("\n3. The seed's share. Inputs: robust_split.csv recomputed from robust_cases.csv (stage 1)")
for name in MEASURES:
    rr, mine = ref[name], s1[name]
    ok = (int(rr["cases"]) == mine["cases"] and np.isclose(float(rr["seed share"]), mine["share"], rtol=1e-6)
          and np.isclose(float(rr["share 2.5%"]), mine["ci"][0], rtol=1e-6)
          and np.isclose(float(rr["share 97.5%"]), mine["ci"][1], rtol=1e-6))
    if not ok:
        fails += 1
    print(f"  {name:26s} cases {mine['cases']}  share {mine['share']:.4f} (file {float(rr['seed share']):.4f})  "
          f"{'reproduced' if ok else 'DOES NOT REPRODUCE'}")

med5 = {k: v for k, v in stage("23").items() if np.median([float(x["criteria met"]) for x in v]) >= 5}
groups = [("stage 1 (the paper)", stage("1")), ("stage 3 (primary)", stage("3")), ("stages 2-3", stage("23")),
          ("stages 2-3, median met >= 5", med5)]
res = {g: variance_split(c) for g, c in groups}
print("\n  Seed's share (95% bootstrap interval over the set-ups); in brackets SD over seeds / SD over set-ups")
print(f"  {'measure':26s} " + "  ".join(f"{g + ' [' + str(len(c)) + ']':>34s}" for g, c in groups))
for name in MEASURES:
    cells = []
    for g, _ in groups:
        x = res[g][name]
        cells.append(f"{x['share']:.2f} ({x['ci'][0]:.2f}-{x['ci'][1]:.2f}) [{fmt(x['seed_sd'])}/{fmt(x['setup_sd'])}]")
    print(f"  {name:26s} " + "  ".join(f"{c:>34s}" for c in cells))
print(f"\ninputs reproduced: {'all' if fails == 0 else f'{fails} FAILED'}")
