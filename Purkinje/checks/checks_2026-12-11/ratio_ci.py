# Post-hoc check (approved 11 Dec 2026): 95% intervals for the ratio "SD over the ten networks / SD over the electrode
# placements" (Table I's last two columns), for E1 and E2.
#
# Why: the pre-set analysis (log section 23, ensemble.py part B) gave each SD its own interval and judged by overlap.
# Overlap is conservative: separate intervals can overlap while the difference itself is clear (Schenker N, Gentleman
# JF. On judging the significance of differences by examining the overlap between confidence intervals. Am Stat
# 2001;55:182-186). The standard method puts the interval on the comparison itself.
#
# How: the beat is the unit carrying both quantities (its network's value at the standard placement, and the SD over
# the 200 placements of its own ECG), so the ten beats are resampled together, as ensemble.py resampled each SD alone:
# ratio* = sd_of(networks of the resampled beats) / median(placement SDs of the resampled beats). Intervals: percentile,
# as ensemble.py (2,000 resamples, seed 2027), and BCa (bias-corrected and accelerated, acceleration from the
# jackknife over beats) as the second-order version (Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman
# & Hall, 1993, ch. 13-14). Rule, set before running: a ratio is called above 1 only if both intervals exclude 1;
# otherwise "not separated". Monte Carlo check: the same with 20,000 resamples.
#
# First, every input is recomputed from the raw rows (ensemble_placements.csv) with ensemble.py's own definitions and
# must equal what ensemble.json reports: the per-beat placement SDs and the network SDs.
#
# Usage: python3 ratio_ci.py <Purkinje folder>
import csv, json, sys
import numpy as np
from scipy.stats import norm

R = sys.argv[1]
MEASURES = ("QRS (ms)", "axis (deg)", "log2 R/S V1", "transition (lead number)", "V6 q/R", "T checks passed",
            "QT (ms)", "criteria met", "distance to normal")


def sd_of(name, v):                                   # ensemble.py's definition, copied
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) < 2:
        return np.nan
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(u.var(axis=0, ddof=1).sum()) * 180.0 / np.pi)
    return float(v.std(ddof=1))


def ratio(name, net, pl, idx):
    p = pl[idx]
    p = p[np.isfinite(p)]
    den = float(np.median(p)) if len(p) else np.nan
    return sd_of(name, [net[i] for i in idx]) / den if den > 0 else np.nan


def intervals(name, net, pl, n, seed=2027):
    m = len(net)
    full = ratio(name, net, pl, np.arange(m))
    rng = np.random.default_rng(seed)
    bs = np.array([ratio(name, net, pl, rng.integers(0, m, m)) for _ in range(n)])
    bs = bs[np.isfinite(bs)]
    pct = np.percentile(bs, [2.5, 97.5])
    z0 = norm.ppf((np.sum(bs < full) + 0.5 * np.sum(bs == full)) / len(bs))
    jack = np.array([ratio(name, net, pl, np.delete(np.arange(m), i)) for i in range(m)])
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack
    a = np.sum(d ** 3) / (6.0 * np.sum(d ** 2) ** 1.5) if np.sum(d ** 2) > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    bca = np.percentile(bs, [100 * q[0], 100 * q[1]])
    return full, pct, bca, len(bs)


fails = 0
for ens in ("E1", "E2"):
    J = json.load(open(f"{R}/ensemble_{ens}/ensemble.json"))
    seeds = [m["seed"] for m in J["members"]]
    rows = list(csv.DictReader(open(f"{R}/ensemble_{ens}/ensemble_placements.csv", encoding="utf-8")))
    assert [int(r["seed"]) for r in rows if r["placement"] == "standard"] == seeds, "beat order"
    print(f"\n{ens}: beats (seeds) {seeds}; {len(rows)} rows (standard + placements per beat)")
    print(f"  {'result':26s} {'ratio':>6s}  {'percentile 95%':>16s}  {'BCa 95%':>16s}  {'20,000: pct / BCa':>23s}  verdict")
    for name in MEASURES:
        # recompute the inputs from the raw rows and compare with ensemble.json
        pl = []
        for s in seeds:
            vals = [float(r[name]) for r in rows if int(r["seed"]) == s and r["placement"] != "standard" and r[name] != ""]
            pl.append(sd_of(name, vals))
        pl = np.array(pl)
        rep = np.array(J["B"]["spread"][name]["placement_sd_per_beat"], dtype=float)
        fin = pl[np.isfinite(pl)]
        # the csv keeps 8 significant digits: the axis (about -15.311319 deg) then has SDs of 0.01-0.65 deg that move by
        # up to 1e-5 relative (checked 11 Dec 2026), hence 5e-5
        ok_pl = len(fin) == len(rep) and np.allclose(fin, rep, rtol=5e-5, atol=1e-9)
        net = [m["beat_values"][name] for m in J["members"]]
        ok_net = np.isclose(sd_of(name, net), J["B"]["spread"][name]["network_sd"], rtol=1e-9)
        if not (ok_pl and ok_net):
            fails += 1
            print(f"  {name}: INPUTS DO NOT REPRODUCE (placements {ok_pl}, networks {ok_net})")
            continue
        net = [np.nan if x is None else float(x) for x in net]
        full, pct, bca, nb = intervals(name, net, pl, 2000)
        _, pct2, bca2, _ = intervals(name, net, pl, 20000)
        above = pct[0] > 1 and bca[0] > 1
        verdict = "above 1" if above else ("below 1" if pct[1] < 1 and bca[1] < 1 else "not separated")
        f = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}"
        print(f"  {name:26s} {f(full):>6s}  {f(pct[0]):>7s}-{f(pct[1]):<8s}  {f(bca[0]):>7s}-{f(bca[1]):<8s}  "
              f"{f(pct2[0])}-{f(pct2[1])} / {f(bca2[0])}-{f(bca2[1]):<6s}  {verdict}")
    if ens == "E2":                                   # the pre-set report also gave R/S in V1 without the beat lacking R
        name = "log2 R/S V1"
        net_all = [m["beat_values"][name] for m in J["members"]]
        keep = [i for i, x in enumerate(net_all) if x is not None and x > np.log2(1e-6) + 1e-9]
        pl = np.array([sd_of(name, [float(r[name]) for r in rows if int(r["seed"]) == seeds[i]
                                    and r["placement"] != "standard" and r[name] != ""]) for i in keep])
        net = [float(net_all[i]) for i in keep]
        full, pct, bca, _ = intervals(name, net, pl, 2000)
        print(f"  {name + ' (no beat without R)':26s} {full:>6.2f}  {pct[0]:>7.2f}-{pct[1]:<8.2f}  {bca[0]:>7.2f}-"
              f"{bca[1]:<8.2f}  ({len(keep)} beats; seeds without R: "
              f"{[seeds[i] for i in range(len(seeds)) if i not in keep]})")
print(f"\ninputs reproduced: {'all' if fails == 0 else f'{fails} measures FAILED'}")
