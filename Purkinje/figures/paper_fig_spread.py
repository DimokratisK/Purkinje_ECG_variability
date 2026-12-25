#!/usr/bin/env python3
"""Fig. 3 of the EMBC 2027 draft (Fig. 2 up to draft v5; in place of the old Table I): how much the seed decides,
and how far the networks spread against electrode misplacement. Drawn from saved results only (no new simulations).

(a) The seed's share of each measure's variance (surrogate), with 95% percentile bootstrap intervals over the set-ups:
    over the whole search (stage 1 of the seed-robust search, 239 set-ups: the paper's shares, robust_split.csv) and
    near the optimum (its stage 3, 109 set-ups in the narrowest boxes around the best; post hoc, log.md section 23,
    14 Dec 2026). Method: search_network.py's variance_split (one-way random-effects variance components, Searle et
    al. 1992; for stochastic simulators, Marrel et al. 2012), copied; the axis as a unit vector.
(b) SD over the ten networks of E1 and E2 (full beats) divided by the SD over the 200 electrode placements of each
    beat (median over the beats), with BCa 95% intervals (beats resampled; Efron & Tibshirani 1993): ratio_ci.py's
    method and inputs (log.md section 23, 11 Dec 2026), copied.

Checks before drawing: stage 1's shares and intervals reproduce robust_split.csv; every ratio input reproduces
ensemble.json (as ratio_ci.py).

Size: 3.5 in wide (the IEEEtran column), 2.1 in tall. Colours: E1 blue #257de0 and E2 orange #f47230 as in Fig. 4
(the dataviz reference pair), told apart also by shape (E1 circles, E2 squares) for greyscale printing; panel (a)
in neutral ink (open: whole search, filled: near the optimum), so that it is not read as E1 and E2. An interval that
runs below the log axis's lower limit (0.3) ends in an arrowhead at the limit (E2's transition and q/R in V6 reach 0).

Version of 16 Dec 2026 (draft v3), from the version of 14 Dec (draft v2): all text 8 pt in a Times-style font (STIX,
shipped with matplotlib) and black, as the IEEE conference template asks for figure labels; axis labels in words with
units; E2 as squares; arrowheads on the intervals cut by the axis; the file named fig2_spread.pdf. Data, checks and
intervals are unchanged.

Version of 20 Dec 2026 (draft v6): 2.1 in tall (was 1.72), so that the nine rows are 11.7 pt apart (were 8.7),
as asked in review; now Fig. 3, file fig3_spread.pdf. Data, checks, intervals and encodings are unchanged.

Usage, from SimVascular_project_files:
  python3 Purkinje/draft_files/v7/paper_fig_spread.py [--purkinje Purkinje] [--out <this script's folder>] [--png]
"""
import argparse, csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import norm

INK, INK2, AXIS, ROW = "#191919", "#5c5c5c", "#8c8c8c", "#e3e3e3"
HERE = os.path.dirname(os.path.abspath(__file__))
E1_BLUE, E2_ORANGE = "#257de0", "#f47230"
MEASURES = ("QRS (ms)", "axis (deg)", "log2 R/S V1", "transition (lead number)", "V6 q/R", "T checks passed",
            "QT (ms)", "criteria met", "distance to normal")
LABELS = ("QRS", "Axis", "R/S in V1", "Transition", "q/R in V6", "T checks", "QT", "Criteria met", "Distance")
TRANSITIONS = ("V1", "V2", "V3", "V4", "V5", "V6", "none")
F = {"QRS (ms)": lambda r: float(r["QRS (ms)"]), "axis (deg)": lambda r: float(r["axis (deg)"]),
     "log2 R/S V1": lambda r: float(np.log2(max(float(r["R/S V1"]), 1e-6))),
     "transition (lead number)": lambda r: float(TRANSITIONS.index(r["transition"]) + 1),
     "V6 q/R": lambda r: float(r["V6 q/R"]), "T checks passed": lambda r: float(r["T checks"] or 0),
     "QT (ms)": lambda r: float(r["QT (ms)"]) if r["QT (ms)"] != "" else None,
     "criteria met": lambda r: float(r["criteria met"]), "distance to normal": lambda r: float(r["distance"])}


def split(cases, boot=2000, boot_seed=2027):          # search_network.py's variance_split on csv rows (copied)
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
        w = Y.var(axis=1, ddof=1).sum(-1)
        mu = Y.mean(axis=1)
        within = float(w.mean())
        between = max(0.0, float(mu.var(axis=0, ddof=1).sum()) - within / n)
        idx = rng.integers(0, m, size=(boot, m))
        wb = w[idx].mean(1)
        tb = wb + np.maximum(0.0, mu[idx].var(axis=1, ddof=1).sum(-1) - wb / n)
        sb = wb[tb > 0] / tb[tb > 0]
        out[name] = dict(cases=m, share=within / (within + between), ci=np.percentile(sb, [2.5, 97.5]))
    return out


def sd_of(name, v):                                    # ensemble.py's definition (copied, as ratio_ci.py)
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) < 2:
        return np.nan
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(u.var(axis=0, ddof=1).sum()) * 180.0 / np.pi)
    return float(v.std(ddof=1))


def ratio(name, net, pl, idx):                         # ratio_ci.py (copied)
    p = pl[idx]
    p = p[np.isfinite(p)]
    den = float(np.median(p)) if len(p) else np.nan
    return sd_of(name, [net[i] for i in idx]) / den if den > 0 else np.nan


def bca_interval(name, net, pl, n=2000, seed=2027):   # ratio_ci.py's intervals (copied): the BCa one
    m = len(net)
    full = ratio(name, net, pl, np.arange(m))
    rng = np.random.default_rng(seed)
    bs = np.array([ratio(name, net, pl, rng.integers(0, m, m)) for _ in range(n)])
    bs = bs[np.isfinite(bs)]
    z0 = norm.ppf((np.sum(bs < full) + 0.5 * np.sum(bs == full)) / len(bs))
    jack = np.array([ratio(name, net, pl, np.delete(np.arange(m), i)) for i in range(m)])
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack
    a = np.sum(d ** 3) / (6.0 * np.sum(d ** 2) ** 1.5) if np.sum(d ** 2) > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    return full, np.percentile(bs, [100 * q[0], 100 * q[1]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--purkinje", default="Purkinje")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--png", action="store_true", help="also write a PNG copy (the paper uses the PDF)")
    a = ap.parse_args()
    R = a.purkinje
    fails = 0

    # (a) the shares
    rows = list(csv.DictReader(open(f"{R}/robust/robust_cases.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        if r["stage"] in ("1", "2", "3"):
            by[(r["stage"], int(r["case"]))].append(r)
    full = {k: v for k, v in by.items() if len(v) == 10 and all(x["dropped"] == "" and x["distance"] != "" for x in v)}
    s1 = split({k: v for k, v in full.items() if k[0] == "1"})
    s3 = split({k: v for k, v in full.items() if k[0] == "3"})
    ref = {r["result"]: r for r in csv.DictReader(open(f"{R}/robust/robust_split.csv", encoding="utf-8"))}
    for name in MEASURES:
        ok = (int(ref[name]["cases"]) == s1[name]["cases"]
              and np.isclose(float(ref[name]["seed share"]), s1[name]["share"], rtol=1e-6)
              and np.allclose([float(ref[name]["share 2.5%"]), float(ref[name]["share 97.5%"])], s1[name]["ci"],
                              rtol=1e-6))
        fails += not ok
    print(f"(a) stage 1: {s1[MEASURES[0]]['cases']} set-ups, stage 3: {s3[MEASURES[0]]['cases']} set-ups; "
          f"stage 1 reproduces robust_split.csv: {'yes' if not fails else 'NO'}")
    for name in MEASURES:
        print(f"    {name:26s} whole search {s1[name]['share']:.2f} ({s1[name]['ci'][0]:.2f}-{s1[name]['ci'][1]:.2f})"
              f"   near the optimum {s3[name]['share']:.2f} ({s3[name]['ci'][0]:.2f}-{s3[name]['ci'][1]:.2f})")

    # (b) the ratios
    rat = {}
    for ens in ("E1", "E2"):
        J = json.load(open(f"{R}/ensemble_{ens}/ensemble.json"))
        seeds = [m["seed"] for m in J["members"]]
        prow = list(csv.DictReader(open(f"{R}/ensemble_{ens}/ensemble_placements.csv", encoding="utf-8")))
        for name in MEASURES:
            pl = np.array([sd_of(name, [float(r[name]) for r in prow if int(r["seed"]) == s and r["placement"] != "standard"
                                        and r[name] != ""]) for s in seeds])
            rep = np.array(J["B"]["spread"][name]["placement_sd_per_beat"], dtype=float)
            fin = pl[np.isfinite(pl)]
            net = [m["beat_values"][name] for m in J["members"]]
            ok = (len(fin) == len(rep) and np.allclose(fin, rep, rtol=5e-5, atol=1e-9)
                  and np.isclose(sd_of(name, net), J["B"]["spread"][name]["network_sd"], rtol=1e-9))
            fails += not ok
            net = [np.nan if x is None else float(x) for x in net]
            rat[(ens, name)] = bca_interval(name, net, pl)
    print("(b) SD over networks / SD over placements, BCa 95%:")
    for name in MEASURES:
        print(f"    {name:26s} " + "   ".join(f"{e} {rat[(e, name)][0]:.2f} ({rat[(e, name)][1][0]:.2f}-"
                                              f"{rat[(e, name)][1][1]:.2f})" for e in ("E1", "E2")))
    if fails:
        sys.exit(f"{fails} inputs do not reproduce: no figure")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": AXIS, "pdf.fonttype": 42, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 0,
                         "axes.unicode_minus": True})
    FIG_H_IN = 2.1
    fig = plt.figure(figsize=(3.5, FIG_H_IN))
    W, H = 252.0, FIG_H_IN * 72
    xa0, xa1, xb0, xb1, y0 = 56.0, 146.0, 158.0, 249.0, 33.0                    # panel edges in points
    y1 = H - 12.3                                                                # room for the legends above
    axa = fig.add_axes([xa0 / W, y0 / H, (xa1 - xa0) / W, (y1 - y0) / H])
    axb = fig.add_axes([xb0 / W, y0 / H, (xb1 - xb0) / W, (y1 - y0) / H], sharey=axa)
    y = np.arange(len(MEASURES))[::-1].astype(float)
    off = 0.19
    XB_LO, XB_HI = 0.3, 250.0
    clipped = []
    for yy, name in zip(y, MEASURES):
        for d, dy, face in ((s1[name], +off, "white"), (s3[name], -off, INK)):
            axa.plot(np.asarray(d["ci"]) * 100, [yy + dy] * 2, color=INK if face == INK else INK2, lw=0.9,
                     solid_capstyle="butt")
            axa.plot(d["share"] * 100, yy + dy, "o", ms=3.6, mfc=face, mec=INK if face == INK else INK2, mew=0.8,
                     zorder=3)
        for e, dy, col, mk in (("E1", +off, E1_BLUE, "o"), ("E2", -off, E2_ORANGE, "s")):
            r, (lo, hi) = rat[(e, name)]
            lo_draw = max(lo, XB_LO)
            axb.plot([lo_draw, min(hi, XB_HI)], [yy + dy] * 2, color=col, lw=0.9, solid_capstyle="butt")
            if lo < XB_LO:                      # the interval continues below the axis: an arrowhead at the limit
                axb.plot(XB_LO * 1.06, yy + dy, marker="<", ms=3.6, color=col, mew=0, zorder=3, clip_on=False)
                clipped.append(f"{e} {name} (interval {lo:.2f}-{hi:.2f})")
            assert hi <= XB_HI, f"{e} {name}: upper end {hi} beyond the axis"
            axb.plot(r, yy + dy, mk, ms=3.6 if mk == "o" else 3.3, color=col, mec="white", mew=0.4, zorder=4)
    for ax in (axa, axb):
        for yy in y[:-1] - 0.5:
            ax.axhline(yy, color=ROW, lw=0.5, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axa.set_xlim(0, 100)
    axa.set_xticks([0, 25, 50, 75, 100])
    axa.set_xticklabels(["0", "", "50", "", "100"])
    axa.set_yticks(y)
    axa.set_yticklabels(LABELS)
    axa.tick_params(axis="y", pad=2)
    axa.set_ylim(-0.6, len(MEASURES) - 0.4)
    axa.set_xlabel("(a) Seed's share of\nvariance (%)", labelpad=1.5, linespacing=1.0)
    axb.axvline(1, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    axb.set_xscale("log")
    axb.set_xlim(XB_LO, XB_HI)
    axb.set_xticks([1, 10, 100])
    axb.set_xticklabels(["1", "10", "100"])
    axb.minorticks_off()
    plt.setp(axb.get_yticklabels(), visible=False)
    axb.set_xlabel("(b) SD over networks /\nSD over placements", labelpad=1.5, linespacing=1.0)
    la = [Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=INK2, mew=0.8, label="whole range"),
          Line2D([], [], marker="o", ls="", ms=3.6, mfc=INK, mec=INK, label="near the optimum")]
    lb = [Line2D([], [], marker="o", ls="", ms=3.6, color=E1_BLUE, label="E1"),
          Line2D([], [], marker="s", ls="", ms=3.3, color=E2_ORANGE, label="E2")]
    axa.legend(handles=la, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8,
               handletextpad=0.1, columnspacing=0.7, borderaxespad=0.1)
    axb.legend(handles=lb, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8,
               handletextpad=0.1, columnspacing=0.9, borderaxespad=0.1)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "fig3_spread.pdf")
    fig.savefig(out)
    if a.png:
        fig.savefig(out[:-4] + ".png", dpi=300)
    plt.close(fig)
    print(f"arrowheads (interval below {XB_LO}): " + ("; ".join(clipped) if clipped else "none"))
    print(f"written {out}" + (" (and .png)" if a.png else ""))

if __name__ == "__main__":
    main()
