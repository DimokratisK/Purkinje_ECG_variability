"""His part robust run: (1) A1's seed shares recomputed with a REML mixed model (statsmodels), a separate
implementation of the one-way variance components; (2) sensitivity: the same on the networks without a tree under
100 mm only (unbalanced; REML), stage 1's cases with at least 2 such networks."""
import csv, math, sys, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
D = (sys.argv[1] if len(sys.argv) > 1 else "Purkinje/robust").rstrip("/") + "/"
rows = [r for r in csv.DictReader(open(D + "robust_cases.csv")) if r["stage"] == "1"]
split = {r["result"]: r for r in csv.DictReader(open(D + "robust_split.csv"))}
col = [k for k in rows[0] if k.startswith("trees under")][0]
TR = ("V1", "V2", "V3", "V4", "V5", "V6", "none")
def val(name, r):
    f = lambda k: None if r[k] == "" else float(r[k])
    return {"QRS (ms)": lambda: f("QRS (ms)"), "axis (deg)": lambda: f("axis (deg)"),
            "log2 R/S V1": lambda: math.log2(max(float(r["R/S V1"]), 1e-6)),
            "transition (lead number)": lambda: float(TR.index(r["transition"]) + 1),
            "V6 q/R": lambda: f("V6 q/R"), "T checks passed": lambda: float(r["T checks"] or 0),
            "QT (ms)": lambda: f("QT (ms)"), "criteria met": lambda: float(r["criteria met"]),
            "distance to normal": lambda: f("distance")}[name]()
def reml(df, axis=False):
    if axis:   # unit vector: sum of the components of cos and sin
        w = b = 0.0
        for comp in ("c", "s"):
            m = smf.mixedlm(f"{comp} ~ 1", df, groups=df["g"]).fit(reml=True)
            w += float(m.scale); b += float(m.cov_re.iloc[0, 0])
        return w, b
    m = smf.mixedlm("y ~ 1", df, groups=df["g"]).fit(reml=True)
    return float(m.scale), float(m.cov_re.iloc[0, 0])
by = {}
for r in rows:
    by.setdefault(r["case"], []).append(r)
print(f"{'result':26s} {'A1 (file)':>9s} {'REML':>7s}  | without short trees: {'cases':>5s} {'networks':>8s} {'seed share':>10s}")
for name in split:
    full, short_free = [], []
    for c, rs in by.items():
        if len(rs) == 10 and all(r["dropped"] == "" and r["distance"] != "" for r in rs):
            v = [val(name, r) for r in rs]
            if all(x is not None for x in v):
                full += [(c, x) for x in v]
        ok = [r for r in rs if r["dropped"] == "" and r["distance"] != "" and r[col] == ""]
        v = [val(name, r) for r in ok]
        v = [x for x in v if x is not None]
        if len(v) >= 2:
            short_free += [(c, x) for x in v]
    out = []
    for data in (full, short_free):
        df = pd.DataFrame(data, columns=["g", "y"])
        ax = name.startswith("axis")
        if ax:
            df["c"] = np.cos(np.radians(df["y"])); df["s"] = np.sin(np.radians(df["y"]))
        w, b = reml(df, ax)
        out.append((w / (w + b), df["g"].nunique(), len(df)))
    print(f"{name:26s} {float(split[name]['seed share']):9.3f} {out[0][0]:7.3f}  | {'':21s}{out[1][1]:5d} {out[1][2]:8d} {out[1][0]:10.3f}")
