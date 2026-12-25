# First look (post hoc): how different are the activation maps of two networks whose ECG summaries match?
# Pairs within E1 and within E2 (same set-up, different seeds), from each beat's beat_activation.vtu (first
# up-crossing of -20 mV, as make_purkinje_run.py measure writes it) and the ECG results in ensemble.json.
import sys, json, itertools, numpy as np, vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n
from scipy.spatial import cKDTree
root = sys.argv[1]
def heart_at(path):
    r = vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(path); r.Update(); g = r.GetOutput()
    at = v2n(g.GetPointData().GetArray("activation_ms")).astype(float); P = v2n(g.GetPoints().GetData()).astype(float)
    mid = v2n(g.GetCellData().GetArray("Mesh_ID")); conn = v2n(g.GetCells().GetConnectivityArray()); off = v2n(g.GetCells().GetOffsetsArray())
    net = np.zeros(len(at), bool)
    for i in np.where(mid == 0)[0]: net[conn[off[i]:off[i + 1]]] = True
    return P[~net], at[~net]
files = {("E1", 1): f"{root}/run_b/beat_activation.vtu"}
files.update({("E1", s): f"{root}/ensemble_E1/seed{s:02d}/beat_activation.vtu" for s in range(2, 11)})
files.update({("E2", s): f"{root}/ensemble_E2/seed{s:02d}/beat_activation.vtu" for s in range(1, 11)})
P0, AT = None, {}
for k, f in files.items():
    P, at = heart_at(f)
    if P0 is None: P0, tree = P, cKDTree(P)
    d, ix = tree.query(P); assert d.max() < 1e-5 and len(set(ix)) == len(P0), (k, d.max())
    a = np.full(len(P0), np.nan); a[ix] = at; AT[k] = a
    assert np.isfinite(a).all() and (a >= 0).all(), (k, "unactivated heart nodes")
print(f"heart nodes per map: {len(P0):,}; every node activated in all 20 beats")
S = {}
for E in ("E1", "E2"):
    for m in json.load(open(f"{root}/ensemble_{E}/ensemble.json"))["members"]:
        v = m["beat_values"]; S[(E, m["seed"])] = dict(met=m["beat"]["met"], qrs=v["QRS (ms)"], trans=v["transition (lead number)"], axis=v["axis (deg)"])
rows = []
for E in ("E1", "E2"):
    for a, b in itertools.combinations(range(1, 11), 2):
        d = AT[(E, b)] - AT[(E, a)]; ad = np.abs(d); sh = np.abs(d - np.median(d))
        sa, sb = S[(E, a)], S[(E, b)]
        rows.append(dict(E=E, a=a, b=b, dmet=abs(sa["met"] - sb["met"]), dqrs=abs(sa["qrs"] - sb["qrs"]), same_tr=sa["trans"] == sb["trans"],
                         daxis=abs(sa["axis"] - sb["axis"]), med=np.median(ad), p95=np.percentile(ad, 95), mx=ad.max(), p95_shift=np.percentile(sh, 95)))
for E in ("E1", "E2"):
    R = [r for r in rows if r["E"] == E]
    p95 = np.array([r["p95"] for r in R]); dq = np.array([r["dqrs"] for r in R])
    print(f"\n{E}: 45 pairs of networks: p95 |dAT| median {np.median(p95):.1f} ms (range {p95.min():.1f}-{p95.max():.1f}); "
          f"Spearman(|dQRS|, p95 |dAT|) = {__import__('scipy.stats', fromlist=['x']).spearmanr(dq, p95)[0]:+.2f}")
    match = [r for r in R if r["dmet"] == 0 and r["dqrs"] <= 2.0 and r["same_tr"]]
    print(f"  pairs with the same criteria met, the same transition and QRS within 2 ms: {len(match)}")
    for r in sorted(match, key=lambda r: -r["p95"]):
        print(f"    seeds {r['a']:2d}-{r['b']:2d}: met {S[(E, r['a'])]['met']}, |dQRS| {r['dqrs']:.1f} ms, |daxis| {r['daxis']:.0f} deg | "
              f"|dAT| median {r['med']:.1f}, p95 {r['p95']:.1f}, max {r['mx']:.1f} ms; p95 after removing the median shift {r['p95_shift']:.1f} ms")
json.dump([{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()} for r in rows],
          open("at_pairs.json", "w"), indent=1)

# --- the same pairs' 12-lead waveforms and criteria (added after the first look). The leads are virtual_test.to_leads'
#     algebra (Wilson terminal), so r matches ensemble.py's check E (verified for the three pairs to 4 decimals).
def leads(d):
    E = {}
    for i in range(1, 11):
        x = np.loadtxt(f"{d}/8-procs/ecglead_{i}.txt", delimiter=","); E[i] = (x[:, 0], x[:, 1])
    t = E[1][0]; RA, LA, LL = E[1][1], E[2][1], E[3][1]; W = (RA + LA + LL) / 3
    L = dict(I=LA - RA, II=LL - RA, III=LL - LA, aVR=RA - (LA + LL) / 2, aVL=LA - (RA + LL) / 2, aVF=LL - (RA + LA) / 2)
    L.update({f"V{k}": E[4 + k][1] - W for k in range(1, 7)})
    return t, L
dirs = {("E1", 1): f"{root}/run_b"}; dirs.update({("E1", s): f"{root}/ensemble_E1/seed{s:02d}" for s in range(2, 11)})
dirs.update({("E2", s): f"{root}/ensemble_E2/seed{s:02d}" for s in range(1, 11)})
ECG = {k: leads(d) for k, d in dirs.items()}
crit = {}
for E in ("E1", "E2"):
    for m in json.load(open(f"{root}/ensemble_{E}/ensemble.json"))["members"]: crit[(E, m["seed"])] = m["beat"]["crit"]
def r12(ka, kb, t1=130.0):
    (ta, La), (tb, Lb) = ECG[ka], ECG[kb]; g = np.arange(0, t1 + 1e-9, 0.1)
    rs = [np.corrcoef(np.interp(g, ta, La[l]), np.interp(g, tb, Lb[l]))[0, 1] for l in La]
    return float(np.median(rs)), float(np.min(rs))
print("\n12-lead agreement over 0-130 ms (median and lowest r of the 12 leads) and the criteria each pair fails:")
for r in rows:
    r["r_med"], r["r_min"] = r12((r["E"], r["a"]), (r["E"], r["b"]))
for E in ("E1", "E2"):
    R = [r for r in rows if r["E"] == E]; rm = np.array([r["r_med"] for r in R]); p95 = np.array([r["p95"] for r in R])
    print(f"{E}: all 45 pairs: median r {np.median(rm):.3f} (range {rm.min():.3f}-{rm.max():.3f}); Spearman(median r, p95 |dAT|) {__import__('scipy.stats', fromlist=['x']).spearmanr(rm, p95)[0]:+.2f}")
    for r in sorted([r for r in R if r["dmet"] == 0 and r["dqrs"] <= 2.0 and r["same_tr"]], key=lambda r: -r["p95"]):
        fa = sorted(k for k, v in crit[(E, r["a"])].items() if not v); fb = sorted(k for k, v in crit[(E, r["b"])].items() if not v)
        print(f"   seeds {r['a']}-{r['b']}: r median {r['r_med']:.3f}, lowest {r['r_min']:.3f}; fails {fa} vs {fb}; p95 |dAT| {r['p95']:.1f} ms")
    best = sorted(R, key=lambda r: -r["r_med"])[:3]
    for r in best:
        print(f"   most alike ECGs: seeds {r['a']}-{r['b']}: r median {r['r_med']:.3f}, lowest {r['r_min']:.3f}; |dQRS| {r['dqrs']:.1f} ms; p95 |dAT| {r['p95']:.1f} ms, median {r['med']:.1f} ms")

# --- pairs whose ECGs would pass our own check E as "the same" (same pass/fail on all 7 criteria, QRS within 5 ms,
#     median 12-lead r >= 0.95 over 0-130 ms)
print("\npairs passing check E against each other:")
for r in rows:
    same = crit[(r["E"], r["a"])] == crit[(r["E"], r["b"])]
    if same and r["dqrs"] <= 5.0 and r["r_med"] >= 0.95:
        print(f"   {r['E']} seeds {r['a']}-{r['b']}: met {S[(r['E'], r['a'])]['met']}, |dQRS| {r['dqrs']:.1f} ms, r median {r['r_med']:.4f} (lowest lead {r['r_min']:.4f}) | "
              f"|dAT| median {r['med']:.1f}, p95 {r['p95']:.1f}, max {r['mx']:.1f} ms; p95 after removing the median shift {r['p95_shift']:.1f} ms")
tot = [np.nanmax(a) - np.nanmin(a) for a in AT.values()]; print(f"total activation time over the 20 beats: {min(tot):.1f}-{max(tot):.1f} ms")
