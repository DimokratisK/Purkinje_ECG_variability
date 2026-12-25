# Does a seed NUMBER carry any consistent effect across set-ups? A two-way (set-up x seed number) split of A1's
# stage-1 networks (robust_cases.csv), beside A1's one-way shares recomputed as search_network.py does them.
import sys, csv, math, collections, numpy as np
from scipy import stats
rows=[r for r in csv.DictReader(open(sys.argv[1])) if r["stage"]=="1"]
TR=("V1","V2","V3","V4","V5","V6","none")
def f(r,k):
    v=r[k]
    if k=="axis (deg)": a=math.radians(float(v)); return [math.cos(a), math.sin(a)]
    if k=="transition": return [float(TR.index(v)+1)]
    if k=="R/S V1": return [math.log2(max(float(v),1e-6))]
    if k=="T checks": return [float(v or 0)]
    return [float(v)]
M=[("QRS (ms)","QRS (ms)"),("axis (deg)","axis (deg)"),("log2 R/S V1","R/S V1"),("transition","transition"),("V6 q/R","V6 q/R"),
   ("T checks passed","T checks"),("QT (ms)","QT (ms)"),("criteria met","criteria met"),("distance","distance"),
   ("LV_post cable (mm)","LV_post cable (mm)"),("LV_ant cable (mm)","LV_ant cable (mm)"),("LV_sept cable (mm)","LV_sept cable (mm)"),
   ("RV_sept cable (mm)","RV_sept cable (mm)"),("RV_mod cable (mm)","RV_mod cable (mm)"),("RV septal face (ms)","RV septal face median (ms)")]
by=collections.defaultdict(dict)
for r in rows: by[r["case"]][int(r["seed"])]=r
cases=[c for c,d in by.items() if sorted(d)==list(range(1,11)) and all(d[s]["QRS (ms)"]!="" and d[s]["distance"]!="" for s in d)]
print("stage-1 cases with every network scored:", len(cases), "(A1 reports 239)\n")
print(f"{'measure':20s} {'A1 one-way':>10s} | {'seed number, share':>18s} {'F':>6s} {'p':>6s} | mean by seed number 1..10")
for name,k in M:
    Y=np.array([[f(by[c][s],k) for s in range(1,11)] for c in cases])           # cases x seeds x d
    n,m,_=Y.shape
    w=Y.var(axis=1,ddof=1).sum(-1); within=w.mean(); between=max(0,Y.mean(1).var(axis=0,ddof=1).sum()-within/m)
    share1=within/(within+between)
    g=Y.mean((0,1)); cm=Y.mean(1); sm=Y.mean(0)
    ss_seed=n*((sm-g)**2).sum(); ss_case=m*((cm-g)**2).sum(); ss_tot=((Y-g)**2).sum(); ss_res=ss_tot-ss_seed-ss_case
    df_s,df_r=m-1,(n-1)*(m-1); ms_s,ms_r=ss_seed/df_s,ss_res/df_r; F=ms_s/ms_r; p=stats.f.sf(F,df_s,df_r)
    v_s=max(0,(ms_s-ms_r)/n); v_c=max(0,(ss_case/(n-1)-ms_r)/m); share_num=v_s/(v_s+v_c+ms_r)
    means=" ".join(f"{x:.3g}" for x in (sm[:,0] if Y.shape[2]==1 else np.degrees(np.arctan2(sm[:,1],sm[:,0]))))
    print(f"{name:20s} {share1:10.2f} | {share_num:18.3f} {F:6.2f} {p:6.3f} | {means}")
Y=np.array([[float(by[c][s]["criteria met"]) for s in range(1,11)] for c in cases]); best=np.zeros(10)
for row in Y: wv=(row==row.max()); best+=wv/wv.sum()
print("\nshare of set-ups whose best network comes from seed 1..10:", " ".join(f"{b/len(cases):.3f}" for b in best))
# how different are two networks of the same set-up? the median over set-ups of each case's range of criteria met
rng=Y.max(1)-Y.min(1); print("range of criteria met over a set-up's ten seeds: median", np.median(rng), "| distribution", dict(sorted(collections.Counter(rng.astype(int)).items())))
