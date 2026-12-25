"""B's code on R28 (the control, healthy_01_5pt/run_sept2: 98 frames, ecglead files), without members.
1. The geometry: each electrode moved along the cylinder by r_e * alpha (phi = 0) equals chest_electrodes.py's
   'turned alpha' placement; distance 0 leaves the electrodes in place.
2. The standard placement from the frames against the ecglead files (chest_electrodes.py's check A, r >= 0.998).
3. A placement with every distance 0 scores as the standard placement; 6 random placements scored."""
import os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import ensemble as en
import chest_electrodes as ce
import virtual_test as vt

run = "healthy_01_5pt/run_sept2"
F = en.selected_frames(run, 120.0, 10.0)
E, P = F["E"], F["P"]
c = P.mean(0)
# 1. geometry against chest_electrodes' turns
ok_geo = True
for alpha in (-20, 10, 30, 60):
    want = [p for p in ce.placements(E, c) if p[0] == f"turned {alpha:+d} deg"][0][3]
    got = E.copy()
    for e in range(4, 10):
        dx, dy = E[e, 0] - c[0], E[e, 1] - c[1]
        r, a0 = np.hypot(dx, dy), np.arctan2(dx, -dy)
        d = r * np.radians(alpha)                     # arc length for the turn
        a1 = a0 + d * np.cos(0.0) / r
        got[e, 0], got[e, 1], got[e, 2] = c[0] + r * np.sin(a1), c[1] - r * np.cos(a1), E[e, 2] + d * np.sin(0.0)
    err = np.abs(got - want).max()
    ok_geo &= err < 1e-9
    print(f"  turned {alpha:+d} deg: largest difference {err:.1e} mm")
pl = en.random_placements(E, c, 6, 2027)
dists = np.array([d for _, d in pl])
print(f"  random placements: distances {dists.min():.1f}-{dists.max():.1f} mm, mean {dists.mean():.1f}; "
      f"limb electrodes kept: {all(np.array_equal(Ed[:4], E[:4]) for Ed, _ in pl)}; "
      f"distance to the axis kept: {max(abs(np.hypot(*(Ed[4:, :2] - c[:2]).T) - np.hypot(*(E[4:, :2] - c[:2]).T)).max() for Ed, _ in pl):.1e} mm")
# moved distance on the cylinder equals the drawn distance
dd = []
for Ed, d in pl:
    for e in range(4, 10):
        r = np.hypot(*(E[e, :2] - c[:2]))
        a0, a1 = np.arctan2(E[e, 0] - c[0], -(E[e, 1] - c[1])), np.arctan2(Ed[e, 0] - c[0], -(Ed[e, 1] - c[1]))
        arc = r * ((a1 - a0 + np.pi) % (2 * np.pi) - np.pi)
        dd.append(abs(np.hypot(arc, Ed[e, 2] - E[e, 2]) - d[e - 4]))
print(f"  moved distance on the cylinder's surface = drawn distance: largest difference {max(dd):.1e} mm")
# 2-3. scoring
D = [np.loadtxt(os.path.join(run, "8-procs", f"ecglead_{k}.txt"), delimiter=",") for k in range(1, 11)]
tf = D[0][:, 0]
Xf = vt.to_leads(np.stack([d[:, 1] for d in D], 1))
zero = [(E.copy(), [0.0] * 6)]
std, sc = en.placement_scores([F], [tf], [1.0], zero + pl, 60, log=print)
tt = F["tt"]
k = np.array([int(np.argmin(np.abs(tf - t))) for t in tt])
Xr = vt.to_leads(np.r_[np.zeros((1, 10)), std[0]])
q = tt <= 120.0
rq = min(float(np.corrcoef(Xf[k][q, j], Xr[q, j])[0, 1]) for j in range(12))
rb = min(float(np.corrcoef(Xf[k][:, j], Xr[:, j])[0, 1]) for j in range(12))
s_file = vt.score(tf, Xf, 1.0)
s0, s_zero = sc[0][0], sc[0][1]
print(f"  check A: lowest correlation {rq:.5f} (QRS) / {rb:.5f} (beat): {'pass' if min(rq, rb) >= 0.998 else 'FAIL'}")
print(f"  standard from frames {s0['met']}/7 transition {s0['rules']['transition']}; files {s_file['met']}/7 "
      f"transition {s_file['rules']['transition']}; distance-0 placement equal to standard: "
      f"{s_zero['met'] == s0['met'] and s_zero['rules'] == s0['rules']}")
for i, s in enumerate(sc[0][2:], 1):
    v = en.values(s)
    print(f"  placement {i} (moved {' '.join(f'{x:.0f}' for x in pl[i - 1][1])} mm): transition {s['rules']['transition']}, "
          f"R/S V1 {s['rules']['rs']['V1']:.2f}, criteria {s['met']}/7, axis {v['axis (deg)']:.0f} (standard "
          f"{en.values(s0)['axis (deg)']:.0f})")
print("geometry", "pass" if ok_geo else "FAIL")
