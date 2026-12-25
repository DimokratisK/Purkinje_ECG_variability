#!/usr/bin/env python3
"""
make_standard_electrodes.py -- the 10 electrodes of a clinical 12-lead ECG, placed around a ventricular mesh that
                               sits in its CT (patient) frame, for svMultiPhysics' pseudo-ECG (no torso in the model).

Reads  a ventricular mesh with UVC point data (uvc_longitudinal, uvc_transmural, uvc_intraventricular), coordinates
       in mm in the patient frame LPS: x to the patient's left, y posterior, z superior (checked from the anatomy).
Writes x_coords.dat, y_coords.dat, z_coords.dat (order RA, LA, LL, RL, V1-V6, one value per line),
       electrodes_report.txt and electrodes_views.png.

Rules [basis]
  V1  4th intercostal space, right sternal border                  [AHA electrode placement]
  V2  4th intercostal space, left sternal border                   [AHA]
  V3  midway between V2 and V4                                      [AHA]
  V4  5th intercostal space, mid-clavicular line                    [AHA]; the apical impulse is normally there
      [Harrison's], so V4 is anchored on the chest wall in front of the LV apex
  V5  anterior axillary line, same horizontal level as V4           [AHA]
  V6  mid-axillary line, same horizontal level as V4 and V5         [AHA]
  RA, LA on the wrists and LL, RL above the ankles                  [AHA]; electrically the limbs extend the torso,
      so in a model without limbs they go where the arms and legs join the torso (shoulder and hip joints)
Assumptions (adult averages; the data has no torso, so these are estimates -- change them with the options):
  mid-clavicular line 90 mm left of the midline (clavicle ~150 mm, sternoclavicular joint ~20 mm from the midline);
  sternal borders 20 mm either side of the midline; 4th intercostal space at the sternum 35 mm above the 5th at the
  mid-clavicular line; chest cross-section at V4's level an ellipse 310 x 230 mm (width x depth); skin at the sternum
  30 mm in front of the heart; shoulder joints 175 mm from the midline and 110 mm above V1/V2; hip joints 90 mm from
  the midline and 330 mm below V4.

Usage
  python make_standard_electrodes.py --mesh ventricles_layers.vtu --outdir electrodes_standard
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

NAMES = ["RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--outdir", default="electrodes_standard")
    ap.add_argument("--mcl", type=float, default=90.0, help="mm, mid-clavicular line from the midline")
    ap.add_argument("--sternal", type=float, default=20.0, help="mm, V1/V2 from the midline")
    ap.add_argument("--ics-up", type=float, default=35.0, help="mm, V1/V2 above V4")
    ap.add_argument("--half-width", type=float, default=155.0, help="mm, chest half-width at V4's level")
    ap.add_argument("--half-depth", type=float, default=115.0, help="mm, chest half-depth at V4's level")
    ap.add_argument("--sternum-gap", type=float, default=30.0, help="mm, skin at the sternum in front of the heart")
    ap.add_argument("--shoulder", type=float, nargs=2, default=(175.0, 110.0),
                    help="mm from the midline, mm above V1/V2")
    ap.add_argument("--hip", type=float, nargs=2, default=(90.0, 330.0), help="mm from the midline, mm below V4")
    ap.add_argument("--old", nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="optional old x/y/z_coords.dat, drawn for comparison")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    out = []

    def log(s=""):
        print(s, flush=True)
        out.append(s)

    m = pv.read(a.mesh)
    P = np.asarray(m.points, float)
    z = np.asarray(m.point_data["uvc_longitudinal"], float)
    tm = np.asarray(m.point_data["uvc_transmural"], float)
    itv = np.asarray(m.point_data["uvc_intraventricular"], float)
    lv, rv = itv < 0, itv > 0
    S = np.asarray(m.extract_surface().points, float)

    # ---------------------------------------------------------------- frame check (LPS) and the apex
    apex_c, base_c = P[lv & (z < 0.03)].mean(0), P[lv & (z > 0.97)].mean(0)
    u_apex = (apex_c - base_c) / np.linalg.norm(apex_c - base_c)
    d_rv = P[rv].mean(0) - P[lv].mean(0)
    ok = (d_rv[0] < 0) and (d_rv[1] < 0) and (u_apex[0] > 0) and (u_apex[2] < 0)
    log("make_standard_electrodes.py | " + a.mesh)
    log(f"  frame check (x left, y posterior, z superior): RV centroid {-d_rv[0]:.0f} mm right and {-d_rv[1]:.0f} mm "
        f"anterior of the LV's; apex direction {u_apex.round(2)} (left {u_apex[0]:+.2f}, posterior {u_apex[1]:+.2f}, "
        f"superior {u_apex[2]:+.2f}) -> {'OK' if ok else 'NOT the expected LPS frame'}")
    if not ok:
        sys.exit("stopped: the mesh is not in the expected patient frame")
    epi = lv & (tm > 0.9)
    k_apex = np.where(epi)[0][np.argmax(P[epi] @ u_apex)]
    A = P[k_apex]
    log(f"  LV epicardial apex (furthest along the long axis): {A.round(1)}")

    # ---------------------------------------------------------------- body landmarks
    x_mid = A[0] - a.mcl                                    # V4 (mid-clavicular line) sits in front of the apex
    z4 = A[2]                                               # 5th intercostal space = apex-beat level
    z12 = z4 + a.ics_up
    near_mid = (np.abs(P[:, 0] - x_mid) < 25.0) & (P[:, 2] > z4 - 20.0) & (P[:, 2] < z12 + 30.0)
    y_heart_front = P[near_mid, 1].min() if near_mid.any() else P[:, 1].min()
    y_skin = y_heart_front - a.sternum_gap                  # anterior skin at the sternum
    ha, hb = a.half_width, a.half_depth
    yc = y_skin + hb                                        # chest ellipse centre (depth)

    def wall(theta):        # point on the chest ellipse; theta from the anterior midline toward the left (deg)
        t = np.radians(theta)
        return np.array([x_mid + ha * np.sin(t), yc - hb * np.cos(t)])

    def theta_at(dx):
        return np.degrees(np.arcsin(np.clip(dx / ha, -1, 1)))

    th = {"V1": theta_at(-a.sternal), "V2": theta_at(a.sternal), "V4": theta_at(a.mcl), "V6": 90.0}
    th["V3"] = 0.5 * (th["V2"] + th["V4"])
    th["V5"] = 0.5 * (th["V4"] + th["V6"])                  # anterior axillary line, between V4 and V6
    zlev = {"V1": z12, "V2": z12, "V3": 0.5 * (z12 + z4), "V4": z4, "V5": z4, "V6": z4}
    E = {}
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        xy = wall(th[v])
        E[v] = np.array([xy[0], xy[1], zlev[v]])
    sh_x, sh_up = a.shoulder
    hp_x, hp_dn = a.hip
    E["RA"] = np.array([x_mid - sh_x, yc, z12 + sh_up])
    E["LA"] = np.array([x_mid + sh_x, yc, z12 + sh_up])
    E["LL"] = np.array([x_mid + hp_x, yc, z4 - hp_dn])
    E["RL"] = np.array([x_mid - hp_x, yc, z4 - hp_dn])
    X = np.array([E[n] for n in NAMES])

    # ---------------------------------------------------------------- checks
    tree = cKDTree(S)
    dist, _ = tree.query(X)
    zsl = np.abs(P[:, 2] - z4) < 5.0                         # heart cross-section at V4's level
    inside_margin = np.inf
    if zsl.any():
        q = P[zsl]
        r = np.sqrt(((q[:, 0] - x_mid) / ha) ** 2 + ((q[:, 1] - yc) / hb) ** 2)
        inside_margin = float((1 - r.max()) * min(ha, hb))
    cen = P.mean(0)
    log("\n  positions (mm, patient frame) and their place relative to the heart's centre")
    log("    name        x        y        z |   left posterior superior | nearest heart surface")
    for n, e, dd in zip(NAMES, X, dist):
        rr = e - cen
        log(f"    {n:3s} {e[0]:8.1f} {e[1]:8.1f} {e[2]:8.1f} | {rr[0]:6.0f} {rr[1]:9.0f} {rr[2]:8.0f} | {dd:6.0f} mm")
    I_, II_, III_ = E["LA"] - E["RA"], E["LL"] - E["RA"], E["LL"] - E["LA"]
    ang = lambda v: np.degrees(np.arctan2(-v[2], v[0]))      # frontal plane, + = toward inferior
    log(f"\n  limb-lead axes in the frontal plane (Einthoven: I 0, II +60, III +120 deg): I {ang(I_):+.0f}, "
        f"II {ang(II_):+.0f}, III {ang(III_):+.0f} deg; out of the frontal plane: I {np.degrees(np.arcsin(I_[1] / np.linalg.norm(I_))):+.0f}, "
        f"II {np.degrees(np.arcsin(II_[1] / np.linalg.norm(II_))):+.0f} deg")
    log(f"  precordial angles from the anterior midline toward the left: " +
        ", ".join(f"{v} {th[v]:.0f}" for v in ("V1", "V2", "V3", "V4", "V5", "V6")) + " deg")
    checks = [("chest wall clears the heart at V4's level", inside_margin >= 10.0, f"{inside_margin:.0f} mm (min 10)"),
              ("chest electrodes outside the heart", bool(np.all(dist[4:] >= 10.0)),
               f"nearest {dist[4:].min():.0f} mm (min 10)"),
              ("V4 over the apex", 10.0 <= dist[7] <= 40.0, f"{dist[7]:.0f} mm from the heart (10-40)")]
    log("")
    for nm, okc, det in checks:
        log(f"  [{'PASS' if okc else 'FAIL'}] {nm}: {det}")
    log("\n  assumptions: mid-clavicular line %g mm, sternal borders +-%g mm from the midline; V1/V2 %g mm above V4; "
        "chest %g x %g mm at V4's level, skin %g mm in front of the heart at the sternum; shoulder joints %g mm out, "
        "%g mm above V1/V2; hip joints %g mm out, %g mm below V4" % (a.mcl, a.sternal, a.ics_up, 2 * ha, 2 * hb,
                                                                    a.sternum_gap, sh_x, sh_up, hp_x, hp_dn))
    if not all(c[1] for c in checks):
        with open(os.path.join(a.outdir, "electrodes_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        sys.exit("stopped: a check failed; files not written")
    for k, nm in enumerate(("x", "y", "z")):
        with open(os.path.join(a.outdir, f"{nm}_coords.dat"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(f"{v:.4f}" for v in X[:, k]) + "\n")
    with open(os.path.join(a.outdir, "electrodes_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- picture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old = None
    if a.old:
        old = np.c_[[np.loadtxt(f) for f in a.old]].T
    sub = P[::7]
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    t = np.linspace(0, 2 * np.pi, 200)
    for ax, (i, j), ttl in ((axs[0], (0, 2), "Front view (patient's left to the right)"),
                            (axs[1], (0, 1), "From above (anterior at the bottom)")):
        ax.scatter(sub[:, i], sub[:, j], s=0.3, c="0.6", alpha=0.4, rasterized=True)
        if (i, j) == (0, 1):
            ax.plot(x_mid + ha * np.sin(t), yc - hb * np.cos(t), color="0.3", lw=0.8, ls="--")
            ax.invert_yaxis()
        if old is not None:
            ax.scatter(old[:, i], old[:, j], s=30, facecolor="none", edgecolor="0.45", lw=1.0)
            for n, e in zip(NAMES, old):
                ax.annotate(n, (e[i], e[j]), xytext=(4, -10), textcoords="offset points", fontsize=8, color="0.45")
        ax.scatter(X[:, i], X[:, j], s=40, c="#eb6834", edgecolor="k", lw=0.5, zorder=5)
        for n, e in zip(NAMES, X):
            ax.annotate(n, (e[i], e[j]), xytext=(4, 4), textcoords="offset points", fontsize=9, fontweight="bold")
        ax.axvline(x_mid, color="0.7", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("x, patient's left (mm)")
        ax.set_ylabel("z, superior (mm)" if j == 2 else "y, posterior (mm)")
        ax.set_title(ttl, fontsize=11)
        ax.grid(alpha=0.25)
    fig.suptitle("Standard 12-lead electrodes (orange)" + (", earlier layout (grey circles)" if old is not None else "")
                 + "; dashed: assumed chest outline at V4's level; vertical line: midline", fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(a.outdir, "electrodes_views.png"), dpi=110)
    log(f"\n  wrote {a.outdir}/x_coords.dat, y_coords.dat, z_coords.dat, electrodes_report.txt, electrodes_views.png")
    with open(os.path.join(a.outdir, "electrodes_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
