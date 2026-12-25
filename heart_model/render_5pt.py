#!/usr/bin/env python3
"""
render_5pt.py -- pictures of the five stimulus blocks written by place_stimuli_5pt.py, for checking them by eye.

NAME_views.png      (a) septum and paraseptal walls seen from inside the LV (LV lateral wall removed): LV_sept, LV_ant,
                        LV_post must sit on this inner surface
                    (b) the septum seen from inside the RV (RV free wall removed): only RV_sept may show here
                    (c) the RV free wall seen from the septum side (LV removed): RV_mod
                    (d) front, (e) patient's left side, (f) from below (CT axial convention): whole heart,
                        wall transparent
                    Each block is drawn solid in its colour, with a 3 mm sphere at its centre so it shows at this scale.
NAME_closeups.png   one cut through each block, across the wall: the block's tetrahedra (its colour) inside the wall,
                    tissue shaded by cell type (endo light, mid, epi dark); shows that each point is a volume under
                    the cavity surface
NAME_electrodes.png only with --electrodes: the ten electrodes around the heart, from the front and from the left

Usage
  python render_5pt.py NAME_diag.vtu NAME_sites.csv NAME_views.png
  python render_5pt.py NAME_diag.vtu NAME_sites.csv NAME_views.png --electrodes x_coords.dat y_coords.dat z_coords.dat
"""
import argparse
import os

import numpy as np
import pyvista as pv

COLORS = {"LV_sept": "#1f77b4", "LV_ant": "#ff7f0e", "LV_post": "#2ca02c", "RV_mod": "#d62728",
          "RV_sept": "#9467bd"}
LV_TISSUE, RV_TISSUE = "#eadfce", "#c9b49a"
TYPE_RGB = {1: "#f3ead9", 2: "#d9c6a6", 3: "#b39a74"}      # endo, mid, epi
NAMES10 = ["RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]


def read_sites(path):
    rows = [ln.strip().split(",") for ln in open(path, encoding="utf-8") if ln.strip()]
    hdr, rows = rows[0], rows[1:]
    col = {h: i for i, h in enumerate(hdr)}
    out = []
    for r in rows:
        g = lambda k: float(r[col[k]])
        out.append(dict(name=r[col["site"]], did=int(r[col["domain_id"]]), start=g("start_time_ms"),
                        xyz=np.array([g("x"), g("y"), g("z_mm")]),
                        cen=np.array([g("centroid_x"), g("centroid_y"), g("centroid_z")]),
                        tets=int(r[col["tets"]]), veff=g("stimulated_volume_mm3"), depth=g("depth_mm"),
                        chamber=r[col["chamber"]]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("diag")
    ap.add_argument("sites")
    ap.add_argument("out")
    ap.add_argument("--electrodes", nargs=3, default=None, metavar=("X", "Y", "Z"))
    a = ap.parse_args()
    pv.OFF_SCREEN = True

    m = pv.read(a.diag)
    sites = read_sites(a.sites)
    did2name = {s["did"]: s["name"] for s in sites}
    P = np.asarray(m.points)
    z = np.asarray(m.point_data["uvc_longitudinal"])
    itv = np.asarray(m.point_data["uvc_intraventricular"])
    dom = np.asarray(m.cell_data["DOMAIN_ID"]).astype(int)
    ch = np.asarray(m.cell_data["chamber"]).astype(int)
    ctype = np.asarray(m.cell_data["cell_type"]).astype(int) if "cell_type" in m.cell_data else None
    cc = np.asarray(m.cell_centers().points)
    sup = P[z > 0.85].mean(0) - P[z < 0.15].mean(0)
    sup /= np.linalg.norm(sup)
    lv_c, rv_c = P[itv < 0].mean(0), P[itv > 0].mean(0)

    def perp(v):
        return v - np.outer(v @ sup, sup) if v.ndim == 2 else v - (v @ sup) * sup

    to_rv = perp(rv_c - lv_c)
    to_rv /= np.linalg.norm(to_rv)
    surf = m.extract_surface()

    def colored_surface(sub):
        s = sub.extract_surface()
        d = np.asarray(s.cell_data["DOMAIN_ID"]).astype(int)
        c = np.asarray(s.cell_data["chamber"]).astype(int)
        s.cell_data["rgb"] = np.array([pv.Color(COLORS[did2name[k]] if k in did2name else
                                                (LV_TISSUE if q == 1 else RV_TISSUE)).int_rgb
                                       for k, q in zip(d, c)], np.uint8)
        return s

    def camera(pl, cam, focal, up_hint, angle=60):
        pl.camera.position = cam.tolist()
        pl.camera.focal_point = focal.tolist()
        vd = (cam - focal) / np.linalg.norm(cam - focal)
        up = up_hint - (up_hint @ vd) * vd
        pl.camera.up = (up / np.linalg.norm(up)).tolist()
        pl.camera.view_angle = angle

    def blocks(pl, which, spheres=True):
        for s in sites:
            if s["name"] not in which:
                continue
            blk = m.extract_cells(np.where(dom == s["did"])[0]).extract_surface()
            pl.add_mesh(blk, color=COLORS.get(s["name"], "k"))
            if spheres:
                pl.add_mesh(pv.Sphere(radius=3.0, center=s["cen"]), color=COLORS.get(s["name"], "k"), opacity=0.85)
        pts = np.array([s["cen"] for s in sites if s["name"] in which])
        if len(pts):
            pl.add_point_labels(pts, [f"{s['name']} ({s['start']:.0f} ms)" for s in sites if s["name"] in which],
                                font_size=13, point_size=1, shape_opacity=0.6, always_visible=True)

    names_all = [s["name"] for s in sites]
    rel = perp(cc - lv_c) @ to_rv
    pl = pv.Plotter(off_screen=True, shape=(2, 3), window_size=(2400, 1600), border=True)
    pl.subplot(0, 0)
    sub = m.extract_cells(np.where((ch == 1) & (rel > -6.0))[0])
    pl.add_mesh(colored_surface(sub), scalars="rgb", rgb=True, smooth_shading=False)
    blocks(pl, ("LV_sept", "LV_ant", "LV_post"))
    camera(pl, lv_c - 85 * to_rv + 5 * sup, lv_c + 8 * to_rv + 5 * sup, sup)
    pl.add_text("(a) septum and paraseptal walls from inside the LV", font_size=10)
    pl.subplot(0, 1)
    sub = m.extract_cells(np.where(ch == 1)[0])
    pl.add_mesh(colored_surface(sub), scalars="rgb", rgb=True, smooth_shading=False)
    blocks(pl, ("RV_sept",))
    camera(pl, lv_c + 130 * to_rv + 5 * sup, lv_c + 5 * sup, sup)
    pl.add_text("(b) septum from inside the RV (RV free wall removed)", font_size=10)
    pl.subplot(0, 2)
    sub = m.extract_cells(np.where(ch == 2)[0])
    pl.add_mesh(colored_surface(sub), scalars="rgb", rgb=True, smooth_shading=False)
    blocks(pl, ("RV_mod",))
    camera(pl, lv_c - 75 * to_rv + 5 * sup, rv_c + 5 * sup, sup)
    pl.add_text("(c) RV free wall from the septum side (LV removed)", font_size=10)
    ctr = P.mean(0)
    for j, (d, ttl, up) in enumerate(((np.array([0.0, -1.0, 0.0]), "(d) front (patient's left on the right)", (0, 0, 1)),
                                      (np.array([1.0, 0.0, 0.0]), "(e) patient's left side", (0, 0, 1)),
                                      (np.array([0.0, 0.0, -1.0]), "(f) from below (front at the top, patient's left on the right)", (0, -1, 0)))):
        pl.subplot(1, j)
        pl.add_mesh(surf, color="#d9cbb8", opacity=0.22, smooth_shading=False)
        blocks(pl, names_all)
        camera(pl, ctr + 260.0 * d, ctr, np.array(up, float), angle=36)
        pl.add_text(ttl + ", wall transparent", font_size=10)
    pl.screenshot(a.out)
    pl.close()
    print("wrote", a.out)

    # ------------------------------------------------------------------ close-up cuts through each block
    out_c = os.path.splitext(a.out)[0].replace("_views", "") + "_closeups.png"
    pl = pv.Plotter(off_screen=True, shape=(1, len(sites)), window_size=(480 * len(sites), 560), border=True)
    nrm_surf = surf.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=True)
    sid = np.asarray(surf.point_data["vtkOriginalPointIds"])
    for i, s in enumerate(sites):
        pl.subplot(0, i)
        k = int(np.argmin(np.linalg.norm(P[sid] - s["xyz"], axis=1)))
        n_out = np.asarray(nrm_surf.point_data["Normals"])[k]            # out of the tissue, into the cavity
        t = np.cross(n_out, sup)
        if np.linalg.norm(t) < 1e-6:
            t = np.cross(n_out, [1.0, 0.0, 0.0])
        t /= np.linalg.norm(t)
        near = np.where(np.linalg.norm(cc - s["xyz"], axis=1) < 9.0)[0]
        local = m.extract_cells(near)
        sl = local.slice(normal=t, origin=s["xyz"])
        d = np.asarray(sl.cell_data["DOMAIN_ID"]).astype(int)
        ct = np.asarray(sl.cell_data["cell_type"]).astype(int) if "cell_type" in sl.cell_data else np.ones(len(d), int)
        sl.cell_data["rgb"] = np.array([pv.Color(COLORS[did2name[q]] if q in did2name else TYPE_RGB.get(c, "#dddddd")).int_rgb
                                        for q, c in zip(d, ct)], np.uint8)
        pl.add_mesh(sl, scalars="rgb", rgb=True, show_edges=True, edge_color="#6f6f6f", line_width=0.6)
        h = np.cross(t, n_out)                                         # horizontal direction in the picture
        p0 = s["xyz"] - 6.0 * h - 6.5 * n_out + 0.5 * t
        pl.add_mesh(pv.Line(p0, p0 + 2.0 * h), color="k", line_width=5)
        pl.add_point_labels(np.array([p0 + 1.0 * h - 0.8 * n_out]), ["2 mm"], font_size=11, point_size=1,
                            shape_opacity=0.0, always_visible=True)
        camera(pl, s["xyz"] + 30 * t, s["xyz"] - 2.0 * n_out, n_out, angle=28)
        pl.add_text(f"{s['name']}: {s['tets']} tets, {s['veff']:.1f} mm3,\n{s['depth']:.1f} mm deep "
                    f"(cavity at the top)", font_size=9)
    pl.screenshot(out_c)
    pl.close()
    print("wrote", out_c)

    # ------------------------------------------------------------------ electrodes
    if a.electrodes:
        E = np.stack([np.loadtxt(f) for f in a.electrodes], 1)
        names = NAMES10 if len(E) == 10 else [f"E{i + 1}" for i in range(len(E))]
        out_e = os.path.splitext(a.out)[0].replace("_views", "") + "_electrodes.png"
        pl = pv.Plotter(off_screen=True, shape=(2, 2), window_size=(2000, 2000), border=True)
        chest = np.arange(len(E)) >= 4 if len(E) == 10 else np.ones(len(E), bool)
        views = ((0, 0, np.array([0.0, -1.0, 0.0]), (0, 0, 1), False, "all ten, front (patient's left on the right)"),
                 (0, 1, np.array([1.0, 0.0, 0.0]), (0, 0, 1), False, "all ten, from the patient's left (front on the left)"),
                 (1, 0, np.array([0.0, -1.0, 0.0]), (0, 0, 1), True, "chest leads, front"),
                 (1, 1, np.array([0.0, 0.0, -1.0]), (0, -1, 0), True,
                  "chest leads, axial view from the feet (front at the top, patient's left on the right)"))
        for r_, c_, cam_dir, up, zoom, ttl in views:
            pl.subplot(r_, c_)
            pl.add_mesh(surf, color="#d9cbb8", opacity=0.55, smooth_shading=False)
            for s in sites:
                blk = m.extract_cells(np.where(dom == s["did"])[0]).extract_surface()
                pl.add_mesh(blk, color=COLORS.get(s["name"], "k"))
            sel = np.where(chest)[0] if zoom else np.arange(len(E))
            for q in sel:
                pl.add_mesh(pv.Sphere(radius=5.0 if zoom else 8.0, center=E[q]),
                            color="#eb6834" if chest[q] else "#3b6fb6")
            pl.add_point_labels(E[sel], [names[q] for q in sel], font_size=16, point_size=1, shape_opacity=0.5,
                                always_visible=True)
            allp = np.vstack([E[sel], P])
            cen = 0.5 * (allp.min(0) + allp.max(0))
            ext = np.ptp(allp, axis=0)
            pl.enable_parallel_projection()
            camera(pl, cen + cam_dir * 1000.0, cen, np.array(up, float))
            vis = [i for i in range(3) if abs(cam_dir[i]) < 0.5]
            pl.camera.parallel_scale = 0.58 * max(ext[vis])
            pl.add_text(ttl + ("; heart, stimulus blocks" if zoom else ""), font_size=11)
        pl.screenshot(out_e)
        pl.close()
        print("wrote", out_e)


if __name__ == "__main__":
    main()
