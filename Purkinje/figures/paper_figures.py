#!/usr/bin/env python3
"""Figures 1, 2 and 4 of the EMBC 2027 draft, drawn from the full beats' own outputs (no new simulations).

Fig. 1  run_b's Purkinje network (the full beat of the best setup of the seed-1 search, seed 1), structure only, on a
        see-through heart: (a) the three left-ventricular trees seen from the patient's left, (b) the two
        right-ventricular trees seen from the front; the other ventricle's trees in grey; dots at the roots (the
        fascicular sites). Network: run_b/purkinje.vtu, split into its five trees by connectivity; each tree is named
        from run_b/network.json (per site: its node count and its first element, whose free end is the root).
Fig. 2  run_b and E1's seed 4, whose ECGs are equal by check E (log.md, section 23, 10 Dec): the activation time of
        each beat on the heart's surface seen from the front (white isochrones every 10 ms), with its network drawn
        through the wall at 0.8 opacity, and the absolute difference of the two maps, |seed 4 - run_b|, on a one-hue
        light-to-dark scale (pale = the two beats agree), with its 10 ms contour. Activation is each beat's own
        beat_activation.vtu (first up-crossing of -20 mV, as make_purkinje_run.py measure writes it). The script
        prints the difference's statistics over all heart nodes.
Fig. 4  The 12 leads over the full beat: the ten beats of E1 as a filled band and the ten of E2 as an outlined band
        (lowest to highest value at each time; outline so that the two ensembles stay apart in greyscale), run_b's
        beat, and the surrogate's prediction for run_b's network (robust/robust_ecg.npz, key reference_seed01, the key
        ensemble.py used). Leads by virtual_test.to_leads (imported from Purkinje/scripts), as in ensemble.py. Each
        lead's name sits at the end of its trace, on its baseline: every beat is flat after 420 ms.
(Fig. 3 is drawn by paper_fig_spread.py.)

Version of 20 Dec 2026 (draft v6), from the version of 16 Dec (drafts v3-v5, network at 0.8 opacity): new Fig. 1
(the network's structure, asked for in review); the activation figure, now Fig. 2, shows in (c) the
absolute difference on a one-hue orange ramp from pale (0 ms) to dark (30 ms and more) in place of the signed
difference on blue <-> red; files named by the new figure numbers (fig1_network.pdf, fig2_activation.pdf,
fig4_ecg.pdf). Data, views and the other encodings are unchanged.
Version of 22 Dec 2026 (draft v7): Fig. 4 188 pt tall (was 200), with the same 23 pt above and below the panels;
the twelve panels 3 pt shorter each (31 pt).

Sizes: 3.5 in wide (the IEEEtran column); Fig. 1 1.806 in, Fig. 2 1.944 in and Fig. 4 2.611 in tall. All text 8 pt in a
Times-style font (STIX, shipped with matplotlib) and black, as the IEEE conference template asks for figure labels.
Colours follow the dataviz reference palette: E1 blue #257de0, E2 orange #f47230; activation time on the blue ramp
(light = early); the difference on an orange one-hue ramp (the second sequential context takes the next categorical
hue); the trees: left septal blue, anterior orange, posterior aqua (validated all-pairs), right septal violet,
moderator band magenta (validated as a pair); the two ventricles' trees are coloured in separate panels.

Usage, from SimVascular_project_files:
  python3 Purkinje/draft_files/v7/paper_figures.py [--purkinje Purkinje] [--out <this script's folder>] [--png]
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, AXIS, ROW = "#191919", "#8c8c8c", "#e3e3e3"
E1_BLUE, E2_ORANGE, RUNB_BLUE = "#257de0", "#f47230", "#0f4a96"
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]       # steps 100..700
TREES = [("LV_sept", "septal", "#257de0"), ("LV_ant", "anterior", "#f47230"), ("LV_post", "posterior", "#00b894"),
         ("RV_sept", "septal", "#6a4ce2"), ("RV_mod", "moderator band", "#ee7fac")]   # network.json site names
CONTEXT, HEART_GREY = "#c4c4c4", "#bdbdbd"
FONT = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "pdf.fonttype": 42, "axes.unicode_minus": True}


# ---------------------------------------------------------------- colour helpers (OKLab, for the one-hue ramp)
def _hex2rgb(h): return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
def _lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def _delin(c): return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
def rgb2oklab(rgb): return _M2 @ np.cbrt(_M1 @ _lin(rgb))
def oklab2rgb(lab): return np.clip(_delin(np.linalg.inv(_M1) @ (np.linalg.inv(_M2) @ lab) ** 3), 0, 1)
def oklch2rgb(L, C, h_deg):
    h = np.radians(h_deg); return oklab2rgb(np.array([L, C * np.cos(h), C * np.sin(h)]))

def one_hue_ramp(hex_color, n=13, L_light=0.955, L_dark=0.40):
    """A light-to-dark ramp at the hue of `hex_color` (OKLCH), lightness evenly spaced; chroma low at the light end,
    the colour's own at its own lightness, lower towards the dark end so that every step stays in the sRGB gamut."""
    lab = rgb2oklab(_hex2rgb(hex_color)); L0, C0 = lab[0], float(np.hypot(lab[1], lab[2]))
    h = float(np.degrees(np.arctan2(lab[2], lab[1])))
    cols = []
    for L in np.linspace(L_light, L_dark, n):
        C = C0 * (L_light - L) / (L_light - L0) if L > L0 else C0 * (0.62 + 0.38 * (L - L_dark) / (L0 - L_dark))
        C = max(C, 0.025)
        while True:                                   # largest chroma <= C that is in gamut
            hr = np.radians(h); lab_c = np.array([L, C * np.cos(hr), C * np.sin(hr)])
            raw = _delin(np.linalg.inv(_M1) @ (np.linalg.inv(_M2) @ lab_c) ** 3)
            if raw.min() >= -1e-6 and raw.max() <= 1 + 1e-6: break
            C -= 0.002
        cols.append(np.clip(raw, 0, 1))
    Ls = [rgb2oklab(c)[0] for c in cols]
    assert all(np.diff(Ls) < 0), "the ramp must darken monotonically"
    return cols


# ---------------------------------------------------------------- data
def read_vtu(path):
    import vtk
    r = vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(path); r.Update(); return r.GetOutput()

def split_meshes(g):
    """Heart (Mesh_ID 1) surface and network (Mesh_ID 0) lines of one beat_activation.vtu."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    mid = v2n(g.GetCellData().GetArray("Mesh_ID"))
    out = {}
    for name, m in (("heart", 1), ("network", 0)):
        ids = vtk.vtkIdList()
        for i in np.where(mid == m)[0]: ids.InsertNextId(int(i))
        ex = vtk.vtkExtractCells(); ex.SetInputData(g); ex.SetCellList(ids); ex.Update()
        if name == "heart":
            f = vtk.vtkDataSetSurfaceFilter(); f.SetInputConnection(ex.GetOutputPort())
            nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(f.GetOutputPort()); nm.SplittingOff(); nm.Update()
            out[name] = nm.GetOutput(); out["heart_grid"] = ex.GetOutput()
        else:
            f = vtk.vtkGeometryFilter(); f.SetInputConnection(ex.GetOutputPort()); f.Update(); out[name] = f.GetOutput()
    return out

def heart_at(grid):
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    return v2n(grid.GetPoints().GetData()).astype(float), v2n(grid.GetPointData().GetArray("activation_ms")).astype(float)

def electrodes(run_dir):
    xyz = [np.loadtxt(os.path.join(run_dir, f"{a}_coords.dat")) for a in "xyz"]
    return np.stack(xyz, 1)          # rows: RA, LA, LL, RL, V1..V6

def leads_of(P, beat_dir):
    sys.path.insert(0, os.path.join(P, "scripts")); import virtual_test as vt
    E = [np.loadtxt(os.path.join(beat_dir, "8-procs", f"ecglead_{k}.txt"), delimiter=",", ndmin=2) for k in range(1, 11)]
    return E[0][:, 0], vt.to_leads(np.stack([e[:, 1] for e in E], 1)), list(vt.LEADS)


# ---------------------------------------------------------------- Fig. 1
def trees_of(P):
    """run_b's network split into its five trees: points, line elements, tree index per element (TREES order) and
    the root node of each tree. A tree is a connected component; network.json names it (node count and first
    element, 0-based, whose free end is the root)."""
    import json
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    g = read_vtu(os.path.join(P, "run_b", "purkinje.vtu"))
    X = v2n(g.GetPoints().GetData()).astype(float)
    E = v2n(g.GetCells().GetConnectivityArray()).reshape(-1, 2)
    assert len(E) == g.GetNumberOfCells(), "the network must be two-node line elements"
    n = len(X); k, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)),
                                               directed=False)
    J = json.load(open(os.path.join(P, "run_b", "network.json")))
    deg = np.bincount(E.ravel(), minlength=n)
    assert k == len(TREES) == len(J["per_site"]), f"{k} components for {len(TREES)} trees"
    tree_of_comp, roots = {}, []
    for t, (site, _, _) in enumerate(TREES):
        d = J["per_site"][site]; e0, e1 = d["first_elements"]
        shared = set(E[e0]) & set(E[e1]); free = [int(v) for v in E[e0] if v not in shared and deg[v] == 1]
        assert len(shared) == 1 and len(free) == 1, f"{site}: the first element's free end is not a root"
        c = comp[free[0]]; assert int((comp == c).sum()) == d["nodes"], f"{site}: node count differs from network.json"
        tree_of_comp[c] = t; roots.append(free[0])
    tree = np.array([tree_of_comp[c] for c in comp[E[:, 0]]])
    return X, E, tree, roots

def lines_poly(X, E):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(X), deep=1))
    off = numpy_to_vtkIdTypeArray(np.arange(0, 2 * len(E) + 1, 2, dtype=np.int64), deep=1)
    con = numpy_to_vtkIdTypeArray(np.ascontiguousarray(E, dtype=np.int64).ravel(), deep=1)
    ca = vtk.vtkCellArray(); ca.SetData(off, con)
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetLines(ca); return pd

def render_network(heart, X, E, tree, roots, shown, view, size, lw=3.0, ctx_lw=1.4):
    """Off-screen render: the heart see-through (depth peeling), the trees in `shown` in their colours, the others
    in grey, dots at the shown trees' roots."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetSize(*size); win.SetAlphaBitPlanes(1)
    win.SetMultiSamples(0)
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); win.AddRenderer(ren)
    ren.SetUseDepthPeeling(1); ren.SetMaximumNumberOfPeels(24); ren.SetOcclusionRatio(0.0)
    m = vtk.vtkPolyDataMapper(); m.SetInputData(heart); m.ScalarVisibilityOff()
    a = vtk.vtkActor(); a.SetMapper(m); p = a.GetProperty(); p.SetColor(*_hex2rgb(HEART_GREY)); p.SetOpacity(0.16)
    p.SetAmbient(0.55); p.SetDiffuse(0.5); p.SetSpecular(0.0); ren.AddActor(a)
    for t, (_, _, col) in enumerate(TREES):
        nm = vtk.vtkPolyDataMapper(); nm.SetInputData(lines_poly(X, E[tree == t])); nm.ScalarVisibilityOff()
        na = vtk.vtkActor(); na.SetMapper(nm); q = na.GetProperty(); q.LightingOff(); q.SetOpacity(1.0)
        q.SetColor(*_hex2rgb(col if t in shown else CONTEXT)); q.SetLineWidth(lw if t in shown else ctx_lw)
        ren.AddActor(na)
    for t in shown:
        sp = vtk.vtkSphereSource(); sp.SetCenter(*X[roots[t]]); sp.SetRadius(1.9); sp.SetThetaResolution(32)
        sp.SetPhiResolution(32)
        sm = vtk.vtkPolyDataMapper(); sm.SetInputConnection(sp.GetOutputPort())
        sa = vtk.vtkActor(); sa.SetMapper(sm); sa.GetProperty().SetColor(*_hex2rgb(INK)); sa.GetProperty().LightingOff()
        ren.AddActor(sa)
    cam = ren.GetActiveCamera(); cam.ParallelProjectionOn()
    c, d, up, scale = view
    cam.SetFocalPoint(*c); cam.SetPosition(*(c - 1000.0 * d)); cam.SetViewUp(*up); cam.SetParallelScale(scale)
    ren.ResetCameraClippingRange(); win.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(win); w2i.ReadFrontBufferOff(); w2i.Update()
    return v2n(w2i.GetOutput().GetPointData().GetScalars()).reshape(size[1], size[0], -1)[::-1, :, :3]

def front_frame(P, S):
    """The front view's axes, as in Fig. 2: up from the leg electrode to the arm electrodes, forward towards V1-V4."""
    el = electrodes(os.path.join(P, "run_b"))
    up = el[[0, 1]].mean(0) - el[2]; up /= np.linalg.norm(up)
    fwd = el[4:8].mean(0) - S.mean(0); fwd -= fwd.dot(up) * up; fwd /= np.linalg.norm(fwd)   # towards V1-V4
    return up, fwd, np.cross(-fwd, up)            # the last: screen right in the front view = the patient's left

def fig1(P, out, png, A):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    X, E, tree, roots = trees_of(P)
    S = v2n(A["heart"].GetPoints().GetData()).astype(float)
    # a check that the network lies on the heart's surface: distance from each network node to the nearest surface node
    from scipy.spatial import cKDTree
    dist = cKDTree(S).query(X)[0]
    up, fwd, right = front_frame(P, S)
    c = 0.5 * (S.min(0) + S.max(0))
    views = [(-right, (0, 1, 2)), (-fwd, (3, 4))]          # (a) from the patient's left: LV; (b) from the front: RV
    ext = []
    for d, _ in views:
        sx = np.cross(d, up); sx /= np.linalg.norm(sx); ext.append(((S - c) @ sx, (S - c) @ up))
    half_h = 0.515 * max(np.ptp(ys) for _, ys in ext)
    aspect = max(np.ptp(xs) for xs, _ in ext) / (2 * half_h) * 1.04
    H = 1500; W = int(round(H * aspect))
    imgs = []
    for (d, shown), (xs, ys) in zip(views, ext):
        sx = np.cross(d, up); sx /= np.linalg.norm(sx)
        cc = c + (xs.max() + xs.min()) / 2 * sx + (ys.max() + ys.min()) / 2 * up
        imgs.append(render_network(A["heart"], X, E, tree, roots, shown, (cc, d, up, half_h), (W, H)))
    plt.rcParams.update(FONT)
    fw, fh = 252 / 72, 130.0 / 72
    fig = plt.figure(figsize=(fw, fh))
    top, bot = 1.0, 0.098
    ph = top - bot; pw = ph * fh * aspect / fw
    labels = ["(a)", "(b)"]                                   # the views are named in the caption
    centres = [0.25, 0.75]
    for img, t, xc, (_, shown) in zip(imgs, labels, centres, views):
        ax = fig.add_axes([xc - pw / 2, bot, pw, ph]); ax.imshow(img, interpolation="lanczos"); ax.set_axis_off()
        ax.text(0.0, 0.985, t, transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK)
        handles = [Line2D([], [], color=TREES[k][2], lw=1.6, label=TREES[k][1]) for k in shown]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
                   bbox_to_anchor=(xc, -0.03), handlelength=1.0, columnspacing=0.6, handletextpad=0.3,
                   borderaxespad=0.0)
    # a 20 mm scale bar in (a): the image spans 2 * half_h mm over ph of the figure height
    mm = ph * fh * 72 / (2 * half_h)                       # points per mm
    x0 = centres[0] - pw / 2 + 0.01; y0 = bot + 0.03
    fig.add_artist(Line2D([x0, x0 + 20 * mm / (fw * 72)], [y0, y0], transform=fig.transFigure, color=INK, lw=0.8))
    fig.text(x0 + 10 * mm / (fw * 72), y0 + 0.012, "20 mm", ha="center", va="bottom", fontsize=8, color=INK)
    for ext_ in ("pdf",) + (("png",) if png else ()):
        fig.savefig(os.path.join(out, f"fig1_network.{ext_}"), dpi=600)
    plt.close(fig)
    cable = {TREES[t][0]: float(np.linalg.norm(X[E[tree == t, 0]] - X[E[tree == t, 1]], axis=1).sum()) for t in range(5)}
    return dict(nodes=len(X), elements=len(E), cable=cable, roots=roots, off_surface_max=float(dist.max()),
                off_surface_p99=float(np.percentile(dist, 99)))


# ---------------------------------------------------------------- Fig. 2
def dashed(poly, dash, gap):
    """Cut the polylines of `poly` into dashes `dash` long with `gap` between them (arc length on the surface, mm):
    a dashed line that the depth test still hides behind the heart."""
    import vtk
    st = vtk.vtkStripper(); st.SetInputData(poly); st.JoinContiguousSegmentsOn(); st.Update()
    lines = st.GetOutput(); pts = lines.GetPoints()
    out_pts = vtk.vtkPoints(); out_lines = vtk.vtkCellArray()
    ca = lines.GetLines(); ca.InitTraversal(); ids = vtk.vtkIdList()
    while ca.GetNextCell(ids):
        P = np.array([pts.GetPoint(ids.GetId(k)) for k in range(ids.GetNumberOfIds())])
        if len(P) < 2: continue
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0.0], np.cumsum(seg)])
        period = dash + gap; k0 = 0.0
        while k0 < s[-1]:
            a, b = k0, min(k0 + dash, s[-1])
            ts = np.concatenate([[a], s[(s > a) & (s < b)], [b]])
            Q = np.stack([np.interp(ts, s, P[:, j]) for j in range(3)], 1)
            pl = vtk.vtkPolyLine(); pl.GetPointIds().SetNumberOfIds(len(Q))
            for j, q in enumerate(Q): pl.GetPointIds().SetId(j, out_pts.InsertNextPoint(*q))
            out_lines.InsertNextCell(pl); k0 += period
    out = vtk.vtkPolyData(); out.SetPoints(out_pts); out.SetLines(out_lines); return out

def render(poly, scalars, ctf, view, size, network=None, iso=None, contours=None):
    """Off-screen render of the heart surface coloured by `scalars`, front view; optional isochrones (values in
    `iso`, white), contour lines (`contours`: list of (value, dashed?) in ink) on the surface, and the network drawn on
    top of everything (seen through the wall)."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    pd = vtk.vtkPolyData(); pd.DeepCopy(poly)
    arr = numpy_to_vtk(np.ascontiguousarray(scalars, dtype=float), deep=1); arr.SetName("s")
    pd.GetPointData().SetScalars(arr)
    m = vtk.vtkPolyDataMapper(); m.SetInputData(pd); m.SetLookupTable(ctf); m.SetScalarModeToUsePointData()
    m.ScalarVisibilityOn(); m.SetColorModeToMapScalars(); m.UseLookupTableScalarRangeOn()
    m.SetResolveCoincidentTopologyToPolygonOffset(); m.InterpolateScalarsBeforeMappingOn()
    a = vtk.vtkActor(); a.SetMapper(m); p = a.GetProperty(); p.SetAmbient(0.78); p.SetDiffuse(0.28); p.SetSpecular(0.0)
    p.SetInterpolationToGouraud()
    win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetSize(*size); win.SetNumberOfLayers(2)
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); ren.AddActor(a); ren.SetLayer(0); win.AddRenderer(ren)
    cam = ren.GetActiveCamera(); cam.ParallelProjectionOn()
    c, d, up, scale = view
    cam.SetFocalPoint(*c); cam.SetPosition(*(c - 1000.0 * d)); cam.SetViewUp(*up); cam.SetParallelScale(scale)
    if iso is not None:
        cf = vtk.vtkContourFilter(); cf.SetInputData(pd)
        for k, v in enumerate(iso): cf.SetValue(k, float(v))
        cm = vtk.vtkPolyDataMapper(); cm.SetInputConnection(cf.GetOutputPort()); cm.ScalarVisibilityOff()
        ca = vtk.vtkActor(); ca.SetMapper(cm); q = ca.GetProperty(); q.SetColor(1, 1, 1); q.SetOpacity(1.0)
        q.SetLineWidth(7.0); q.LightingOff(); ren.AddActor(ca)
    for value, is_dashed in (contours or []):
        cf = vtk.vtkContourFilter(); cf.SetInputData(pd); cf.SetValue(0, float(value)); cf.Update()
        line = dashed(cf.GetOutput(), 3.0, 2.2) if is_dashed else cf.GetOutput()
        cm = vtk.vtkPolyDataMapper(); cm.SetInputData(line); cm.ScalarVisibilityOff()
        ca = vtk.vtkActor(); ca.SetMapper(cm); q = ca.GetProperty(); q.SetColor(*_hex2rgb(INK)); q.SetOpacity(1.0)
        q.SetLineWidth(5.0); q.LightingOff(); ren.AddActor(ca)
    ren.ResetCameraClippingRange()
    if network is not None:
        nm = vtk.vtkPolyDataMapper(); nm.SetInputData(network); nm.ScalarVisibilityOff()
        na = vtk.vtkActor(); na.SetMapper(nm); q = na.GetProperty(); q.SetColor(*_hex2rgb(INK)); q.SetOpacity(0.8)
        q.SetLineWidth(1.6); q.LightingOff()
        top = vtk.vtkRenderer(); top.SetLayer(1); top.SetActiveCamera(cam); top.AddActor(na); win.AddRenderer(top)
    win.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(win); w2i.ReadFrontBufferOff(); w2i.Update()
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    img = v2n(w2i.GetOutput().GetPointData().GetScalars()).reshape(size[1], size[0], -1)[::-1, :, :3]
    return img

def ctf_from(colors, lo, hi):
    import vtk
    ctf = vtk.vtkColorTransferFunction()
    for k, c in enumerate(colors):
        rgb = _hex2rgb(c) if isinstance(c, str) else c
        ctf.AddRGBPoint(lo + (hi - lo) * k / (len(colors) - 1), *rgb)
    ctf.ClampingOn(); return ctf

def fig2(P, out, png, A):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from scipy.spatial import cKDTree
    B = split_meshes(read_vtu(os.path.join(P, "ensemble_E1", "seed04", "beat_activation.vtu")))
    # activation on the run_b surface, and seed 4's at the same points (the mesh is the same; matched by coordinates)
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    S = v2n(A["heart"].GetPoints().GetData()).astype(float)
    pa, ata = heart_at(A["heart_grid"]); pb, atb = heart_at(B["heart_grid"])
    d, ia = cKDTree(pa).query(S); assert d.max() < 1e-6; d, ib = cKDTree(pb).query(S); assert d.max() < 1e-6
    sa, sb = ata[ia], atb[ib]
    # whole-heart statistics (all heart nodes), for the figure's note
    d2, ix = cKDTree(pb).query(pa); assert d2.max() < 1e-6
    dall = atb[ix] - ata; ad = np.abs(dall)
    stats = dict(median=float(np.median(ad)), p95=float(np.percentile(ad, 95)), max=float(ad.max()),
                 later10=float(np.mean(dall > 10)), earlier10=float(np.mean(dall < -10)))
    # view: from the chest (-y), head up (+z): the patient's left appears on the right
    up, fwd, right = front_frame(P, S)
    c = 0.5 * (S.min(0) + S.max(0))
    xs, zs = (S - c) @ right, (S - c) @ up
    half_h = 0.53 * (zs.max() - zs.min()); aspect = (xs.max() - xs.min()) / (zs.max() - zs.min())
    H = 1400; W = int(round(H * aspect * 1.03)); view = (c + (xs.max() + xs.min()) / 2 * right + (zs.max() + zs.min()) / 2 * up, -fwd, up, half_h)
    at_lo, at_hi = 30.0, 90.0       # whole heart surface, 1st-99th percentiles: 25-93 ms (run_b), 25-89 (seed 4);
                                    # surface seen from the front, 5th-95th: 35-71 and 35-73 ms
    ctf_at = ctf_from(BLUE_RAMP, at_lo, at_hi); iso = np.arange(40, 90, 10)
    seq = one_hue_ramp(E2_ORANGE); DR = 30.0; CT = 10.0           # |difference|: pale at 0 ms, dark from 30 ms
    ctf_d = ctf_from(seq, 0.0, DR)
    imgs = [render(A["heart"], sa, ctf_at, view, (W, H), A["network"], iso),
            render(A["heart"], sb, ctf_at, view, (W, H), B["network"], iso),
            render(A["heart"], np.abs(sb - sa), ctf_d, view, (W, H), contours=[(CT, False)])]
    # compose
    plt.rcParams.update(FONT)
    fw, fh = 252 / 72, 140.0 / 72
    fig = plt.figure(figsize=(fw, fh))
    titles = ["(a) run_b", "(b) E1, seed 4", "(c) |(b) − (a)|"]
    gap = 0.012; pw = (1 - 4 * gap) / 3; top = 0.885; bot = 0.285
    for k, (img, t) in enumerate(zip(imgs, titles)):
        ax = fig.add_axes([gap + k * (pw + gap), bot, pw, top - bot]); ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off(); ax.set_title(t, fontsize=8, color=INK, pad=2.5)
    # colour bars
    cm_at = LinearSegmentedColormap.from_list("at", BLUE_RAMP)
    cm_d = LinearSegmentedColormap.from_list("d", [tuple(x) for x in seq])
    cbh, cby = 0.034, 0.205
    cax1 = fig.add_axes([gap + 0.07, cby, 2 * pw + gap - 0.14, cbh])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(Normalize(at_lo, at_hi), cm_at), cax=cax1, orientation="horizontal",
                       extend="both", ticks=[30, 40, 50, 60, 70, 80, 90])
    cb1.set_label("Activation time (ms)", fontsize=8, labelpad=1)
    cb1.ax.tick_params(labelsize=8, length=2, width=0.5, pad=1); cb1.outline.set_edgecolor(AXIS); cb1.outline.set_linewidth(0.5)
    cax2 = fig.add_axes([gap + 2 * (pw + gap) + 0.03, cby, pw - 0.06, cbh])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(Normalize(0.0, DR), cm_d), cax=cax2, orientation="horizontal", extend="max",
                       ticks=[0, 10, 20, 30])
    cb2.ax.axvline(CT, color=INK, lw=0.8)                         # the contour line, on the bar itself
    cb2.set_label("|Difference| (ms)", fontsize=8, labelpad=1)
    cb2.ax.tick_params(labelsize=8, length=2, width=0.5, pad=1); cb2.outline.set_edgecolor(AXIS); cb2.outline.set_linewidth(0.5)
    for ext in ("pdf",) + (("png",) if png else ()):
        fig.savefig(os.path.join(out, f"fig2_activation.{ext}"), dpi=600)
    plt.close(fig)
    return stats, at_hi


# ---------------------------------------------------------------- Fig. 4
def fig4(P, out, png):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    e1_dirs = [os.path.join(P, "run_b")] + [os.path.join(P, "ensemble_E1", f"seed{s:02d}") for s in range(2, 11)]
    e2_dirs = [os.path.join(P, "ensemble_E2", f"seed{s:02d}") for s in range(1, 11)]
    t, XB, L = leads_of(P, e1_dirs[0])
    E1 = [leads_of(P, d)[1] for d in e1_dirs]; E2 = [leads_of(P, d)[1] for d in e2_dirs]
    for X in E1 + E2: assert X.shape == XB.shape
    Z = np.load(os.path.join(P, "robust", "robust_ecg.npz"))
    assert [str(x) for x in Z["leads"]] == L
    tp, XP = np.asarray(Z["t"]), np.asarray(Z["reference_seed01"])
    E1, E2 = np.stack(E1), np.stack(E2)
    # every beat is flat after 420 ms (2% of each lead's range), which is where the lead names go
    flat_from = 0.0
    for X in np.concatenate([E1, E2]):
        for i in range(12):
            x = X[:, i]; base = np.median(x[t > 470]); act = np.where(np.abs(x - base) > 0.02 * (x.max() - x.min()))[0]
            flat_from = max(flat_from, float(t[act[-1]]))
    assert flat_from <= 425.0, f"a beat is still active at {flat_from} ms: the lead names would cover it"
    plt.rcParams.update(FONT)
    FIG_H = 188.0                                  # points (200 up to draft v6)
    fig = plt.figure(figsize=(252 / 72, FIG_H / 72))
    order = [["I", "II", "III"], ["aVR", "aVL", "aVF"], ["V1", "V2", "V3"], ["V4", "V5", "V6"]]
    m = 23.0 / FIG_H                               # 23 pt below the panels (ticks) and above them (legend), as at 200 pt
    left, right, bottom, top, hg, vg = 0.012, 0.988, m, 1.0 - m, 0.02, 6.0 / FIG_H
    pw = (right - left - 2 * hg) / 3; ph = (top - bottom - 3 * vg) / 4
    for r, row in enumerate(order):
        for c, lead in enumerate(row):
            i = L.index(lead)
            ax = fig.add_axes([left + c * (pw + hg), top - (r + 1) * ph - r * vg, pw, ph])
            base = float(np.median(XB[t > 450, i]))
            ax.axhline(base, color=ROW, lw=0.5, zorder=0)
            ax.fill_between(t, E1[:, :, i].min(0), E1[:, :, i].max(0), color=E1_BLUE, alpha=0.30, lw=0, zorder=1)
            for env in (E2[:, :, i].min(0), E2[:, :, i].max(0)):
                ax.plot(t, env, color=E2_ORANGE, lw=0.55, zorder=2)
            ax.plot(t, XB[:, i], color=RUNB_BLUE, lw=0.7, zorder=3)
            ax.plot(tp, XP[:, i], color=RUNB_BLUE, lw=0.7, ls=(0, (2.2, 1.4)), zorder=4)
            ax.set_xlim(0, 500); ax.set_yticks([]); ax.margins(y=0.06)
            for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(AXIS); ax.spines["bottom"].set_linewidth(0.5)
            ax.set_xticks([0, 200, 400]); ax.tick_params(axis="x", length=2, width=0.5, pad=1, labelsize=8)
            if r < 3: ax.set_xticklabels([])
            else: ax.get_xticklabels()[0].set_horizontalalignment("left")
            # the lead's name at the end of its trace, on the baseline (every beat is flat there)
            ax.text(498, base, lead, ha="right", va="center", fontsize=8, color=INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    fig.text(0.5, 0.0, "Time (ms); each lead on its own scale (model units)", ha="center", va="bottom", fontsize=8, color=INK)
    handles = [Patch(facecolor=E1_BLUE, alpha=0.30, lw=0, label="E1, 10 beats"),
               Patch(facecolor="none", edgecolor=E2_ORANGE, lw=0.8, label="E2, 10 beats"),
               Line2D([], [], color=RUNB_BLUE, lw=0.8, label="run_b"),
               Line2D([], [], color=RUNB_BLUE, lw=0.8, ls=(0, (2.2, 1.4)), label="run_b, predicted")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.5, columnspacing=0.8, handletextpad=0.35, borderaxespad=0.2)
    for ext in ("pdf",) + (("png",) if png else ()):
        fig.savefig(os.path.join(out, f"fig4_ecg.{ext}"), dpi=600)
    plt.close(fig)
    return dict(n_e1=len(e1_dirs), n_e2=len(e2_dirs), flat_from=flat_from)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--purkinje", default="Purkinje"); ap.add_argument("--out", default=HERE)
    ap.add_argument("--png", action="store_true", help="also write PNG copies (the paper uses the PDFs)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    A = split_meshes(read_vtu(os.path.join(a.purkinje, "run_b", "beat_activation.vtu")))
    s1 = fig1(a.purkinje, a.out, a.png, A)
    print(f"Fig. 1: run_b's network, {s1['nodes']} nodes, {s1['elements']} elements; cable per tree (mm): "
          + ", ".join(f"{k} {v:.1f}" for k, v in s1["cable"].items())
          + f"; distance to the nearest heart-surface node: 99th percentile {s1['off_surface_p99']:.3f} mm, "
          f"max {s1['off_surface_max']:.3f} mm (mean edge 1.06 mm)")
    s2, at_hi = fig2(a.purkinje, a.out, a.png, A)
    print(f"Fig. 2: |seed 4 - run_b| over all heart nodes: median {s2['median']:.2f}, 95th percentile {s2['p95']:.2f}, "
          f"max {s2['max']:.2f} ms; later by more than 10 ms: {100 * s2['later10']:.1f}% of nodes, earlier by more than "
          f"10 ms: {100 * s2['earlier10']:.1f}%; activation colour scale 30-{at_hi:.0f} ms, isochrones every 10 ms")
    s4 = fig4(a.purkinje, a.out, a.png)
    print(f"Fig. 4: {s4['n_e1']} E1 beats, {s4['n_e2']} E2 beats, run_b and its prediction (reference_seed01); "
          f"every beat flat from {s4['flat_from']:.1f} ms")
