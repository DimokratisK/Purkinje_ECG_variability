#!/usr/bin/env python3
"""
virtual_test.py -- virtual test of the Purkinje networks of make_purkinje.py on R28's own result frames (healthy
                   case 01), before any simulation: the activation each network would give, the 12-lead pseudo-ECG
                   that follows, and the run log's seven criteria, seed by seed.

Why
  The ten networks in Purkinje/case01 differ: the trees of a ventricle compete for its surface, and RV_sept's tree
  grows in only some seeds. This test estimates, without a solver run, whether the choice of seed matters for the QRS.
  It uses the method the run log used to choose R23's, R24's and R28's set-ups (Runs_Log.xlsx, Methods 'Site timing'
  and 'One set-up for cases 01-03'), whose predictions came within 2 ms of the measured QRS (R23, R27-R29).

Method (full description and sources: Purkinje/log.md)
  1. Frames. Membrane_potential from R28's result_*.vtu: every frame up to --fine-until ms, then one every
     --coarse-step ms to the end of the run. The pseudo-ECG is computed from them with the solver's formula,
     phi_e = - sum over tetrahedra of vol grad(Vm) . (x_e - x_c) / |x_e - x_c|^3, with R28's electrodes, and the
     12 leads with the Wilson terminal. Check A: this reproduces R28's ecglead files (correlation >= 0.998 in every
     lead, over the QRS and over the whole beat); if not, the script stops.
  2. Activation of R28: the first up-crossing of -20 mV at each node, linear between frames (the run log's rule).
  3. Model of R28's set-up: a graph eikonal (shortest paths along the mesh edges). Speed along an edge
     1 / sqrt(c2 / vf^2 + (1 - c2) / vt^2), c2 = squared cosine between the edge and the node-averaged fibre
     direction; edges inside R28's fast layer at vl, inside its LV-septal part at vs; each block starts at its XML
     start time plus a launch delay. vf, vt, vl, vs and the five delays are fitted to R28's activation
     (Levenberg-Marquardt; the derivative of each node's time is the sum of the edge derivatives along its path).
     Check B: RMS error <= 2.0 ms.
  4. Each network: R28's muscle without its stand-in (no blocks, no layer: every edge at vf / vt along the fibres),
     joined to the network as svMultiPhysics joins them (each end node merged with the face node it sits on;
     read_msh.cpp match_faces / set_projector). The network conducts at each speed of --cv (default 2, 3 and 4 m/s,
     the range of Alvarez-Barrientos et al. 2025; 2 m/s is the planned calibration target); each tree starts at its
     root's stimulus elements at its site's start time (R28's) plus the site's fitted launch delay; activation passes
     both ways through the junctions, with no junction delay (as Alvarez-Barrientos et al. 2025; --pmj-delay adds one
     from network to muscle). Shortest paths on the joined graph give the muscle's activation.
  5. Virtual ECG: each node's Vm trace of R28 shifted in time by the model's change of activation time (network
     minus R28's set-up, both from the model), the pseudo-ECG recomputed as in 1.
  6. Scoring: the run log's rules (analyse_new.py ecg_metrics; qrs_start_scan.py) and its seven criteria (Methods
     'Normal ECG used for comparison' and 'QRS start'), on the 0.1 ms grid of the solver's ecglead files. Check C:
     on R28's own ecglead files they give R28's logged values. Frontal QRS (and T) axis: atan2((2/sqrt 3) aVF, I) of
     the net areas, since aVF sees the frontal heart vector at sqrt(3)/2 of lead I's size (from 4 Dec 2026; before,
     atan2(aVF, I), which put every axis up to 4.1 deg too close to 0).

Writes, in --out (default Purkinje/virtual_test)
  virtual_test_report.txt   everything printed
  virtual_test_table.csv    one row per case: R28 (measured, from its frames, as the model has it), then each seed
                            at each network speed
  virtual_test.json         every setting, check, fitted value and result, input md5, software versions
  virtual_ecg.npz           the 12 leads of every case on the 0.1 ms grid (t, case names, X[case, time, lead])
  virtual_ecg_qrs_cvS.png, virtual_ecg_beat_cvS.png   per network speed S: the 12 leads of R28 and of every seed
                            (QRS and whole beat), coloured by whether RV_sept's tree grows
  activation.vtu            R28's mesh with the activation (ms) of R28 (measured, model) and of every seed and speed

Usage (from SimVascular_project_files; needs numpy, scipy, vtk >= 9, matplotlib unless --no-png)
  python3 Purkinje/scripts/virtual_test.py                       (about 15 min; ends with "all checks passed")
  python3 Purkinje/scripts/virtual_test.py --cv 2.5 --seeds 1 --out Purkinje/virtual_test_2p5   (other choices)
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import scipy
import vtk
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CHEST = ("V1", "V2", "V3", "V4", "V5", "V6")
NOT_JUDGED = ("III", "aVF", "aVR")             # Methods 'QRS start': III, aVF and aVR are not judged
THRESHOLD_MV = -20.0                           # activation = first up-crossing of -20 mV (the run log's rule)
CORR_MIN = 0.998                               # check A
RV_SEPT_GROWS_MM = 100.0                       # RV_sept's tree "grows" from this much cable (your seeds: 17-34 or 716-2,339 mm)
FIT_RMS_MAX = 2.0                              # check B, ms
# Frontal axis: I = H cos(theta) but aVF = (II + III)/2 = (sqrt(3)/2) H sin(theta) for a heart vector of size H at
# theta, so theta = atan2((2/sqrt 3) aVF, I) (Novosel D et al., Croat Med J 1999;40:77-79). Added 4 Dec 2026.
AVF_SCALE = 2.0 / np.sqrt(3.0)
# Starting point of the fit: the graph-eikonal calibration on R22's activation (Methods 'Site timing': 0.81 / 0.29
# m/s along / across the fibres, 1.99 m/s in the layer) and the LV-septal layer's design speed (septal_layer.json)
START = dict(vf=0.812, vt=0.288, vl=1.989, vs=1.25, delay=2.5)
# R28 in Runs_Log.xlsx (Run log sheet, row R28, 12 Nov 2026; axis by the corrected rule of 4 Dec 2026), for check C;
# applied when the XML is R28's
R28_XML_MD5 = "d283d620c18e17c0ba956b4325654c00"
R28_LOGGED = dict(qrs_ms=67.5, qt_ms=354.4, axis=-14.0, transition="V5", v6_qR=0.07, t_checks=9, start_normal=True,
                  rs=dict(V1=0.02, V2=0.17, V3=0.45, V4=0.54, V5=2.27, V6=7.29),
                  first="V1 QS · V2 r · V3 r · V4 q 9% · V5 q 10% · V6 q 7%", act_last=86.7, act_p95=62.9)
CRITERIA = [("qrs", "QRS 60-100 ms"), ("axis", "axis -30 to +90 deg"), ("v1", "R/S in V1 < 1"),
            ("trans", "transition at V3 or V4"), ("q6", "V6 q/R < 0.25"), ("t", "9 of 9 normal-T checks"),
            ("start", "normal QRS start")]
SOURCES = {
    "method": "Runs_Log.xlsx, Methods 'Site timing' (R23), 'One set-up for cases 01-03' and 'One set-up: outcome "
              "(R27-R29)': graph eikonal fitted to a run's activation, the run's Vm traces shifted by the change of "
              "activation time, pseudo-ECG with the solver's formula; predictions within 2 ms of the measured QRS",
    "axis": "Novosel D et al. Corrected formula for the calculation of the electrical heart axis. Croat Med J "
            "1999;40(1):77-79: EA = arctan(2 aVF / (sqrt(3) I)); used from 4 Dec 2026",
    "rules": "Runs_Log.xlsx, Methods 'Normal ECG used for comparison' (University of Utah ECG lessons, "
             "'Characteristics of the Normal ECG'), 'ECG morphology' and 'QRS start'; code: analyse_new.py "
             "ecg_metrics and qrs_start_scan.py",
    "coupling": "svMultiPhysics source (github.com/SimVascular/svMultiPhysics, commit fba504e): read_msh.cpp "
                "match_faces pairs each end node with the nearest face node and set_projector merges the two",
    "network": "Alvarez-Barrientos F, Salinas-Camus M, Pezzuto S, Sahli Costabal F. Probabilistic learning of the "
               "Purkinje network from the electrocardiogram. Med Image Anal 2025;101:103460 (arXiv:2312.09887): "
               "network speed 2-4 m/s; no junction delay; coupling both ways (orthodromic and antidromic)",
}

LINES = []
FAILED = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    say(f"  [{'pass' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)
    return bool(ok)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def trapz(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


# ----------------------------------------------------------------------------------------------------------- reading
def read_vtu(path, point_arrays=None, cell_arrays=None):
    if not os.path.exists(path):
        sys.exit(f"missing: {path}")
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.UpdateInformation()
    if point_arrays is not None:
        for i in range(r.GetNumberOfPointArrays()):
            nm = r.GetPointArrayName(i)
            r.SetPointArrayStatus(nm, int(nm in point_arrays))
    if cell_arrays is not None:
        for i in range(r.GetNumberOfCellArrays()):
            nm = r.GetCellArrayName(i)
            r.SetCellArrayStatus(nm, int(nm in cell_arrays))
    r.Update()
    g = r.GetOutput()
    if g is None or g.GetNumberOfPoints() == 0:
        sys.exit(f"cannot read {path}")
    return g


def points_of(g):
    return vtk_to_numpy(g.GetPoints().GetData()).astype(np.float64)


def cells_of(g, npts):
    conn = vtk_to_numpy(g.GetCells().GetConnectivityArray()).astype(np.int64)
    off = vtk_to_numpy(g.GetCells().GetOffsetsArray()).astype(np.int64)
    if not np.all(np.diff(off) == npts):
        sys.exit(f"expected cells of {npts} points only")
    return conn.reshape(-1, npts)


def parse_xml(path):
    """Time step, frame increment, number of steps, mesh file and, per domain, conductivities, start time and the
    initial membrane potential of its TP06 file (Include_xml)."""
    root = ET.parse(path).getroot()
    gp = root.find("GeneralSimulationParameters")
    num = lambda e, tag: float(e.find(tag).text.strip())
    out = dict(dt=num(gp, "Time_step_size"), save_every=int(num(gp, "Increment_in_saving_VTK_files")),
               steps=int(num(gp, "Number_of_time_steps")), prefix=gp.find("Name_prefix_of_saved_VTK_files").text.strip(),
               mesh=root.find("Add_mesh").find("Mesh_file_path").text.strip(), domains={})
    eq = root.find("Add_equation")
    for d in eq.findall("Domain"):
        i = int(d.get("id"))
        st = d.find("Stimulus")
        inc = d.find("Include_xml")
        out["domains"][i] = dict(
            iso=num(d, "Isotropic_conductivity"), aniso=num(d, "Anisotropic_conductivity"),
            start=float(st.find("Start_time").text) if st is not None else None,
            include=inc.text.strip() if inc is not None else None)
    return out


def initial_vm(run, xmlinfo):
    """The initial membrane potential of the domains' TP06 files (Initial_states/V); all must agree."""
    vals = set()
    for d in xmlinfo["domains"].values():
        if d["include"]:
            p = os.path.join(run, d["include"])
            if os.path.exists(p):
                e = ET.parse(p).getroot().find(".//Initial_states/V")
                if e is not None:
                    vals.add(float(e.text))
    if len(vals) != 1:
        sys.exit(f"the TP06 files give {len(vals)} different initial potentials: {sorted(vals)}")
    return vals.pop()


# ------------------------------------------------------------------------------------------------------ the muscle
class Muscle:
    """R28's mesh as a graph: unique tet edges, their lengths and fibre alignment, the lead weights."""

    def __init__(self, P, T, fib, electrodes):
        n = len(P)
        self.n, self.P, self.T = n, P, T
        X = P[T]
        J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], 1)
        vol = np.abs(np.linalg.det(J)) / 6.0
        if vol.min() <= 0:
            sys.exit("degenerate tetrahedra in the mesh")
        # unique edges (sorted keys a * n + b, a < b)
        E = np.concatenate([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
        E.sort(axis=1)
        key = np.unique(E[:, 0] * n + E[:, 1])
        self.key = key
        self.a, self.b = key // n, key % n
        d = P[self.b] - P[self.a]
        self.le = np.linalg.norm(d, axis=1)
        e = d / self.le[:, None]
        # node-averaged fibre tensor (volume weights)
        fu = fib / np.maximum(np.linalg.norm(fib, axis=1), 1e-12)[:, None]
        comp = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        M = np.zeros((n, 6))
        ws = np.zeros(n)
        for k in range(4):
            ws += np.bincount(T[:, k], weights=vol, minlength=n)
            for c, (i, j) in enumerate(comp):
                M[:, c] += np.bincount(T[:, k], weights=vol * fu[:, i] * fu[:, j], minlength=n)
        M /= ws[:, None]

        def quad(Mn):
            return (Mn[:, 0] * e[:, 0] ** 2 + Mn[:, 1] * e[:, 1] ** 2 + Mn[:, 2] * e[:, 2] ** 2
                    + 2 * (Mn[:, 3] * e[:, 0] * e[:, 1] + Mn[:, 4] * e[:, 0] * e[:, 2] + Mn[:, 5] * e[:, 1] * e[:, 2]))
        self.c2 = np.clip(0.5 * (quad(M[self.a]) + quad(M[self.b])), 0.0, 1.0)
        # lead weights: phi_e = W[e] @ Vm (the solver's formula)
        Ji = np.linalg.inv(J)
        Gh = np.concatenate([-Ji.sum(axis=2, keepdims=True), Ji], axis=2)
        xc = X.mean(1)
        del X, J, Ji
        W = np.zeros((len(electrodes), n))
        for i, el in enumerate(electrodes):
            dd = el - xc
            K = vol[:, None] * dd / (np.linalg.norm(dd, axis=1) ** 3)[:, None]
            for k in range(4):
                W[i] += np.bincount(T[:, k], weights=-np.einsum("ti,ti->t", K, Gh[:, :, k]), minlength=n)
        self.W = W.astype(np.float32)
        self.vol = vol

    def edge_id(self, p, q):
        """Index of the undirected edge between nodes p and q (arrays)."""
        lo, hi = np.minimum(p, q), np.maximum(p, q)
        k = np.searchsorted(self.key, lo * self.n + hi)
        return k

    def nodes_of(self, cells):
        m = np.zeros(self.n, bool)
        m[np.unique(self.T[cells])] = True
        return m

    def tissue_speed(self, vf, vt):
        return 1.0 / np.sqrt(self.c2 / vf ** 2 + (1.0 - self.c2) / vt ** 2)


def to_leads(ph):
    RA, LA, LL = ph[..., 0], ph[..., 1], ph[..., 2]
    wct = (RA + LA + LL) / 3
    return np.stack([LA - RA, LL - RA, LL - LA, RA - (LA + LL) / 2, LA - (RA + LL) / 2, LL - (RA + LA) / 2]
                    + [ph[..., 4 + k] - wct for k in range(6)], -1)


def shortest(N, a, b, w, src, t_src, pred=False):
    """Earliest arrival on N nodes: undirected edges (a, b) of weight w (ms), sources src at times t_src (ms), by
    Dijkstra from one extra node N. Repeated sources keep their earliest time."""
    o = np.lexsort((t_src, src))
    src, t_src = src[o], t_src[o]
    keep = np.r_[True, src[1:] != src[:-1]]
    src, t_src = src[keep], t_src[keep]
    if np.any(t_src <= 0) or np.any(w <= 0):
        sys.exit("non-positive edge or source time in the eikonal")
    rows = np.concatenate([a, b, np.full(len(src), N)])
    cols = np.concatenate([b, a, src])
    G = csr_matrix((np.concatenate([w, w, t_src]), (rows, cols)), shape=(N + 1, N + 1))
    if pred:
        d, p = dijkstra(G, directed=True, indices=N, return_predecessors=True)
        return d[:N], p
    return dijkstra(G, directed=True, indices=N)[:N]


def path_sums(pred, q, root):
    """Sum of q (per node: the derivative of its incoming edge) along each node's path to the root, by pointer
    doubling on the predecessor tree."""
    p = pred.astype(np.int64).copy()
    p[p < 0] = root
    p[root] = root
    A = q.copy()
    A[root] = 0.0
    for _ in range(64):
        if np.all(p == root):
            return A
        A = A + A[p]
        p = p[p]
    sys.exit("path sums did not converge")


# ------------------------------------------------------------------------------------------------- R28's set-up model
class Setup:
    """R28's set-up in the graph eikonal: blocks (nodes of each site's block domain) and the layer edges."""

    def __init__(self, mu, dom, xmlinfo, site_domain):
        doms = xmlinfo["domains"]
        layer = [i for i, d in doms.items() if d["aniso"] == 0.0 and d["iso"] > 0]
        top = max(doms[i]["iso"] for i in layer)
        slow = [i for i in layer if doms[i]["iso"] < top]
        self.layer_ids, self.slow_ids = sorted(layer), sorted(slow)
        fast_n = mu.nodes_of(np.isin(dom, [i for i in layer if i not in slow]))
        slow_n = mu.nodes_of(np.isin(dom, slow))
        self.e_fast = fast_n[mu.a] & fast_n[mu.b]
        self.e_slow = slow_n[mu.a] & slow_n[mu.b]
        self.sites = list(site_domain)
        self.start = {s: doms[site_domain[s]]["start"] for s in self.sites}
        self.block = {s: np.unique(mu.T[dom == site_domain[s]].ravel()) for s in self.sites}
        self.mu = mu

    def weights(self, th):
        """Edge weights (ms) and, per edge, the active speed: 0 tissue, 1 layer, 2 LV-septal layer."""
        mu = self.mu
        vf, vt, vl, vs = np.exp(th[:4])
        v0 = mu.tissue_speed(vf, vt)
        v1 = np.where(self.e_fast, np.maximum(v0, vl), v0)
        on_l = self.e_fast & (vl > v0)
        v2 = np.where(self.e_slow, np.maximum(v1, vs), v1)
        on_s = self.e_slow & (vs > v1)
        kind = np.where(on_s, 2, np.where(on_l, 1, 0))
        return mu.le / v2, kind

    def sources(self, th):
        src = np.concatenate([self.block[s] for s in self.sites])
        t = np.concatenate([np.full(len(self.block[s]), self.start[s] + th[4 + k]) for k, s in enumerate(self.sites)])
        site = np.concatenate([np.full(len(self.block[s]), k) for k, s in enumerate(self.sites)])
        return src, t, site

    def activation(self, th, pred=False):
        w, _ = self.weights(th)
        src, t, _ = self.sources(th)
        return shortest(self.mu.n, self.mu.a, self.mu.b, w, src, t, pred=pred)

    def jacobian(self, th, pred):
        """d(activation)/d(ln vf, ln vt, ln vl, ln vs, delays): edge derivatives summed along each node's path."""
        mu, n = self.mu, self.mu.n
        vf, vt = np.exp(th[0]), np.exp(th[1])
        w, kind = self.weights(th)
        s = np.sqrt(mu.c2 / vf ** 2 + (1 - mu.c2) / vt ** 2)
        q = np.zeros((n + 1, 4 + len(self.sites)))
        src, _, site = self.sources(th)
        site_of = np.full(n, -1)
        site_of[src] = site
        p = pred[:n]
        from_root = p == n
        q[np.flatnonzero(from_root), 4 + site_of[from_root]] = 1.0
        v = np.flatnonzero((p >= 0) & ~from_root)
        e = mu.edge_id(p[v], v)
        k = kind[e]
        t0 = k == 0
        q[v[t0], 0] = -mu.le[e[t0]] * mu.c2[e[t0]] / (vf ** 2 * s[e[t0]])
        q[v[t0], 1] = -mu.le[e[t0]] * (1 - mu.c2[e[t0]]) / (vt ** 2 * s[e[t0]])
        q[v[k == 1], 2] = -w[e[k == 1]]
        q[v[k == 2], 3] = -w[e[k == 2]]
        return path_sums(pred, q, n)[:n]

    def fit(self, act, log):
        """Levenberg-Marquardt on the RMS difference between model and measured activation."""
        th = np.r_[np.log([START["vf"], START["vt"], START["vl"], START["vs"]]), np.full(len(self.sites), START["delay"])]
        ok = np.isfinite(act)
        a, pr = self.activation(th, pred=True)
        rms = float(np.sqrt(np.mean((a[ok] - act[ok]) ** 2)))
        log(f"    start: {self.describe(th)}, RMS {rms:.3f} ms")
        lam = 1e-3
        for it in range(25):
            Jm = self.jacobian(th, pr)[ok]
            r = a[ok] - act[ok]
            H = Jm.T @ Jm
            g = Jm.T @ r
            done = False
            for _ in range(12):
                step = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(len(th)), g)
                th2 = th + step
                a2, pr2 = self.activation(th2, pred=True)
                rms2 = float(np.sqrt(np.mean((a2[ok] - act[ok]) ** 2)))
                if rms2 < rms:
                    lam = max(lam / 3, 1e-6)
                    done = True
                    break
                lam *= 10
            if not done:
                break
            gain = rms - rms2
            th, a, pr, rms = th2, a2, pr2, rms2
            log(f"    iteration {it + 1}: {self.describe(th)}, RMS {rms:.3f} ms")
            if gain < 1e-4:
                break
        return th, a, rms

    def describe(self, th):
        vf, vt, vl, vs = np.exp(th[:4])
        return (f"vf {vf:.3f} vt {vt:.3f} vl {vl:.3f} vs {vs:.3f} m/s, delays "
                + " ".join(f"{s} {th[4 + k]:.2f}" for k, s in enumerate(self.sites)) + " ms")


# -------------------------------------------------------------------------------------------------------- the frames
class Frames:
    def __init__(self, folder, prefix, dt, fine_until, coarse_step, P, v0, log):
        files = {}
        for f in os.listdir(folder):
            m = re.fullmatch(re.escape(prefix) + r"_(\d+)\.vtu", f)
            if m:
                files[int(m.group(1))] = os.path.join(folder, f)
        if not files:
            sys.exit(f"no {prefix}_*.vtu in {folder}")
        steps = np.array(sorted(files))
        times = steps * dt
        fine = times[times <= fine_until + 1e-9]
        df = np.diff(np.r_[0.0, fine])
        if len(fine) < 2 or not np.allclose(df, df[0], atol=1e-6):
            sys.exit(f"frames up to {fine_until} ms are not evenly spaced from 0 ms (spacing {sorted(set(np.round(df, 6)))})")
        rest = times[times > fine_until + 1e-9]
        rel = (rest - fine[-1]) / coarse_step
        coarse = rest[np.abs(rel - np.round(rel)) < 1e-6]
        if len(coarse) and not np.allclose(np.diff(np.r_[fine[-1], coarse]), coarse_step, atol=1e-6):
            sys.exit(f"frames after {fine_until} ms are missing at the {coarse_step} ms spacing")
        use = np.r_[fine, coarse]
        self.T = np.r_[0.0, use]
        self.n = len(P)
        self.V = np.empty((len(self.T), self.n), np.float32)
        self.V[0] = v0
        t0 = time.time()
        for i, t in enumerate(use):
            step = int(round(t / dt))
            g = read_vtu(files[step], point_arrays=("Membrane_potential",), cell_arrays=())
            arr = g.GetPointData().GetArray("Membrane_potential")
            if arr is None or arr.GetNumberOfTuples() != self.n:
                sys.exit(f"{files[step]}: no Membrane_potential for {self.n} nodes")
            tv = g.GetFieldData().GetArray("TimeValue")
            if tv is not None and abs(tv.GetValue(0) - t) > 1e-6:
                sys.exit(f"{files[step]}: TimeValue {tv.GetValue(0)} is not step x dt = {t}")
            if i == 0:
                d = np.abs(points_of(g) - P).max()
                if d > 1e-3:
                    sys.exit(f"{files[step]}: node coordinates differ from the mesh by {d:.3g} mm")
            self.V[i + 1] = vtk_to_numpy(arr)
        self.Vf = self.V.ravel()
        self.k = np.arange(len(self.T), dtype=np.float64)
        self.fine_n = len(fine) + 1
        log(f"  frames: {len(use)} read in {time.time() - t0:.0f} s ({len(fine)} up to {fine[-1]:g} ms every "
            f"{df[0]:g} ms, {len(coarse)} to {self.T[-1]:g} ms every {coarse_step:g} ms); last frame of the run "
            f"{times[-1]:g} ms")
        self.last_run_time = float(times[-1])

    def activation(self):
        act = np.full(self.n, np.nan)
        for i in range(1, self.fine_n):
            v0, v1 = self.V[i - 1].astype(np.float64), self.V[i].astype(np.float64)
            c = np.isnan(act) & (v0 < THRESHOLD_MV) & (v1 >= THRESHOLD_MV)
            act[c] = self.T[i - 1] + (THRESHOLD_MV - v0[c]) / (v1[c] - v0[c]) * (self.T[i] - self.T[i - 1])
        return act

    def ecg(self, W, dAT, t_eval):
        """Potentials at the electrodes at the times t_eval, each node's trace shifted by dAT (ms)."""
        n = self.n
        idx = np.arange(n, dtype=np.int64)
        dAT = dAT.astype(np.float64)
        last = len(self.T) - 2
        out = np.empty((len(t_eval), W.shape[0]))
        for i, t in enumerate(t_eval):
            kf = np.interp(t - dAT, self.T, self.k)
            k = np.minimum(kf.astype(np.int64), last)
            w = (kf - k).astype(np.float32)
            j = k * n + idx
            v0 = self.Vf[j]
            out[i] = W @ (v0 + w * (self.Vf[j + n] - v0))
        return out


def virtual_ecg(fr, W, dAT, t_file, fine_until=200.0):
    """12 leads on the solver's output grid t_file: computed every 0.1 ms to fine_until, every 1 ms after, and
    interpolated linearly onto t_file."""
    t1 = np.round(np.arange(0.0, fine_until + 1e-9, 0.1), 6)
    t2 = np.arange(fine_until + 1.0, t_file[-1] + 1e-9, 1.0)
    te = np.r_[t1, t2]
    if te[-1] < t_file[-1]:
        te = np.r_[te, t_file[-1]]
    ph = fr.ecg(W, dAT, te)
    X = to_leads(ph)
    return np.stack([np.interp(t_file, te, X[:, j]) for j in range(12)], 1)


# ------------------------------------------------------------------------------------------------- the run log's rules
def ecg_rules(t, X, t0):
    """analyse_new.py ecg_metrics (the run log's QRS and T rules) on 12 leads; t0 = the first stimulus."""
    L = {k: X[:, i] for i, k in enumerate(LEADS)}
    res = {}
    dX = np.gradient(X, t, axis=0)
    sv = np.sqrt((dX ** 2).sum(1))
    w = (t >= t0) & (t <= 300)
    thr = 0.05 * sv[w].max()
    on = float(t[np.where(w & (sv > thr))[0][0]])
    kpk = int(np.argmax(np.where(w, sv, -1)))
    need = int(round(30.0 / float(np.median(np.diff(t)))))
    quiet = sv < thr
    off, run = None, 0
    for k in range(kpk, len(t)):
        run = run + 1 if quiet[k] else 0
        if run >= need:
            off = float(t[k - need + 1])
            break
    if off is None or off > 320.0:
        res.update(qrs_on=on, qrs_off=None, qrs_ms=None)
        return res
    res.update(qrs_on=on, qrs_off=off, qrs_ms=off - on)
    q = (t >= on) & (t <= off)
    res["axis"] = float(np.degrees(np.arctan2(AVF_SCALE * trapz(L["aVF"][q], t[q]), trapz(L["I"][q], t[q]))))
    res["rs"] = {k: float(L[k][q].max() / max(-L[k][q].min(), 1e-12)) for k in CHEST}
    res["transition"] = next((k for k in CHEST if res["rs"][k] >= 1.0), "none")
    x6 = L["V6"][q]
    iR = int(np.argmax(x6))
    qv = -x6[:iR].min() if iR > 0 and x6[:iR].min() < 0 else 0.0
    res["v6_qR"] = float(qv / max(x6.max(), 1e-12))
    if t[-1] < 480:
        return res
    tw = (t >= max(200.0, off + 50.0)) & (t <= t[-1] - 5)
    pol = {}
    for k in LEADS:
        x = L[k][tw]
        ap, an = trapz(np.clip(x, 0, None), t[tw]), trapz(np.clip(-x, 0, None), t[tw])
        pol[k] = "up" if ap >= 0.8 * (ap + an) else ("inv" if an >= 0.8 * (ap + an) else "biph")
    res["t_polarity"] = pol
    res["t_checks"] = int(sum(pol[k] == "up" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6"))
                          + (pol["aVR"] == "inv"))
    res["t_axis"] = float(np.degrees(np.arctan2(AVF_SCALE * trapz(L["aVF"][tw], t[tw]), trapz(L["I"][tw], t[tw]))))
    idx = [LEADS.index(k) for k in ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")]
    xx = X[tw][:, idx] - X[t >= t[-1] - 10][:, idx].mean(0)
    rms = np.sqrt((xx ** 2).mean(1))
    kp = int(np.argmax(rms))
    after = np.where(rms[kp:] < 0.1 * rms[kp])[0]
    res["t_end"] = float(t[tw][kp + after[0]]) if len(after) else None
    res["qt_ms"] = None if res["t_end"] is None else res["t_end"] - on
    return res


def first_wave(t, x, t0, t1, frac=0.03):
    """qrs_start_scan.py: the first wave of a lead's QRS (window t0 - t1)."""
    m = (t >= t0) & (t <= t1)
    tt, xx = t[m], x[m]
    pp = xx.max() - xx.min()
    s = np.sign(xx)
    lob, start = [], 0
    for i in range(1, len(xx) + 1):
        if i == len(xx) or (s[i] != s[start] and s[i] != 0):
            seg = xx[start:i]
            k = int(np.argmax(np.abs(seg)))
            lob.append([float(seg[k]), float(tt[start + k]), float(tt[i - 1] - tt[start])])
            start = i
    lob = [o for o in lob if abs(o[0]) >= frac * pp]
    merged = []
    for o in lob:
        if merged and np.sign(merged[-1][0]) == np.sign(o[0]):
            if abs(o[0]) > abs(merged[-1][0]):
                merged[-1][0], merged[-1][1] = o[0], o[1]
            merged[-1][2] += o[2]
        else:
            merged.append(list(o))
    f = merged[0]
    R = max([o[0] for o in merged if o[0] > 0], default=0.0)
    if f[0] > 0:
        return dict(wave="r", qR=None)
    if R <= 0:
        return dict(wave="QS", qR=None)
    if R > -f[0]:
        return dict(wave="q", qR=-f[0] / R)
    return dict(wave="Q", qR=None)


def score(t, X, t0):
    """The run log's rules and its seven criteria."""
    r = ecg_rules(t, X, t0)
    out = dict(rules=r, crit={}, why=[], first={})
    if r.get("qrs_off") is None:
        out["why"] = ["QRS end not found before 320 ms"]
        out["met"] = 0
        return out
    fw = {k: first_wave(t, X[:, i], t0, r["qrs_off"]) for i, k in enumerate(LEADS)}
    why = []
    if "r" not in (fw["V1"]["wave"], fw["V2"]["wave"]):
        why.append("no r first in V1 or V2")
    why += [f"{k} starts with {fw[k]['wave']}" for k in ("V2", "V3") if fw[k]["wave"] != "r"]
    deep = {k: v["qR"] for k, v in fw.items() if k not in NOT_JUDGED and v["qR"] is not None and v["qR"] >= 0.25}
    if deep:
        why.append("q >= 25% of R in " + ", ".join(f"{k} ({100 * v:.0f}%)" for k, v in deep.items()))
    lateral = [k for k in ("V4", "V5", "V6") if fw[k]["wave"] in ("Q", "QS")]
    if lateral:
        why.append("Q larger than the R in " + ", ".join(lateral))
    crit = dict(qrs=60 <= r["qrs_ms"] <= 100, axis=-30 <= r["axis"] <= 90, v1=r["rs"]["V1"] < 1,
                trans=r["transition"] in ("V3", "V4"), q6=r["v6_qR"] < 0.25, t=r.get("t_checks") == 9,
                start=not why)
    out.update(first=fw, why=why, crit={k: bool(v) for k, v in crit.items()}, met=int(sum(crit.values())))
    return out


def first_text(fw):
    return " · ".join(f"{k} {fw[k]['wave']}" + (f" {100 * fw[k]['qR']:.0f}%" if fw[k]["qR"] is not None else "")
                      for k in CHEST)


def t_failed(r):
    pol = r.get("t_polarity", {})
    bad = [f"{k} {pol[k]}" for k in ("I", "II", "aVF", "V2", "V3", "V4", "V5", "V6") if pol.get(k) != "up"]
    return bad + ([f"aVR {pol['aVR']}"] if pol.get("aVR") != "inv" else [])


def summary(s):
    r = s["rules"]
    if r.get("qrs_off") is None:
        return "QRS end not found"
    tf = t_failed(r)
    return (f"QRS {r['qrs_ms']:5.1f} ms, axis {r['axis']:4.0f}, R/S V1 {r['rs']['V1']:.2f}, transition "
            f"{r['transition']}, V6 q/R {r['v6_qR']:.2f}, T {r.get('t_checks')}/9" + (f" ({', '.join(tf)})" if tf else "")
            + (f", QT {r['qt_ms']:.0f} ms" if r.get("qt_ms") is not None else "") + f" | {first_text(s['first'])} | "
            f"{'normal start' if not s['why'] else '; '.join(s['why'])} | {s['met']}/7")


# ------------------------------------------------------------------------------------------------------- the networks
def load_network(folder, net_domain, stim_start, face_xyz, face_node, site_xyz):
    """A network of make_purkinje.py: points, elements, element domains, junctions and their mesh nodes, and each
    tree's root and stimulus elements."""
    g = read_vtu(os.path.join(folder, "purkinje.vtu"))
    X = points_of(g)
    E = cells_of(g, 2)
    dom = np.loadtxt(os.path.join(folder, "purkinje_domain.dat"), dtype=np.int64).ravel()
    ends = np.loadtxt(os.path.join(folder, "purkinje_endnodes.txt"), dtype=np.int64).ravel() - 1
    if len(dom) != len(E):
        sys.exit(f"{folder}: {len(dom)} domains for {len(E)} elements")
    if ends.min() < 0 or ends.max() >= len(X):
        sys.exit(f"{folder}: end node out of range")
    deg = np.bincount(E.ravel(), minlength=len(X))
    if set(np.flatnonzero(deg == 1)) != set(ends):
        sys.exit(f"{folder}: the end nodes are not the network's tips and roots")
    dist, k = cKDTree(face_xyz).query(X[ends])
    jn = face_node[k]
    elen = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
    # roots: the end nodes at the sites' nodes
    root = {}
    for s, xyz in site_xyz.items():
        d = np.linalg.norm(X[ends] - xyz, axis=1)
        root[s] = int(ends[np.argmin(d)]) if d.min() < 1e-6 else None
    # stimulus elements: the elements outside the network domain, each piece holding one root
    stim = np.flatnonzero(dom != net_domain)
    piece_of = {}
    for s, r in root.items():
        if r is None:
            continue
        els = [e for e in stim if r in E[e]]
        seen = set(els)
        frontier = list(els)
        while frontier:
            e = frontier.pop()
            for nd in E[e]:
                for e2 in stim[np.any(E[stim] == nd, axis=1)]:
                    if e2 not in seen:
                        seen.add(e2)
                        frontier.append(e2)
        piece_of[s] = sorted(seen)
    # owner tree and path length of every node (from each root)
    adj = [[] for _ in range(len(X))]
    for e, (p, q) in enumerate(E):
        adj[p].append((q, e))
        adj[q].append((p, e))
    owner = np.full(len(X), -1)
    path = np.full(len(X), np.nan)
    names = [s for s in root if root[s] is not None]
    for i, s in enumerate(names):
        owner[root[s]] = i
        path[root[s]] = 0.0
        stack = [root[s]]
        while stack:
            u = stack.pop()
            for v, e in adj[u]:
                if owner[v] == -1:
                    owner[v] = i
                    path[v] = path[u] + elen[e]
                    stack.append(v)
    starts = {s: sorted({stim_start.get(int(dom[e])) for e in piece_of.get(s, [])}, key=lambda x: (x is None, x))
              for s in names}
    return dict(X=X, E=E, dom=dom, ends=ends, jn=jn, jdist=dist, elen=elen, root=root, stim=piece_of,
                owner=owner, path=path, names=names, starts=starts)


def network_activation(mu, net, vf, vt, cv, pmj, start, delay):
    """Muscle (no blocks, no layer) joined to the network; returns muscle activation, network activation (joined)
    and network activation on its own (no muscle)."""
    n = mu.n
    X, E = net["X"], net["E"]
    Nn = len(X)
    idx = n + np.arange(Nn)
    if pmj <= 0:
        idx[net["ends"]] = net["jn"]               # merged nodes, as set_projector does
    N = n + Nn
    w_mu = mu.le / mu.tissue_speed(vf, vt)
    a = [mu.a, idx[E[:, 0]]]
    b = [mu.b, idx[E[:, 1]]]
    w = [w_mu, net["elen"] / cv]
    src, ts = [], []
    for s in net["names"]:
        nodes = np.unique(E[net["stim"][s]].ravel())
        src.append(idx[nodes])
        ts.append(np.full(len(nodes), start[s] + delay[s]))
    src, ts = np.concatenate(src), np.concatenate(ts)
    if pmj > 0:
        # junction: network node -> muscle node after pmj ms; muscle -> network immediately (1e-6 ms)
        rows = np.concatenate([a[0], b[0], a[1], b[1], idx[net["ends"]], net["jn"], np.full(len(src), N)])
        cols = np.concatenate([b[0], a[0], b[1], a[1], net["jn"], idx[net["ends"]], src])
        data = np.concatenate([w[0], w[0], w[1], w[1], np.full(len(net["ends"]), pmj),
                               np.full(len(net["ends"]), 1e-6), ts])
        G = csr_matrix((data, (rows, cols)), shape=(N + 1, N + 1))
        AT = dijkstra(G, directed=True, indices=N)[:N]
    else:
        AT = shortest(N, np.concatenate(a), np.concatenate(b), np.concatenate(w), src, ts)
    # the network alone
    loc = np.arange(Nn)
    src_l = np.concatenate([np.unique(E[net["stim"][s]].ravel()) for s in net["names"]])
    ts_l = np.concatenate([np.full(len(np.unique(E[net["stim"][s]].ravel())), start[s] + delay[s])
                           for s in net["names"]])
    alone = shortest(Nn, loc[E[:, 0]], loc[E[:, 1]], net["elen"] / cv, src_l, ts_l)
    return AT[:n], AT[idx], alone


# ------------------------------------------------------------------------------------------------------------ output
def save_png(path, t, cases, window, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [["I", "II", "III"], ["aVR", "aVL", "aVF"], ["V1", "V2", "V3"], ["V4", "V5", "V6"]]
    fig, axs = plt.subplots(4, 3, figsize=(13, 11), sharex=True)
    m = (t >= window[0]) & (t <= window[1])
    for i, row in enumerate(order):
        for j, lead in enumerate(row):
            ax = axs[i, j]
            k = LEADS.index(lead)
            for c in cases:
                ax.plot(t[m], c["X"][m, k], color=c["color"], lw=c["lw"], alpha=c["alpha"], zorder=c["z"],
                        label=c["label"])
            ax.axhline(0, color="#b5b4ad", lw=0.6, zorder=0)
            ax.set_title(lead, fontsize=11, loc="left", color="#0b0b0b")
            ax.tick_params(labelsize=8, colors="#52514e")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 3:
                ax.set_xlabel("time (ms)", fontsize=9, color="#52514e")
    seen, handles = set(), []
    for h, lab in zip(*axs[0, 0].get_legend_handles_labels()):
        if lab not in seen:
            seen.add(lab)
            handles.append((h, lab))
    fig.suptitle(title, y=0.995, fontsize=12)
    fig.legend([h for h, _ in handles], [lab for _, lab in handles], loc="upper center", ncol=len(handles),
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.968))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_activation_vtu(path, P, T, arrays):
    g = vtk.vtkUnstructuredGrid()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(P, deep=True))
    g.SetPoints(pts)
    cells = vtk.vtkCellArray()
    off = np.arange(0, 4 * len(T) + 1, 4, dtype=np.int64)
    from vtk.util.numpy_support import numpy_to_vtkIdTypeArray
    cells.SetData(numpy_to_vtkIdTypeArray(off, deep=True), numpy_to_vtkIdTypeArray(T.ravel().astype(np.int64), deep=True))
    g.SetCells(vtk.VTK_TETRA, cells)
    for name, v in arrays:
        a = numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float32), deep=True)
        a.SetName(name)
        g.GetPointData().AddArray(a)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.SetDataModeToAppended()
    w.EncodeAppendedDataOff()
    w.SetCompressorTypeToZLib()
    w.Write()


# -------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="healthy_01_5pt/run_sept2", help="R28's run folder")
    ap.add_argument("--xml", default="solver_healthy01_5pt_sept.xml", help="the run's XML, in --run")
    ap.add_argument("--results", default="8-procs", help="folder of result_*.vtu and ecglead_*.txt, in --run")
    ap.add_argument("--sites", default="healthy_01_5pt/healthy01_5pt_sites.csv", help="the five sites (domain_id)")
    ap.add_argument("--diag", default="healthy_01_5pt/healthy01_5pt_diag.vtu", help="UVC and septal face labels")
    ap.add_argument("--networks", default="Purkinje/case01", help="make_purkinje.py's output folder")
    ap.add_argument("--seeds", default="1-10", help="e.g. 1-10 or 1,4")
    ap.add_argument("--cv", default="2,3,4", help="network conduction speeds to test, m/s (= mm/ms), comma-separated")
    ap.add_argument("--pmj-delay", type=float, default=0.0, help="delay from network to muscle at a junction, ms")
    ap.add_argument("--fine-until", type=float, default=120.0, help="every frame is read up to this time, ms")
    ap.add_argument("--coarse-step", type=float, default=10.0, help="frame spacing after --fine-until, ms")
    ap.add_argument("--out", default="Purkinje/virtual_test", help="output folder")
    ap.add_argument("--no-png", action="store_true", help="no figures")
    ap.add_argument("--no-vtu", action="store_true", help="no activation.vtu")
    ap.add_argument("--force", action="store_true", help="overwrite an earlier report in --out")
    a = ap.parse_args()
    t_start = time.time()
    seeds = parse_seeds(a.seeds)
    speeds = [float(v) for v in a.cv.split(",") if v.strip()]
    if not speeds or min(speeds) <= 0:
        sys.exit("--cv: give one or more positive speeds")
    run = a.run
    res_dir = os.path.join(run, a.results)
    xml_path = os.path.join(run, a.xml)
    os.makedirs(a.out, exist_ok=True)
    rep_path = os.path.join(a.out, "virtual_test_report.txt")
    if os.path.exists(rep_path) and not a.force:
        sys.exit(f"{rep_path} exists; use --force to overwrite or --out for another folder")
    say(f"virtual_test.py  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
        f"vtk {vtk.vtkVersion.GetVTKVersion()}")
    say(f"  run {run}, networks {a.networks}, seeds {a.seeds}, network speeds {a.cv} m/s, junction delay "
        f"{a.pmj_delay:g} ms")
    info = dict(script="virtual_test.py", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              vtk=vtk.vtkVersion.GetVTKVersion()),
                settings=dict(run=run, xml=a.xml, results=a.results, sites=a.sites, diag=a.diag, networks=a.networks,
                              seeds=seeds, cv_m_per_s=speeds, pmj_delay_ms=a.pmj_delay, fine_until_ms=a.fine_until,
                              coarse_step_ms=a.coarse_step, threshold_mV=THRESHOLD_MV, check_corr_min=CORR_MIN,
                              check_fit_rms_max_ms=FIT_RMS_MAX, fit_start=START),
                sources=SOURCES, inputs={}, checks={}, cases={})

    # ---- R28: XML, mesh, electrodes, ECG files
    say("\n1. R28's run")
    xi = parse_xml(xml_path)
    mesh_path = os.path.join(run, xi["mesh"])
    for k, p in (("xml", xml_path), ("mesh", mesh_path), ("sites", a.sites), ("diag", a.diag)):
        info["inputs"][k] = dict(path=p, md5=md5(p))
    is_r28 = info["inputs"]["xml"]["md5"] == R28_XML_MD5
    g = read_vtu(mesh_path)
    P = points_of(g)
    T = cells_of(g, 4)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int64)
    fib = vtk_to_numpy(g.GetCellData().GetArray("FIB_DIR")).astype(np.float64)
    El = np.array([np.loadtxt(os.path.join(run, f"{c}_coords.dat")) for c in "xyz"]).T
    D = [np.loadtxt(os.path.join(res_dir, f"ecglead_{k}.txt"), delimiter=",") for k in range(1, len(El) + 1)]
    t_file = D[0][:, 0]
    if len(El) != 10 or any(len(d) != len(t_file) or np.any(d[:, 0] != t_file) for d in D):
        sys.exit("expected 10 electrodes and ecglead files on one time grid")
    X_meas = to_leads(np.stack([d[:, 1] for d in D], 1))
    v0 = initial_vm(run, xi)
    sites_csv = list(csv.DictReader(open(a.sites)))
    site_domain = {r["site"]: int(r["domain_id"]) for r in sites_csv}
    site_node = {r["site"]: int(r["node"]) for r in sites_csv}
    say(f"  mesh {xi['mesh']}: {len(P):,} nodes, {len(T):,} tetrahedra; time step {xi['dt']:g} ms, a frame every "
        f"{xi['save_every']} steps; TP06 initial potential {v0:g} mV")
    t0_mu = time.time()
    mu = Muscle(P, T, fib, El)
    del fib
    su = Setup(mu, dom, xi, site_domain)
    say(f"  graph: {len(mu.le):,} edges (median {np.median(mu.le):.2f} mm), built in {time.time() - t0_mu:.0f} s; "
        f"layer domains {su.layer_ids} (LV-septal part {su.slow_ids}): {int(su.e_fast.sum()):,} + "
        f"{int(su.e_slow.sum()):,} edges")
    say("  blocks: " + ", ".join(f"{s} domain {site_domain[s]} at {su.start[s]:g} ms ({len(su.block[s])} nodes)"
                                  for s in su.sites))
    t_first = min(su.start.values())

    # ---- frames and check A
    say("\n2. R28's frames and check A (the frames reproduce R28's ecglead files)")
    fr = Frames(res_dir, xi["prefix"], xi["dt"], a.fine_until, a.coarse_step, P, v0, say)
    X_frames = virtual_ecg(fr, mu.W, np.zeros(mu.n), t_file)
    qrs_w = t_file <= a.fine_until
    corr_q = {k: float(np.corrcoef(X_frames[qrs_w, i], X_meas[qrs_w, i])[0, 1]) for i, k in enumerate(LEADS)}
    corr_b = {k: float(np.corrcoef(X_frames[:, i], X_meas[:, i])[0, 1]) for i, k in enumerate(LEADS)}
    amp = float(np.median([np.ptp(X_frames[qrs_w, i]) / np.ptp(X_meas[qrs_w, i]) for i in range(12)]))
    okA = check("A, QRS", min(corr_q.values()) >= CORR_MIN,
                f"correlation of every lead 0-{a.fine_until:g} ms >= {CORR_MIN}: lowest {min(corr_q.values()):.5f} "
                f"({min(corr_q, key=corr_q.get)})")
    okA &= check("A, whole beat", min(corr_b.values()) >= CORR_MIN,
                 f"correlation of every lead 0-{t_file[-1]:g} ms >= {CORR_MIN}: lowest {min(corr_b.values()):.5f} "
                 f"({min(corr_b, key=corr_b.get)}); amplitude ratio (median) {amp:.4f}")
    info["checks"]["A"] = dict(corr_qrs=corr_q, corr_beat=corr_b, amplitude_ratio=amp, passed=okA)
    if not okA:
        finish(a, info, t_start, stop="check A failed: the frames do not reproduce R28's ECG")

    # ---- check C: the rules on R28's own ECG files
    say("\n3. Check C (the run log's rules, as coded here, on R28's ecglead files)")
    s_meas = score(t_file, X_meas, t_first)
    s_frames = score(t_file, X_frames, t_first)
    say(f"  R28 measured   : {summary(s_meas)}")
    say(f"  R28 from frames: {summary(s_frames)}")
    act = fr.activation()
    if is_r28:
        r = s_meas["rules"]
        okC = all([abs(r["qrs_ms"] - R28_LOGGED["qrs_ms"]) < 0.051, abs(r["qt_ms"] - R28_LOGGED["qt_ms"]) < 0.051,
                   round(r["axis"]) == R28_LOGGED["axis"], r["transition"] == R28_LOGGED["transition"],
                   abs(r["v6_qR"] - R28_LOGGED["v6_qR"]) < 0.0051, r["t_checks"] == R28_LOGGED["t_checks"],
                   (not s_meas["why"]) == R28_LOGGED["start_normal"], first_text(s_meas["first"]) == R28_LOGGED["first"],
                   all(abs(r["rs"][k] - R28_LOGGED["rs"][k]) < 0.0051 for k in CHEST)])
        check("C", okC, "QRS, QT, axis, R/S V1-V6, transition, V6 q/R, T checks and QRS start as logged for R28 "
                        f"(QRS {R28_LOGGED['qrs_ms']} ms, QT {R28_LOGGED['qt_ms']} ms, axis {R28_LOGGED['axis']:g}, "
                        f"{R28_LOGGED['first']})")
        okD = (abs(np.nanmax(act) - R28_LOGGED["act_last"]) < 0.051
               and abs(np.nanpercentile(act, 95) - R28_LOGGED["act_p95"]) < 0.051)
        check("D", okD, f"R28's activation from its frames: last {np.nanmax(act):.1f} ms, 95% by "
                        f"{np.nanpercentile(act, 95):.1f} ms (logged {R28_LOGGED['act_last']} and "
                        f"{R28_LOGGED['act_p95']})")
        info["checks"]["C"] = dict(passed=okC)
        info["checks"]["D"] = dict(passed=okD)
    else:
        say("  (not R28's XML: checks C and D are skipped)")

    # ---- the model of R28's set-up
    say("\n4. Model of R28's set-up, fitted to R28's activation")
    say(f"  R28's activation: {np.isfinite(act).mean() * 100:.2f}% of nodes, first {np.nanmin(act):.1f} ms, last "
        f"{np.nanmax(act):.1f} ms")
    if not np.all(np.isfinite(act)):
        say(f"  {int((~np.isfinite(act)).sum())} nodes do not reach {THRESHOLD_MV:g} mV by {a.fine_until:g} ms "
            "(left out of the fit)")
    t_fit = time.time()
    th, a_base, rms = su.fit(act, say)
    err = a_base - act
    ok = np.isfinite(err)
    vf, vt, vl, vs = (float(x) for x in np.exp(th[:4]))
    delay = {s: float(th[4 + k]) for k, s in enumerate(su.sites)}
    say(f"  fitted in {time.time() - t_fit:.0f} s: {su.describe(th)}")
    okB = check("B", rms <= FIT_RMS_MAX, f"RMS error of the model's activation {rms:.2f} ms <= {FIT_RMS_MAX} ms "
                                         f"(median {np.median(err[ok]):+.2f}, 5-95% {np.percentile(err[ok], 5):+.2f} "
                                         f"to {np.percentile(err[ok], 95):+.2f} ms)")
    info["checks"]["B"] = dict(rms_ms=rms, passed=okB)
    info["fit"] = dict(vf=vf, vt=vt, vl=vl, vs=vs, delays_ms=delay, rms_ms=rms,
                       error_ms=dict(median=float(np.median(err[ok])), p5=float(np.percentile(err[ok], 5)),
                                     p95=float(np.percentile(err[ok], 95))))
    if not okB:
        finish(a, info, t_start, stop="check B failed: the model does not reproduce R28's activation")

    # regions (for the report)
    dg = read_vtu(a.diag, point_arrays=("uvc_intraventricular", "septum_rv_face"), cell_arrays=())
    if np.abs(points_of(dg) - P).max() > 1e-6:
        sys.exit(f"{a.diag}: nodes differ from the mesh")
    iv = vtk_to_numpy(dg.GetPointData().GetArray("uvc_intraventricular")).astype(np.float64)
    rvf = vtk_to_numpy(dg.GetPointData().GetArray("septum_rv_face")).astype(np.float64) > 0.5
    lv_sign = np.sign(iv[site_node["LV_sept"]])
    is_lv = np.sign(iv) == lv_sign

    def act_stats(x):
        return dict(first=float(np.nanmin(x)), last=float(np.nanmax(x)), p95=float(np.nanpercentile(x, 95)),
                    lv_last=float(np.nanmax(x[is_lv])), rv_last=float(np.nanmax(x[~is_lv])),
                    rv_septal_face_median=float(np.nanmedian(x[rvf])))

    cases = []

    def add_case(name, label, X, s, extra):
        c = dict(name=name, label=label, X=X, s=s, extra=extra,
                 corr_qrs_min=float(min(np.corrcoef(X[qrs_w, i], X_meas[qrs_w, i])[0, 1] for i in range(12))))
        cases.append(c)
        say(f"  {label:34s} {summary(s)}")
        return c

    say("\n5. Virtual ECGs, scored by the run log's rules (t0 = first stimulus, "
        f"{t_first:g} ms)")
    add_case("R28_measured", "R28 measured (ecglead files)", X_meas, s_meas,
             dict(activation=act_stats(act)))
    add_case("R28_frames", "R28 from its frames (check A)", X_frames, s_frames, dict(activation=act_stats(act)))
    X_model = virtual_ecg(fr, mu.W, np.nan_to_num(a_base - act), t_file)
    add_case("R28_model", "R28 with the model's activation", X_model, score(t_file, X_model, t_first),
             dict(activation=act_stats(a_base)))

    # ---- networks
    say(f"\n6. The networks ({a.networks}): network speed {', '.join(f'{v:g}' for v in speeds)} m/s, junction delay "
        f"{a.pmj_delay:g} ms")
    par = json.load(open(os.path.join(a.networks, "parameters.json")))
    net_dom = int(par["domains"]["network"])
    stim_start = {int(k): float(v) for k, v in par["domains"]["stimulus"].items()}
    rf = vtk.vtkXMLPolyDataReader()
    rf.SetFileName(os.path.join(a.networks, "endo_face.vtp"))
    rf.Update()
    face_xyz = points_of(rf.GetOutput())
    face_node = vtk_to_numpy(rf.GetOutput().GetPointData().GetArray("GlobalNodeID")).astype(np.int64) - 1
    if np.abs(P[face_node] - face_xyz).max() > 1e-9:
        sys.exit("endo_face.vtp: coordinates differ from the mesh's nodes")
    site_xyz = {s: P[site_node[s]] for s in su.sites}
    info["inputs"]["networks"] = dict(parameters=dict(path=os.path.join(a.networks, "parameters.json"),
                                                      md5=md5(os.path.join(a.networks, "parameters.json"))),
                                      endo_face=dict(path=os.path.join(a.networks, "endo_face.vtp"),
                                                     md5=md5(os.path.join(a.networks, "endo_face.vtp"))), seeds={})
    for seed in seeds:
        folder = os.path.join(a.networks, f"seed{seed:02d}")
        say(f"  seed {seed}:")
        need = ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt", "network.json")
        missing = [f for f in need if not os.path.exists(os.path.join(folder, f))]
        if missing:
            check(f"seed {seed}, files", False, f"missing in {folder}: " + ", ".join(missing))
            continue
        sums = {f: md5(os.path.join(folder, f)) for f in need[:3]}
        info["inputs"]["networks"]["seeds"][seed] = sums
        rec = json.load(open(os.path.join(folder, "network.json"))).get("files_md5", {})
        if not check(f"seed {seed}, files as make_purkinje.py wrote them", all(rec.get(f) == sums[f] for f in sums),
                     "md5 of " + ", ".join(sums) + " as in network.json"):
            continue
        net = load_network(folder, net_dom, stim_start, face_xyz, face_node, site_xyz)
        ok_net = True
        ok_net &= check(f"seed {seed}, junctions on face nodes", net["jdist"].max() <= 1e-6,
                        f"{len(net['ends'])} junctions, farthest {net['jdist'].max():.2e} mm from a face node")
        ok_net &= check(f"seed {seed}, one junction per node", len(np.unique(net["jn"])) == len(net["jn"]),
                        f"{len(np.unique(net['jn']))} distinct mesh nodes")
        miss = [s for s in su.sites if net["root"].get(s) is None or not net["stim"].get(s)]
        ok_net &= check(f"seed {seed}, five roots with stimulus elements", not miss,
                        "missing: " + ", ".join(miss) if miss else
                        ", ".join(f"{s} {len(net['stim'][s])} elements" for s in su.sites))
        bad_t = [s for s in net["names"] if net["starts"][s] != [su.start[s]]]
        ok_net &= check(f"seed {seed}, start times as R28's blocks", not bad_t,
                        "differ: " + ", ".join(f"{s} {net['starts'][s]} vs {su.start[s]}" for s in bad_t) if bad_t
                        else ", ".join(f"{s} {su.start[s]:g}" for s in su.sites) + " ms")
        if not ok_net:
            continue
        own = net["owner"][net["ends"]]
        trees = {}
        for i, nm in enumerate(net["names"]):
            j = net["ends"][(own == i) & (net["ends"] != net["root"][nm])]
            straight = np.linalg.norm(net["X"][j] - net["X"][net["root"][nm]], axis=1)
            trees[nm] = dict(junctions=int(np.sum(own == i)),
                             cable_mm=float(net["elen"][net["owner"][net["E"][:, 0]] == i].sum()),
                             longest_path_mm=float(net["path"][j].max()) if len(j) else 0.0,
                             path_over_straight=float(np.median(net["path"][j] / straight)) if len(j) else None)
        grows = trees.get("RV_sept", {}).get("cable_mm", 0.0) >= RV_SEPT_GROWS_MM
        say("    trees: " + "; ".join(f"{nm} {t_['cable_mm']:.0f} mm, {t_['junctions']} junctions, path / straight "
                                      + (f"{t_['path_over_straight']:.2f}" if t_["path_over_straight"] else "-")
                                      for nm, t_ in trees.items())
            + f" -> RV_sept's tree {'grows' if grows else 'stops early'}")
        for cv in speeds:
            t_seed = time.time()
            a_net, a_nodes, alone = network_activation(mu, net, vf, vt, cv, a.pmj_delay, su.start, delay)
            dAT = a_net - a_base
            Xv = virtual_ecg(fr, mu.W, dAT, t_file)
            s = score(t_file, Xv, t_first)
            late = {nm: float(np.median(alone[net["ends"][own == i]] - act[net["jn"][own == i]]))
                    for i, nm in enumerate(net["names"])}
            retro = int(np.sum(a_nodes[net["ends"]] < alone[net["ends"]] - 0.05))
            ex = dict(seed=seed, cv=cv, activation=act_stats(a_net),
                      dAT=dict(median=float(np.median(dAT)), p5=float(np.percentile(dAT, 5)),
                               p95=float(np.percentile(dAT, 95))),
                      junctions=int(len(net["ends"])), trees=trees, rv_sept_grows=bool(grows),
                      junction_arrival_minus_R28_ms=late, junctions_reached_from_muscle=retro,
                      network_last_ms=float(np.max(alone)), seconds=time.time() - t_seed,
                      act_map=a_net.astype(np.float32))
            add_case(f"seed{seed:02d}_cv{cv:g}", f"seed {seed}, {cv:g} m/s", Xv, s, ex)
            say(f"      activation last {ex['activation']['last']:.1f} ms (LV {ex['activation']['lv_last']:.1f}, RV "
                f"{ex['activation']['rv_last']:.1f}), 95% by {ex['activation']['p95']:.1f}, RV septal face median "
                f"{ex['activation']['rv_septal_face_median']:.1f}; network reaches its junctions later than R28's "
                f"activation by (median) " + ", ".join(f"{nm} {v:+.1f}" for nm, v in late.items())
                + f" ms; {retro} of {ex['junctions']} junctions reached first from the muscle")
    finish(a, info, t_start, cases=cases, t_file=t_file, mu=mu, act=act, a_base=a_base, speeds=speeds)


def finish(a, info, t_start, stop=None, cases=None, t_file=None, mu=None, act=None, a_base=None, speeds=()):
    cases = cases or []
    if stop:
        say(f"\nSTOPPED: {stop}")
    else:
        say("\n7. Table (criteria: " + "; ".join(f"{i + 1} {d}" for i, (_, d) in enumerate(CRITERIA)) + ")")
        hdr = ["case", "network speed (m/s)", "RV_sept tree", "junctions", "QRS (ms)", "axis (deg)", "R/S V1",
               "transition", "V6 q/R", "T checks", "QRS start", "criteria met", "criteria failed",
               "last activation (ms)", "95% activated (ms)", "LV last (ms)", "RV last (ms)",
               "RV septal face median (ms)", "lowest QRS correlation with R28"]
        rows = []
        for c in cases:
            r, s, ex = c["s"]["rules"], c["s"], c["extra"]
            ac = ex["activation"]
            grows = "" if "rv_sept_grows" not in ex else ("grows" if ex["rv_sept_grows"] else "stops early")
            head = [c["label"], ex.get("cv", ""), grows, ex.get("junctions", "")]
            if r.get("qrs_off") is None:
                rows.append(head + ["not found"] + [""] * 8 + [round(ac["last"], 1), round(ac["p95"], 1),
                                                              round(ac["lv_last"], 1), round(ac["rv_last"], 1),
                                                              round(ac["rv_septal_face_median"], 1), ""])
                continue
            failed = [d for k, d in CRITERIA if not s["crit"][k]]
            rows.append(head + [round(r["qrs_ms"], 1), round(r["axis"]), round(r["rs"]["V1"], 2), r["transition"],
                                round(r["v6_qR"], 2), r.get("t_checks"), "normal" if not s["why"] else "; ".join(s["why"]),
                                f"{s['met']}/7", "; ".join(failed), round(ac["last"], 1), round(ac["p95"], 1),
                                round(ac["lv_last"], 1), round(ac["rv_last"], 1), round(ac["rv_septal_face_median"], 1),
                                round(c["corr_qrs_min"], 3)])
        with open(os.path.join(a.out, "virtual_test_table.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(hdr)
            wr.writerows(rows)
        say(f"  {'case':32s} {'RV_sept':11s} {'QRS':>6s} {'axis':>5s} {'V1 R/S':>6s} {'trans':>5s} {'V6 q/R':>6s} "
            f"{'T':>3s} {'met':>4s}   last / 95% / RV septal face (ms)   failed")
        for row in rows:
            if row[4] == "not found":
                say(f"  {row[0]:32s} {row[2]:11s} QRS end not found; activation last {row[13]:.1f} ms")
                continue
            say(f"  {row[0]:32s} {row[2]:11s} {row[4]:6.1f} {row[5]:5d} {row[6]:6.2f} {row[7]:>5s} {row[8]:6.2f} "
                f"{str(row[9]):>3s} {row[11]:>4s}   {row[13]:5.1f} / {row[14]:5.1f} / {row[17]:5.1f}"
                f"          {row[12]}")
        seeds_c = [c for c in cases if "seed" in c["extra"]]
        if seeds_c:
            say("\n  By network speed and RV_sept's tree (median [range]):")
            for cv in speeds:
                for lab, want in (("grows", True), ("stops early", False)):
                    grp = [c for c in seeds_c if c["extra"]["cv"] == cv and c["extra"]["rv_sept_grows"] == want]
                    ok_g = [c for c in grp if c["s"]["rules"].get("qrs_off") is not None]
                    if not ok_g:
                        continue

                    def rng(f, d=1):
                        v = [f(c) for c in ok_g]
                        return f"{np.median(v):.{d}f} [{min(v):.{d}f}-{max(v):.{d}f}]"
                    say(f"    {cv:g} m/s, RV_sept {lab:11s} (seeds " + ", ".join(str(c['extra']['seed']) for c in grp)
                        + f"): QRS {rng(lambda c: c['s']['rules']['qrs_ms'])} ms, axis "
                        f"{rng(lambda c: c['s']['rules']['axis'], 0)}, V1 R/S {rng(lambda c: c['s']['rules']['rs']['V1'], 2)}"
                        f", criteria met {rng(lambda c: c['s']['met'], 0)}, last activation "
                        f"{rng(lambda c: c['extra']['activation']['last'])} ms, RV septal face "
                        f"{rng(lambda c: c['extra']['activation']['rv_septal_face_median'])} ms")
        np.savez_compressed(os.path.join(a.out, "virtual_ecg.npz"), t=t_file, leads=np.array(LEADS),
                            cases=np.array([c["name"] for c in cases]), X=np.stack([c["X"] for c in cases]))
        for c in cases:
            s = c["s"]
            info["cases"][c["name"]] = dict(label=c["label"], rules=s["rules"], first=s["first"], why=s["why"],
                                            criteria=s["crit"], met=s.get("met"),
                                            corr_qrs_min_with_R28=c["corr_qrs_min"],
                                            **{k: v for k, v in c["extra"].items() if k != "act_map"})
        if not a.no_png and seeds_c:
            col = {"ref": "#0b0b0b", True: "#2a78d6", False: "#eb6834"}
            for cv in speeds:
                pc = [dict(X=cases[0]["X"], color=col["ref"], lw=1.8, alpha=1.0, z=5, label="R28 measured")]
                for c in seeds_c:
                    if c["extra"]["cv"] != cv:
                        continue
                    g_ = c["extra"]["rv_sept_grows"]
                    pc.append(dict(X=c["X"], color=col[g_], lw=0.9, alpha=0.8, z=3,
                                   label="seed, RV_sept tree grows" if g_ else "seed, RV_sept tree stops early"))
                ttl = f"Virtual ECG of the Purkinje networks at {cv:g} m/s against R28"
                save_png(os.path.join(a.out, f"virtual_ecg_qrs_cv{cv:g}.png"), t_file, pc, (0, 160), ttl + ", QRS")
                save_png(os.path.join(a.out, f"virtual_ecg_beat_cv{cv:g}.png"), t_file, pc, (0, t_file[-1]),
                         ttl + ", whole beat")
            say("\n  figures: " + ", ".join(f"virtual_ecg_qrs_cv{cv:g}.png, virtual_ecg_beat_cv{cv:g}.png"
                                           for cv in speeds))
        if not a.no_vtu and mu is not None:
            arrays = [("R28_measured", act), ("R28_model", a_base)]
            arrays += [(c["name"], c["extra"]["act_map"]) for c in seeds_c]
            save_activation_vtu(os.path.join(a.out, "activation.vtu"), mu.P, mu.T, arrays)
            say("  activation.vtu: point arrays " + ", ".join(nm for nm, _ in arrays) + " (ms)")
    info["failed"] = FAILED
    info["seconds"] = time.time() - t_start
    end = "all checks passed" if not FAILED and not stop else ("FAILED: " + ", ".join(FAILED) if FAILED else "stopped")
    say(f"\n{end} ({info['seconds'] / 60:.1f} min)")
    with open(os.path.join(a.out, "virtual_test.json"), "w") as f:
        json.dump(info, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    with open(os.path.join(a.out, "virtual_test_report.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    sys.exit(0 if not FAILED and not stop else 1)


if __name__ == "__main__":
    main()
