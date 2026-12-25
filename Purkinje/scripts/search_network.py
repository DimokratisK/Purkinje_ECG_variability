#!/usr/bin/env python3
"""
search_network.py -- the network search (Purkinje/log.md sections 15 and 16), scored by the run log's seven criteria
                     with the virtual test's model; no solver run.
                     part (a): the network speed and the start times of the five trees of one network.
                     part (b): the same, and each tree's first branch (length, direction), a network grown per case.
                     part order: the growth-order test, one case's networks grown in the plugin's fixed order and
                     shuffled as in the authors' code, over several seeds.
                     part robust: part (b)'s search with every case grown from several seeds, ranked by its median;
                     and how much of each result the seed decides (log.md section 23).
                     part seeds: the two tuned set-ups (the one-seed set-up, run_b's; the ten-seed set-up, the
                     seed-robust search's best) each grown from many seeds: how their networks spread (log.md
                     section 23, 14 Dec 2026).

Why
  The full beat of seed 1 at 2 m/s (run_seed01) met 2 of the 7 criteria, as virtual_test.py had predicted (log.md
  section 14). Before the next solver run, this searches the set-ups that need no new network: the network speed and
  when each tree starts, inside the physiological timing (Durrer et al. 1970; MedalCare-XL, Gillette et al. 2023), as
  Alvarez-Barrientos et al. (2025) fit a network's speed and the timing of its trees to an ECG with an eikonal model.
  Part (a) met at most 4 of 7: R/S in V1, the transition and V2's T wave failed in every case. Part (b) adds what
  Alvarez-Barrientos et al. (2025) also fit, each tree's first segment (their initial bundles and fascicles): here
  the first branch of each of the five trees, its length and its direction on the surface.

Method (full description and sources: Purkinje/log.md sections 15 and 16)
  1. As virtual_test.py, steps 1-4, with its code (imported, unchanged): R28's mesh, frames and ecglead files (check
     A), the run log's rules on R28's ecglead files (checks C, D), the graph eikonal fitted to R28's activation
     (check B); the network (--seed) with virtual_test.py's checks.
  2. From your coupling test (--coupling, coupling.json): the junction delay from network to muscle (the median of the
     captured junctions, 5.0 ms) and each tree's launch (0.73-0.92 ms), in place of virtual_test.py's no delay and
     R28's block launches (1.6-2.7 ms). Muscle to network: no delay, as virtual_test.py.
  3. Check E: this model, with R28's start times at 2 m/s, against your full beat (--beat: its ecglead files, and
     beat_activation.vtu if present): the same pass and fail on the seven criteria, the QRS within 5 ms, the median
     correlation of the 12 leads over 0-130 ms at least 0.95.
  4. Fast virtual ECG: the sum of virtual_test.py's virtual_ecg (each node's Vm trace of R28, linear between frames,
     shifted by the change of activation time; pseudo-ECG with the solver's formula) computed exactly from the
     traces' slope changes, binned on the 0.1 ms grid. Check F: equal to virtual_ecg on check E's case (largest
     difference at most 1e-5 of each lead's range).
  5. Search box: network speed 2-4 m/s (Alvarez-Barrientos et al. 2025); LV_sept, LV_ant, LV_post 1-6 ms (Durrer et
     al. 1970: the LV endocardial sites 0-5 ms after the start of LV activity; 1 ms is the first stimulus of R28);
     RV_sept and RV_mod 0-10 ms after the earliest LV tree (Durrer: RV 5-10 ms after LV; MedalCare-XL: the
     moderator band 0-10 ms after the fascicular sites). Stage 1: --n1 Latin-hypercube cases (McKay et al. 1979;
     Alvarez-Barrientos et al. 2025 start from 250). Stages 2 and 3: --n2 cases around each of the --centers best
     cases, in a box of +-25% (stage 2) and +-10% (stage 3) of each range. Ranking: criteria met, then the distance
     to normal: the sum over the seven criteria of how far each misses, in units of 10 ms (QRS outside 60-100 ms),
     30 deg (axis outside -30 to +90), a factor 2 (R/S in V1 at or above 1, log2), one lead (transition outside
     V3-V4), 0.25 (q/R in V6 at or above 0.25, (q/R - 0.25) / 0.25), one failed T check and one failed QRS-start
     finding (no r first in V1 or V2; V2, V3 not starting with r; each judged lead with q >= 25% of R; each of V4-V6
     starting with Q or QS). It is 0 only when all seven are met.
  6. Sensitivity over stage 1: partial rank correlation of each parameter with each result (Marino et al. 2008).
  Part (b), in addition:
  7. Box: each tree's first branch 2-50 mm long (Alvarez-Barrientos et al. 2025: fascicles 2-50 mm; now 8 mm) and
     turned -90 to +90 deg about the surface normal from 'away from the top of the septum' (the plugin's Branch
     angle; their fascicle angles span 180 deg too). Speed and start times as in part (a). Values on a grid: speed
     0.01 m/s, start times 0.1 ms (the solver's time step), lengths 0.1 mm, angles 0.1 deg, so that the best case can
     be written exactly by make_purkinje.py.
  8. Each case grows its network with make_purkinje.py's code (imported; seed --seed; the same sheets and settings as
     --networks, checked by md5), runs make_purkinje.py's checks (a case that fails one is dropped and counted), then
     the same model and scoring as part (a). The trees beyond the first branches are regrown too: seed 1's random
     generator, but the shapes follow the new first branches. The plugin stops a branch where it leaves the sheet or
     comes within a fifth of its length of another branch, so a first branch can grow shorter than asked (reported
     as grown), and a tree can stop early.
  9. Check G: with the first branches at 8 mm and 0 deg, the grown network is --networks/seedNN, file for file (md5),
     and gives the same leads and activation as that network read from its files (part (a)'s way), so the search's
     networks are what make_purkinje.py writes on this machine (the growth can differ between machines: log.md
     section 9). Check H: the best case regrown after the search gives the same files and results.
 10. Trees that stop early: a tree with less than 100 mm of cable (in seeds 1-10 each tree either stopped within
     74 mm or grew to 167 mm or more; log.md section 10). --rank complete (default): the cases with every tree grown
     rank first, then criteria met, then distance (also for the centres of stages 2 and 3); the best case by the
     criteria alone is reported as well (its network in best_network_criteria/, check H2). --rank criteria: criteria
     met, then distance, for every case alike; the best case with every tree grown is reported as well
     (best_network_all_trees/, check H2).
  Part order, the growth-order test (log.md section 22):
 11. The plugin grows each generation's branches in the order they were made; the authors' code shuffles them in
     place, so they grow in a random order (log.md section 21.2). With one case's speed, start times and first
     branches (--order-case: part (b)'s best, the set-up of run_b), each seed of --order-seeds grows its network
     twice, in the plugin's fixed order and shuffled (make_purkinje.py's code with --shuffle), with part (b)'s
     set-up (check G first), and each network is scored with part (b)'s model. Check O: the fixed order with seed
     --seed gives --order-network file for file (md5) and the case's leads (--order-case's _best_ecg.npz). Check P:
     every shuffled network differs from its fixed one (the shuffle took effect).
 12. Decision: the growth order matters if the two orders differ in the median criteria met, by more than 5 ms in
     the median QRS (check E's tolerance for this model's QRS) or by more than 15 deg in the median axis (half the
     30 deg unit of the distance to normal). Then part (b) is to be rerun with the shuffle; else the fixed order
     stays. The Mann-Whitney U test (two-sided) is reported alongside, for information.
  Part robust, the network's randomness (log.md section 23):
 13. Why: grown from seeds 1-10, run_b's set-up met 3 to 6 of 7 (part order), and part (b) chose it on seed 1 alone.
     Reference and check R: --robust-reference's best case (run_b's set-up) on every seed of --robust-seeds; with
     --robust-order-test's networks (grown on this machine) it must give the same fixed-order networks (md5) and
     leads, seed by seed.
 14. A2, the seed-robust search: part (b)'s three stages (--n1 Latin-hypercube cases, then --n2 around each of the
     --centers best at +-25% and +-10% of each range; --sample-seed), every case grown from each seed of
     --robust-seeds (plugin's order) and scored with part (b)'s model. A network dropped by the network checks,
     without a QRS end, or with a tree under 100 mm of cable counts 0 criteria met. Ranking (also for the centres of
     stages 2 and 3): the median criteria met over the case's networks, then the median distance to normal: a
     choice by performance over the random part (robust design; Beyer & Sendhoff 2007). Check H: the best case regrown
     (networks/seedNN, kept with make_purkinje.py's files) gives the search's networks and results. Rule 2 (log.md
     section 23, set before the run): the best case becomes the case of record if its median criteria met is above
     the reference's, or equal with a lower median distance to normal.
 15. A1, the seed's share: over stage 1's cases with every network scored, each result's variance is split by the law
     of total variance into the seed's part, the mean of the cases' variances over their seeds, and the set-up's
     part, the variance of the cases' means less the seed's share of it (one-way random-effects variance components,
     Searle et al. 1992; for stochastic simulators, Marrel et al. 2012 and Hart et al. 2017). The seed's share
     carries a percentile bootstrap interval over the cases (--boot resamples; Efron & Tibshirani 1993). The axis
     enters as its unit vector (Mardia & Jupp 2000); its SDs are given in degrees, close for small spreads. Results:
     QRS, axis, log2 R/S in V1, transition (lead number), V6 q/R, T checks passed, QT, criteria met, distance; every
     scored network counts as scored (the 100 mm rule is the ranking's, not a result of the model).
 16. Sensitivity of the seed-averaged results over stage 1 (partial rank correlation, as step 6), with each case's
     spread of criteria met over its seeds: which parameters make a set-up more or less seed-sensitive.
 17. Part seeds (log.md section 23, approved 14 Dec 2026): the one-seed set-up (--robust-reference's best, run_b's,
     tuned on seed 1) and the ten-seed set-up (--seeds-robust's best, case 413, tuned on the median over seeds 1-10)
     are each grown from every seed of --seeds-range and scored with part (b)'s model, as part robust does (plugin's
     order; check G first). Check S: the networks of seeds that part robust also grew for the same set-up
     (--seeds-check) have its purkinje.vtu md5, criteria met and distance. Results per set-up: criteria met by the
     search's rule (a network dropped, without a QRS end or with a tree under 100 mm counts 0): its distribution,
     median, and the share of networks meeting 6 or more with a Wilson 95% interval (Wilson 1927); each result's SD
     over the scored networks (as A1: every scored network; the axis as a unit vector, in degrees) with a percentile
     bootstrap interval. The comparison: SD(ten-seed) / SD(one-seed) per result, the two set-ups' networks resampled
     independently, percentile and BCa 95% intervals (Efron & Tibshirani 1993, ch. 13-14; --boot resamples, seed
     2027). Rule, fixed before the run: a ratio is below or above 1 only if both intervals exclude 1 on that side;
     consistent with 1 if both include it; otherwise not separated. The surrogate reproduces the spread of the full
     beats for 7 of the 9 results (log.md section 23, 14 Dec), not for log2 R/S in V1 (it under-spreads) and V6 q/R
     (it over-spreads).

Writes, in --out (default Purkinje/search_a or Purkinje/search_b; part (b) files are named search_b_*)
  search_a_report.txt       everything printed
  search_a_cases.csv        every case: stage, speed, start times, results, criteria met, distance
  search_a.json             settings, inputs (md5), checks, reference cases, best cases, sensitivity, software
  search_a_best_ecg.npz     12 leads of the best case and of R28's timing at 2 m/s (this model), on the 0.1 ms grid
  search_a_ecg.png          12 leads: the best case, your full beat, R28 (unless --no-png)
  search_a_activation.vtu   R28's mesh: activation of the best case and of R28's timing at 2 m/s (this model), and
                            their difference (unless --no-vtu); part (b): of the best case and of part (a)'s best
  best_network/seedNN/      part (b): the best case's network as make_purkinje.py writes it (purkinje_view.vtu for
                            ParaView), and the make_purkinje.py command for it in the report
  best_network_criteria/    part (b): the same for the other ranking's best case, if it is not the best case
  (or best_network_all_trees/ with --rank criteria)

Writes, part order, in --out (default Purkinje/order_test)
  order_test_report.txt     everything printed
  order_test_cases.csv      every network: order, seed, results, criteria, cable and junctions per tree
  order_test.json           settings, inputs (md5), checks, every network's results, the comparison, the decision
  order_test_ecg.npz        12 leads of every network (and of the case as --order-case stored it)
  order_test.png            QRS, axis, R/S in V1, criteria met and cable per network, fixed against shuffled
  networks/fixed/seedNN/, networks/shuffled/seedNN/   every network, as make_purkinje.py writes it

Writes, part robust, in --out (default Purkinje/robust)
  robust_report.txt         everything printed
  robust_cases.csv          every network: stage, case, seed, parameters, results, counted or not, cable, md5
  robust_by_case.csv        every case, ranked: median criteria met and distance, criteria met per seed
  robust_split.csv          A1: each result's seed and set-up variance, the seed's share and its interval
  robust.json               settings, inputs (md5), checks, reference, best case, top 10, A1, sensitivity, rule 2
  robust_ecg.npz            12 leads of the reference's and the best case's networks (one key per network,
                            reference_seedNN and best_seedNN: the predictions for their full beats)
  robust_activation.vtu     R28's mesh: the muscle's predicted activation for each of them (unless --no-vtu)
  robust.png                A1's shares; criteria met per seed, reference against best (unless --no-png)
  networks/seedNN/          the best case's networks, as make_purkinje.py writes them

Writes, part seeds, in --out (default Purkinje/seed_ensembles)
  seeds_report.txt          everything printed
  seeds_cases.csv           every network: set-up, case, seed, counted or not, the nine results, cable, md5
  seeds.json                settings, inputs (md5), checks, each set-up's distribution and SDs, the ratios
  seeds.png                 criteria met per set-up; the ratios with their intervals (unless --no-png)

Usage (from SimVascular_project_files; needs numpy, scipy >= 1.7, vtk >= 9, matplotlib unless --no-png)
  python3 Purkinje/scripts/search_network.py                 (part a; 4 parallel workers; --workers to change)
  python3 Purkinje/scripts/search_network.py --part b --workers 16
  (part b: about 2.5 GB + 0.6 GB per worker; fewer workers are used if the memory available is less)
  python3 Purkinje/scripts/search_network.py --part order --workers 16     (the growth-order test; memory as part b)
  python3 Purkinje/scripts/search_network.py --part robust --workers 16    (the seed-robust search; memory as part b)
  python3 Purkinje/scripts/search_network.py --part seeds --workers 16     (the two tuned set-ups on seeds 1-200;
                                                                            memory as part b)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one thread per worker process

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import multiprocessing as mp
import platform
import shutil
import sys
import tempfile
import time

import numpy as np
import scipy
import vtk
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, norm, qmc, rankdata
from scipy.stats import t as student_t
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import virtual_test as vt                    # noqa: E402  (the virtual test's code, unchanged)

SITES = ("LV_sept", "LV_ant", "LV_post", "RV_sept", "RV_mod")
LV_SITES, RV_SITES = SITES[:3], SITES[3:]
PARAMS = ("cv", "LV_sept", "LV_ant", "LV_post", "RV_sept_after", "RV_mod_after")
PARAM_TEXT = dict(cv="network speed (m/s)", LV_sept="LV_sept start (ms)", LV_ant="LV_ant start (ms)",
                  LV_post="LV_post start (ms)", RV_sept_after="RV_sept after the first LV tree (ms)",
                  RV_mod_after="RV_mod after the first LV tree (ms)")
BOX = dict(cv=(2.0, 4.0), LV_sept=(1.0, 6.0), LV_ant=(1.0, 6.0), LV_post=(1.0, 6.0), RV_sept_after=(0.0, 10.0),
           RV_mod_after=(0.0, 10.0))
FIRST_MM = (2.0, 50.0)                          # part (b): first-branch length, mm
FIRST_DEG = (-90.0, 90.0)                       # part (b): first-branch angle, deg
GROWN_MM = 100.0                                # part (b): a tree with less cable stopped early (log.md section 10:
                                                # in seeds 1-10 each tree stopped within 74 mm or grew to 167 mm or more)
MEM_GB = dict(base=2.5, worker=0.6)             # part (b): memory, parent and per worker (measured 1.9 and 0.3-0.7 GB)
PARAMS_B = PARAMS + tuple(f"{s}_first_mm" for s in SITES) + tuple(f"{s}_first_deg" for s in SITES)
PARAM_TEXT.update({f"{s}_first_mm": f"{s} first branch (mm)" for s in SITES})
PARAM_TEXT.update({f"{s}_first_deg": f"{s} first-branch angle (deg)" for s in SITES})
BOX_B = dict(BOX, **{f"{s}_first_mm": FIRST_MM for s in SITES}, **{f"{s}_first_deg": FIRST_DEG for s in SITES})
DECIMALS_B = dict(cv=2, LV_sept=1, LV_ant=1, LV_post=1, RV_sept_after=1, RV_mod_after=1,
                  **{f"{s}_first_mm": 1 for s in SITES}, **{f"{s}_first_deg": 1 for s in SITES})
CHECK_E = dict(qrs_ms=5.0, median_corr=0.95, window_ms=130.0)
CHECK_F_MAX = 1e-5
USED_ELECTRODES = (0, 1, 2, 4, 5, 6, 7, 8, 9)   # RA, LA, LL, V1-V6 (RL, the 4th, does not enter the leads)
SOURCES = {
    "timing": "Durrer D, van Dam RT, Freud GE, Janse MJ, Meijler FL, Arzbaecher RC. Total excitation of the isolated "
              "human heart. Circulation 1970;41:899-912: three LV endocardial areas excited 0-5 ms after the start of "
              "LV activity, the RV endocardium 5-10 ms after it. Gillette et al. 2023 (MedalCare-XL), Table 1: the "
              "fascicular sites together, the moderator band 0-10 ms later",
    "speed": "Alvarez-Barrientos F, Salinas-Camus M, Pezzuto S, Sahli Costabal F. Probabilistic learning of the "
             "Purkinje network from the electrocardiogram. Med Image Anal 2025;101:103460: network speed 2-4 m/s, "
             "root timing and speed fitted to the ECG with an eikonal model, starting from 250 Latin-hypercube cases",
    "sampling": "McKay MD, Beckman RJ, Conover WJ. A comparison of three methods for selecting values of input "
                "variables in the analysis of output from a computer code. Technometrics 1979;21(2):239-245",
    "sensitivity": "Marino S, Hogue IB, Ray CJ, Kirschner DE. A methodology for performing global uncertainty and "
                   "sensitivity analysis in systems biology. J Theor Biol 2008;254(1):178-196 (partial rank "
                   "correlation with Latin-hypercube sampling)",
    "model": "virtual_test.py (log.md section 12), with the junction delay and launch of the coupling test (section 14)",
    "first_branches": "Alvarez-Barrientos et al. 2025 (above), Table 1: each tree's initial bundle 30-100 mm and two "
                      "fascicles 2-50 mm at -pi/4 to 3pi/4 rad, fitted to the ECG; the networks: make_purkinje.py "
                      "(Sahli Costabal et al. 2016, the SimVascular Purkinje plugin's code)",
    "growth_order": "github.com/fsahli/fractal-tree, FractalTree.py (commit 62ede04, line 70): "
                    "shuffle(branches_to_grow), in place every generation; the plugin (2022-07-20): "
                    "shuffle(list(branches_to_grow)), a copy (log.md section 21.2)",
    "mann_whitney": "Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger "
                    "than the other. Ann Math Stat 1947;18(1):50-60",
    "robust_design": "Beyer HG, Sendhoff B. Robust optimization - a comprehensive survey. Comput Methods Appl Mech Eng "
                     "2007;196(33-34):3190-3218 (a design chosen by its performance over the uncontrolled variation)",
    "stochastic_split": "Marrel A, Iooss B, Da Veiga S, Ribatet M. Global sensitivity analysis of stochastic computer "
                        "models with joint metamodels. Stat Comput 2012;22:833-847; Hart JL, Alexanderian A, Gremaud "
                        "PA. Efficient computation of Sobol' indices for stochastic models. SIAM J Sci Comput 2017, "
                        "doi:10.1137/16M106193X (the variance of a code with intrinsic randomness split by the law of "
                        "total variance)",
    "variance_components": "Searle SR, Casella G, McCulloch CE. Variance Components. Wiley, 1992 (one-way random-effects "
                           "model)",
    "bootstrap": "Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman & Hall, 1993 (percentile intervals)",
    "directional": "Mardia KV, Jupp PE. Directional Statistics. Wiley, 2000 (an angle as its unit vector)",
}
ORDER_RULE = dict(qrs_ms=5.0, axis_deg=15.0)     # part order: the decision rule (docstring, step 12)
ROBUST = dict(boot=2000, boot_seed=2027)          # part robust: bootstrap resamples of the cases, and their seed

say, check = vt.say, vt.check
STATE = {}


# ------------------------------------------------------------------------------------------------ the fast virtual ECG
class FastECG:
    """phi_e(t) = sum_n W[e, n] Vm_n(t - dAT_n), each Vm_n linear between the frames (as virtual_test.Frames.ecg).
    Exactly: phi_e(t) = W V(0) + sum over the knots (frame time T_j + dAT_n) of W[e, n] * (slope change of node n at
    T_j) * max(0, t - T_j - dAT_n). With per-bin sums A = sum c and B = sum c * tau over the knots tau of each 0.1 ms
    bin (tau <= grid time), phi(t_m) = W V(0) + t_m cumsum(A)_m - cumsum(B)_m."""

    def __init__(self, fr, W, h=0.1):
        Tf = fr.T.astype(np.float64)
        V = fr.V
        s = (V[1:].astype(np.float64) - V[:-1].astype(np.float64)) / np.diff(Tf)[:, None]
        self.d = np.concatenate([s[:1], s[1:] - s[:-1], -s[-1:]], 0)       # slope change at each frame time
        del s
        self.T = Tf
        self.W = W[list(USED_ELECTRODES)].astype(np.float64)
        self.n_el = W.shape[0]
        self.base = self.W @ V[0].astype(np.float64)
        self.h = h
        self.M = int(round(Tf[-1] / h)) + 1
        self.grid = np.arange(self.M) * h

    def potentials(self, dAT):
        M, h = self.M, self.h
        ne = len(self.W)
        A = np.zeros((ne, M + 1))
        B = np.zeros((ne, M + 1))
        for j, Tj in enumerate(self.T):
            tau = Tj + dAT
            b = np.clip(np.ceil(tau / h - 1e-9).astype(np.int64), 0, M)     # knots after the grid's end: bin M
            c = self.W * self.d[j]
            for e in range(ne):
                A[e] += np.bincount(b, weights=c[e], minlength=M + 1)
                B[e] += np.bincount(b, weights=c[e] * tau, minlength=M + 1)
        ph = self.base[:, None] + self.grid[None, :] * np.cumsum(A[:, :M], 1) - np.cumsum(B[:, :M], 1)
        out = np.zeros((M, self.n_el))
        out[:, list(USED_ELECTRODES)] = ph.T
        return out

    def leads(self, dAT, t_file):
        """12 leads on t_file, sampled as virtual_test.virtual_ecg samples (0.1 ms to 200 ms, 1 ms after, linear)."""
        t1 = np.round(np.arange(0.0, 200.0 + 1e-9, 0.1), 6)
        t2 = np.arange(201.0, t_file[-1] + 1e-9, 1.0)
        te = np.r_[t1, t2]
        if te[-1] < t_file[-1]:
            te = np.r_[te, t_file[-1]]
        ph = self.potentials(np.asarray(dAT, dtype=np.float64))
        X = vt.to_leads(ph[np.clip(np.round(te / self.h).astype(np.int64), 0, self.M - 1)])
        return np.stack([np.interp(t_file, te, X[:, j]) for j in range(12)], 1)


# ---------------------------------------------------------------------------------------------------------- scoring
def ang(u, v):
    d = abs(u - v) % 360.0
    return min(d, 360.0 - d)


def distance(s):
    """Distance to normal: 0 for a criterion that is met, else how far it misses (units in the docstring)."""
    r = s["rules"]
    if r.get("qrs_off") is None:
        return None
    p = {"qrs": max(0.0, 60.0 - r["qrs_ms"], r["qrs_ms"] - 100.0) / 10.0}
    a = r["axis"]
    p["axis"] = 0.0 if -30.0 <= a <= 90.0 else min(ang(a, -30.0), ang(a, 90.0)) / 30.0
    rs1 = r["rs"]["V1"]
    p["v1"] = 0.0 if rs1 < 1.0 else max(float(np.log2(rs1)), 0.01)
    i = ["V1", "V2", "V3", "V4", "V5", "V6", "none"].index(r["transition"]) + 1
    p["trans"] = float(max(0, 3 - i, i - 4))
    q6 = r["v6_qR"]
    p["q6"] = 0.0 if q6 < 0.25 else max((q6 - 0.25) / 0.25, 0.01)
    p["t"] = float(9 - (r.get("t_checks") or 0))
    fw = s["first"]
    n = int("r" not in (fw["V1"]["wave"], fw["V2"]["wave"]))
    n += sum(fw[k]["wave"] != "r" for k in ("V2", "V3"))
    n += sum(1 for k, v in fw.items() if k not in vt.NOT_JUDGED and v["qR"] is not None and v["qR"] >= 0.25)
    n += sum(fw[k]["wave"] in ("Q", "QS") for k in ("V4", "V5", "V6"))
    p["start"] = float(n)
    for k, v in p.items():                    # 0 exactly when the criterion is met (the scoring's own verdict)
        if (v == 0.0) != bool(s["crit"][k]):
            raise RuntimeError(f"distance and criterion disagree for {k}: {v} against {s['crit'][k]}")
    return p


def starts_of(x):
    cv, ls, la, lp, rs, rm = (float(v) for v in x)
    first = min(ls, la, lp)
    return cv, dict(LV_sept=ls, LV_ant=la, LV_post=lp, RV_sept=first + rs, RV_mod=first + rm)


def region_stats(a):
    rg = STATE["regions"]
    return dict(last=float(np.max(a)), p95=float(np.percentile(a, 95)), lv_last=float(np.max(a[rg["lv"]])),
                rv_last=float(np.max(a[~rg["lv"]])), rv_septal_face_median=float(np.median(a[rg["rvf"]])))


def evaluate_core(x, net, keep=False):
    """One case on one network: x = speed and start-time parameters (the first six of PARAMS_B)."""
    S = STATE
    cv, start = starts_of(x[:6])
    a_net, _, alone = vt.network_activation(S["mu"], net, S["vf"], S["vt"], cv, S["pmj"], start, S["launch"])
    X = S["fe"].leads(a_net - S["a_base"], S["t_file"])
    s = vt.score(S["t_file"], X, min(start.values()))
    p = distance(s)
    out = dict(x=[float(v) for v in x], cv=cv, start=start, met=int(s.get("met", 0)),
               distance=None if p is None else float(sum(p.values())), parts=p, rules=s["rules"], first=s["first"],
               why=s["why"], crit=s["crit"], activation=region_stats(a_net), network_last=float(np.max(alone)))
    if keep:
        out.update(X=X, a_net=a_net)
    return out


def evaluate(x, keep=False):
    """Part (a): the network of --networks/seedNN."""
    return evaluate_core(x, STATE["net"], keep)


def quantize_b(X):
    """Part (b) values on their grid (DECIMALS_B), through their decimal text, as make_purkinje.py will read them."""
    return np.array([[float(f"{v:.{DECIMALS_B[p]}f}") for v, p in zip(row, PARAMS_B)] for row in np.atleast_2d(X)])


def grow_b(x, outd, extras=False, seed=None, shuffle=False):
    """Part (b): grow the network of case x into outd with make_purkinje.py's code; (summary, failed checks).
    seed: default --seed; shuffle: the authors' growth order (make_purkinje.py --shuffle; part order)."""
    S = STATE
    lengths = dict(zip(SITES, (float(v) for v in x[6:11])))
    angles = dict(zip(SITES, (float(v) for v in x[11:16])))
    first = S["mpk"].first_branches(S["mpa"], lengths, angles)
    S["mpa"].shuffle = bool(shuffle)
    with contextlib.redirect_stdout(io.StringIO()):
        r = S["mpk"].build_seed(S["cx"], S["seed"] if seed is None else seed, outd, first, extras=extras)
    return r["summary"], list(r["failed"])


def load_b(outd):
    S = STATE
    net = vt.load_network(outd, S["net_dom"], S["stim_start"], S["face_xyz"], S["face_node"], S["site_xyz"])
    bad = []
    if net["jdist"].max() > 1e-6 or len(np.unique(net["jn"])) != len(net["jn"]):
        bad.append("junctions not each on its own face node")
    miss = [s for s in SITES if net["root"].get(s) is None or not net["stim"].get(s)]
    if miss:
        bad.append("roots missing: " + ", ".join(miss))
    return net, bad


def first_grown(net):
    """Each tree's first branch as grown, mm: the path from the root to its first branch point (or tip). The plugin
    grows a branch of length l in int(l / step) - 1 steps of l / int(l / step), projected on the sheet, and stops it
    early where it leaves the sheet or comes within l / 5 of another branch (Branch3D.Branch), so it can be shorter
    than asked."""
    adj = [[] for _ in range(len(net["X"]))]
    for e, (p, q) in enumerate(net["E"]):
        adj[p].append((q, e))
        adj[q].append((p, e))
    out = {}
    for s in SITES:
        cur, prev, L = net["root"][s], -1, 0.0
        while True:
            nxt = [(v, e) for v, e in adj[cur] if v != prev]
            if len(nxt) != 1:
                break
            v, e = nxt[0]
            L += float(net["elen"][e])
            prev, cur = cur, v
        out[s] = L
    return out


def network_stats(sm, net):
    return dict(nodes=int(sm["nodes"]), junctions=int(sm["junctions"]), cable_mm=float(sm["cable_mm"]["network"]),
                first_grown_mm=first_grown(net),
                per_site={s: dict(junctions=int(v["junctions"]), cable_mm=float(v["cable_mm"]),
                                  path_max_mm=float(v["path_max_mm"])) for s, v in sm["per_site"].items()},
                coverage_p95_mm={vn: float(sm["coverage_mm"][vn]["all"]["p95"]) for vn in ("LV", "RV")},
                md5={k: v for k, v in sm["files_md5"].items()
                     if k in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")})


def invalid(x, why):
    cv, start = starts_of(x[:6])
    return dict(x=[float(v) for v in x], cv=cv, start=start, met=0, distance=None, parts=None, rules={}, first={},
                why=[], crit={}, activation=None, network_last=None, invalid=why)


def evaluate_b(x, keep=False):
    """Part (b): a network grown for this case (first branches), then the same model as part (a). A network that
    fails one of make_purkinje.py's checks, or cannot be read, drops the case (invalid)."""
    S = STATE
    x = [float(v) for v in x]
    tmp = tempfile.mkdtemp(prefix="case_", dir=S["tmp"])
    try:
        try:
            sm, failed = grow_b(x, tmp)
            if failed:
                return invalid(x, "make_purkinje.py checks failed: " + ", ".join(failed))
            net, bad = load_b(tmp)
        except SystemExit as e:                 # make_purkinje.py and virtual_test.py stop with sys.exit
            return invalid(x, f"network: {e}")
        if bad:
            return invalid(x, "; ".join(bad))
        out = evaluate_core(x, net, keep)
        out["network"] = network_stats(sm, net)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def crit_key(c):
    """Criteria met, then the distance to normal."""
    return (-c["met"], c["distance"] if c["distance"] is not None else 1e9)


def rank_key(c):
    """The search's ranking: crit_key; part (b) with --rank complete: cases with every tree grown first."""
    if STATE.get("rank_complete"):
        return (bool(c.get("invalid")) or c["distance"] is None or bool(starved(c)),) + crit_key(c)
    return crit_key(c)


def mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1024 ** 2
    except (OSError, ValueError, IndexError):
        pass
    return None


def lhs(n, lo, hi, seed):
    return lo + qmc.LatinHypercube(d=len(lo), seed=seed).random(n) * (hi - lo)


def prcc(P, y):
    """Partial rank correlation of each column of P with y, and its two-sided p value (Marino et al. 2008); none
    (nan) for a result that does not vary."""
    n, k = P.shape
    df = n - 2 - (k - 1)
    if np.ptp(y) == 0 or df < 1:                  # a constant result, or fewer cases than parameters + 2
        return [(float("nan"), float("nan"))] * k
    R = np.column_stack([rankdata(P[:, j]) for j in range(k)])
    ry = rankdata(y)
    out = []
    for j in range(k):
        Z = np.column_stack([np.ones(n), np.delete(R, j, 1)])
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        if ey.std() == 0 or ex.std() == 0:
            out.append((float("nan"), float("nan")))
            continue
        r = float(np.corrcoef(ex, ey)[0, 1])
        tt = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
        out.append((r, float(2.0 * student_t.sf(abs(tt), df))))
    return out


def starved(c):
    """Part (b): the trees of case c with less than GROWN_MM of cable (stopped early), {site: cable mm}."""
    per = c.get("network", {}).get("per_site", {})
    return {s: v["cable_mm"] for s, v in per.items() if v["cable_mm"] < GROWN_MM}


def line(c):
    st = c["start"]
    r = c["rules"]
    head = (f"{c['cv']:.2f} m/s; LV_sept {st['LV_sept']:4.1f}, LV_ant {st['LV_ant']:4.1f}, LV_post {st['LV_post']:4.1f}, "
            f"RV_sept {st['RV_sept']:4.1f}, RV_mod {st['RV_mod']:4.1f} ms")
    if len(c["x"]) > 6:
        head += "; first branches " + ", ".join(f"{s} {c['x'][6 + i]:.1f} mm {c['x'][11 + i]:+.1f} deg"
                                                for i, s in enumerate(SITES))
    if c.get("invalid"):
        return head + f" | dropped: {c['invalid']}"
    if r.get("qrs_off") is None:
        return head + " | QRS end not found"
    sv = starved(c)
    tail = (f" | trees under {GROWN_MM:g} mm of cable: " + ", ".join(f"{s} {v:.0f} mm" for s, v in sv.items())
            if sv else "")
    return (head + f" | {vt.summary(dict(rules=r, first=c['first'], why=c['why'], met=c['met']))} | distance "
            f"{c['distance']:.2f}" + tail)


# ---------------------------------------------------------------------------------------------- part (b) helpers
def setup_b(a, info, par, xml_path, mesh_path):
    """Part (b): make_purkinje.py's code (imported) and its set-up, with the settings of --networks/parameters.json;
    the inputs, the plugin's files and the growth sheets must match those of --networks (md5)."""
    say("  part (b): make_purkinje.py's set-up for growing a network per case")
    spec = importlib.util.spec_from_file_location("make_purkinje", a.make_purkinje)
    mpk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpk)
    for name in ("prepare", "build_seed", "first_branches", "parser"):
        if not hasattr(mpk, name):
            sys.exit(f"{a.make_purkinje} has no {name}(): part (b) needs make_purkinje.py of 23 Nov 2026 or later")
    if a.part == "order" and not hasattr(mpk.parser().parse_args([]), "shuffle"):
        sys.exit(f"{a.make_purkinje} has no --shuffle: part order needs make_purkinje.py of 4 Dec 2026 or later")
    info["inputs"]["make_purkinje.py"] = dict(path=a.make_purkinje, md5=vt.md5(a.make_purkinje))
    st = par["settings"]
    args = ["--diag", a.diag, "--mesh", mesh_path, "--xml", xml_path, "--sites", a.sites, "--plugin", a.plugin,
            "--out", os.path.join(a.out, "sheets"), "--z-range", repr(float(st["z_range"][0])),
            repr(float(st["z_range"][1])), "--fill-holes", repr(float(st["fill_holes_max_mm2"])),
            "--branch-length", repr(float(st["branch_length_mm"])), "--branch-angle", repr(float(st["branch_angle_rad"])),
            "--repulsion", repr(float(st["repulsion"])), "--step", repr(float(st["step_mm"])),
            "--generations", str(int(st["generations"])), "--element", repr(float(st["element_mm"])),
            "--cv", repr(float(st["cv_report_m_per_s"])), "--network-domain", str(int(par["domains"]["network"])),
            "--first-stim-domain", str(min(int(k) for k in par["domains"]["stimulus"])),
            "--root-elements", str(int(st["root_elements"]))]
    mpa = mpk.parser().parse_args(args)
    mpa.first_length_mm, mpa.first_angle_deg = {}, {}
    os.makedirs(mpa.out, exist_ok=True)
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        cx = mpk.prepare(mpa)
    ok = check("make_purkinje.py set-up", not mpk.FAILED, f"sheets and tops built in {time.time() - t0:.0f} s"
               + ("" if not mpk.FAILED else "; failed: " + ", ".join(mpk.FAILED)))
    same_in = {k: par["inputs"][k]["md5"] == vt.md5(p) for k, p in (("diag", a.diag), ("mesh", mesh_path),
                                                                    ("xml", xml_path), ("sites", a.sites))}
    shared = {f: vt.md5(os.path.join(mpa.out, f)) for f in ("growth_lv.vtp", "growth_rv.vtp", "endo_face.vtp")}
    same_sh = {f: par["shared_files_md5"][f] == shared[f] for f in shared}
    same_pl = par["plugin"]["md5"] == cx.pmd5
    ok &= check("sheets", all(same_in.values()) and all(same_sh.values()) and same_pl,
                f"inputs, plugin files and growth sheets as in {a.networks}/parameters.json: inputs "
                f"{all(same_in.values())}, plugin {same_pl}, sheets {all(same_sh.values())}")
    tmp = os.path.join(a.out, "tmp_networks")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    STATE.update(mpk=mpk, mpa=mpa, cx=cx, tmp=tmp)
    info["checks"]["sheets"] = dict(inputs=same_in, sheets=same_sh, plugin=same_pl, passed=bool(ok))
    info["settings"]["growth"] = dict(branch_length_mm=mpa.branch_length, branch_angle_rad=mpa.branch_angle,
                                      repulsion=mpa.repulsion, step_mm=mpa.step, generations=mpa.generations,
                                      element_mm=mpa.element, z_range=list(mpa.z_range), root_elements=mpa.root_elements,
                                      fill_holes_mm2=mpa.fill_holes, seed=a.seed, plugin=a.plugin)
    return ok


def check_g(a, info, pool, refs):
    """Part (b), check G: with the first branches at 8 mm and 0 deg the grown network is --networks/seedNN (md5),
    at part (a)'s best speed and start times (from --search-a; else R28's timing at 2 m/s): the reference case."""
    say("\n  part (b): check G and the reference case")
    J = json.load(open(a.search_a)) if os.path.exists(a.search_a) else None
    if J and J.get("result", {}).get("best"):
        x6, src_txt = list(J["result"]["best"]["x"][:6]), f"part (a)'s best ({a.search_a})"
    else:
        J, x6, src_txt = None, list(refs[0]["x"][:6]), "R28's timing at 2 m/s (no part (a) result found)"
    L0 = STATE["mpa"].branch_length
    x = x6 + [L0] * len(SITES) + [0.0] * len(SITES)
    c = pool.apply(evaluate_b, (x, True)) if pool else evaluate_b(x, True)
    gdir = os.path.join(a.check_g_networks or a.networks, f"seed{a.seed:02d}")
    want = {f: vt.md5(os.path.join(gdir, f)) for f in ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")}
    got = c.get("network", {}).get("md5")
    same_res = False
    if not c.get("invalid"):                    # the same case on gdir's network, read from its files as in part (a)
        gnet, _ = load_b(gdir)
        cg = evaluate_core(x, gnet, keep=True)
        same_res = bool(np.array_equal(c["X"], cg["X"]) and np.array_equal(c["a_net"], cg["a_net"])
                        and c["met"] == cg["met"] and c["distance"] == cg["distance"])
    okG = check("G", not c.get("invalid") and got == want and same_res,
                f"first branches {L0:g} mm and 0 deg grow {gdir} file for file (md5 of "
                + ", ".join(want) + f"): {got == want}; the same leads and activation as that network read from its "
                f"files: {same_res}" + (f"; dropped: {c['invalid']}" if c.get("invalid") else ""))
    same_a = None
    if not c.get("invalid"):
        say(f"  reference, {src_txt}: {line(c)}")
        if J:
            b = J["result"]["best"]
            same_a = bool(c["met"] == b["met"] and abs(c["distance"] - b["distance"]) < 1e-6)
            say(f"  the same result as part (a)'s best: {same_a} (part (a): {b['met']}/7, distance {b['distance']:.3f})"
                + ("" if same_a or a.check_g_networks else "; part (a) was run on another network or set-up"))
    info["checks"]["G"] = dict(md5=got, expected=want, same_result=same_res, passed=bool(okG), reference=src_txt,
                               same_as_part_a=same_a)
    return c, okG


def best_b(a, info, best, sub="best_network", label="H", what="the best case", case_out="Purkinje/case01_b"):
    """Part (b), check H: a case regrown here (all of make_purkinje.py's files, in sub/seedNN) gives the same network
    files and the same result; and the make_purkinje.py command that writes it for a run."""
    shutil.rmtree(STATE["tmp"], ignore_errors=True)
    outd = os.path.join(a.out, sub, f"seed{a.seed:02d}")
    shutil.rmtree(outd, ignore_errors=True)
    sm, failed = grow_b(best["x"], outd, extras=True)
    net, bad = load_b(outd)
    bx = evaluate_core(best["x"], net, keep=True)
    bx["network"] = network_stats(sm, net)
    same_files = bx["network"]["md5"] == best["network"]["md5"]
    same_res = (bx["met"] == best["met"] and abs(bx["distance"] - best["distance"]) < 1e-9
                and bx["rules"]["qrs_ms"] == best["rules"]["qrs_ms"])
    okH = check(label, not failed and not bad and same_files and same_res,
                f"{what} regrown in {outd}: make_purkinje.py's checks {'passed' if not failed else failed}; "
                f"the same network files: {same_files}; the same result: {same_res}")
    x = best["x"]
    cmd = (f"python3 Purkinje/scripts/make_purkinje.py --seeds {a.seed} --out {case_out} --first-length "
           + " ".join(f"{s}={x[6 + i]:.1f}" for i, s in enumerate(SITES)) + " --first-angle "
           + " ".join(f"{s}={x[11 + i]:.1f}" for i, s in enumerate(SITES)))
    nw = bx["network"]
    say(f"  its network: {nw['nodes']:,} nodes, {nw['junctions']} junctions, cable {nw['cable_mm']:.0f} mm; per tree "
        + ", ".join(f"{s} {v['junctions']} junctions, {v['cable_mm']:.0f} mm" for s, v in nw["per_site"].items())
        + f"; coverage 95% LV {nw['coverage_p95_mm']['LV']:.1f} mm, RV {nw['coverage_p95_mm']['RV']:.1f} mm")
    say("  its first branches as grown (asked): " + ", ".join(f"{s} {nw['first_grown_mm'][s]:.1f} mm ({x[6 + i]:.1f})"
                                                            for i, s in enumerate(SITES)))
    info["checks"][label] = dict(case=what, folder=outd, same_files=bool(same_files), same_result=bool(same_res),
                                 passed=bool(okH))
    return bx, okH, cmd



# ------------------------------------------------------------------------------------- part order (growth order)
def evaluate_order(task):
    """Part order: one seed's network for the case, grown in one order into its folder (kept), then part (b)'s model."""
    x, seed, shuffled, outd = task
    x = [float(v) for v in x]
    shutil.rmtree(outd, ignore_errors=True)
    try:
        sm, failed = grow_b(x, outd, extras=True, seed=seed, shuffle=shuffled)
        if failed:
            c = invalid(x, "make_purkinje.py checks failed: " + ", ".join(failed))
        else:
            net, bad = load_b(outd)
            if bad:
                c = invalid(x, "; ".join(bad))
            else:
                c = evaluate_core(x, net, keep=True)
                del c["a_net"]
                c["network"] = network_stats(sm, net)
    except SystemExit as e:                     # make_purkinje.py and virtual_test.py stop with sys.exit
        c = invalid(x, f"network: {e}")
    c.update(seed=int(seed), order="shuffled" if shuffled else "fixed", folder=outd)
    return c


def wrap180(d):
    return (np.asarray(d, dtype=np.float64) + 180.0) % 360.0 - 180.0


def axis_median(values):
    """Median of angles (deg), taken about their circular mean, so that -179 and +179 deg lie 2 deg apart."""
    v = np.radians(np.asarray(values, dtype=np.float64))
    c = np.degrees(np.arctan2(np.sin(v).mean(), np.cos(v).mean()))
    return float(wrap180(c + np.median(wrap180(np.degrees(v) - c))))


def order_test(a, info, pool, t_start, t_file, X_r28):
    """Part order: the growth-order test (docstring, steps 11 and 12)."""
    J = json.load(open(a.order_case))
    best = J["result"]["best"]
    x = [float(v) for v in best["x"]]
    if len(x) != len(PARAMS_B):
        sys.exit(f"{a.order_case}: its best case has {len(x)} values, not part (b)'s {len(PARAMS_B)}")
    seeds = STATE["mpk"].parse_seeds(a.order_seeds)
    if a.seed not in seeds:
        sys.exit(f"--order-seeds must include --seed ({a.seed}) for check O")
    info["inputs"]["order_case"] = dict(path=a.order_case, md5=vt.md5(a.order_case))
    cv, start = starts_of(x[:6])
    say(f"\n4. Growth-order test: the best case of {a.order_case} ({best['met']}/7 there), seeds "
        f"{', '.join(map(str, seeds))}, each grown in the plugin's fixed order and shuffled (the authors' order)")
    say(f"  {cv:.2f} m/s; " + ", ".join(f"{s_} {start[s_]:.1f}" for s_ in SITES) + " ms; first branches "
        + ", ".join(f"{s_} {x[6 + i]:.1f} mm {x[11 + i]:+.1f} deg" for i, s_ in enumerate(SITES)))
    tasks = [(x, sd, sh, os.path.join(a.out, "networks", "shuffled" if sh else "fixed", f"seed{sd:02d}"))
             for sh in (False, True) for sd in seeds]
    t_s = time.time()
    it = pool.imap(evaluate_order, tasks, chunksize=1) if pool else map(evaluate_order, tasks)
    res = []
    for c in it:
        res.append(c)
        nw = c.get("network")
        say(f"  {c['order']:8s} seed {c['seed']:2d}: "
            + (f"dropped: {c['invalid']}" if c.get("invalid") else
               f"{vt.summary(dict(rules=c['rules'], first=c['first'], why=c['why'], met=c['met']))} | cable "
               f"{nw['cable_mm']:.0f} mm, {nw['junctions']} junctions"
               + (f"; trees under {GROWN_MM:g} mm: " + ", ".join(f"{s_} {v:.0f}" for s_, v in starved(c).items())
                  if starved(c) else "")))
    if pool:
        pool.close()
        pool.join()
    say(f"  {len(res)} networks in {time.time() - t_s:.0f} s")
    res.sort(key=lambda c: (c["order"] != "fixed", c["seed"]))

    # ---- checks O and P
    need = ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")
    c1 = next(c for c in res if c["order"] == "fixed" and c["seed"] == a.seed)
    want = {f: vt.md5(os.path.join(a.order_network, f)) for f in need}
    got = c1.get("network", {}).get("md5")
    npz = os.path.join(os.path.dirname(a.order_case),
                       os.path.basename(a.order_case).replace(".json", "_best_ecg.npz"))
    X_case, rel = None, None
    if os.path.exists(npz) and not c1.get("invalid"):
        Z = np.load(npz)
        X_case = np.asarray(Z["best"], dtype=np.float64)
        if X_case.shape == c1["X"].shape:
            rel = float(max(np.abs(c1["X"][:, i] - X_case[:, i]).max() / np.ptp(X_case[:, i]) for i in range(12)))
    okO = check("O", not c1.get("invalid") and got == want and (rel is None or rel <= 1e-9),
                f"the fixed order with seed {a.seed} gives {a.order_network} file for file (md5 of "
                + ", ".join(need) + f"): {got == want}; its leads against {npz}: "
                + ("not compared (file missing)" if rel is None else f"largest difference {rel:.1e} of a lead's range"))
    info["checks"]["O"] = dict(md5=got, expected=want, leads_relative_difference=rel, passed=bool(okO))
    same = [sd for sd in seeds
            if all(not c.get("invalid") for c in res if c["seed"] == sd)
            and len({c["network"]["md5"]["purkinje.vtu"] for c in res if c["seed"] == sd}) == 1]
    okP = check("P", not same, "every shuffled network differs from its fixed one (purkinje.vtu md5)"
                + ("" if not same else "; the same for seeds " + ", ".join(map(str, same))))
    info["checks"]["P"] = dict(same_seeds=same, passed=bool(okP))

    # ---- comparison
    say("\n5. Fixed order against shuffled (median, range in brackets)")
    keys = [("criteria met", lambda c: c["met"]), ("QRS (ms)", lambda c: c["rules"]["qrs_ms"]),
            ("axis (deg)", lambda c: c["rules"]["axis"]), ("R/S V1", lambda c: c["rules"]["rs"]["V1"]),
            ("V6 q/R", lambda c: c["rules"]["v6_qR"]), ("T checks", lambda c: c["rules"].get("t_checks") or 0),
            ("QT (ms)", lambda c: c["rules"].get("qt_ms") or np.nan),
            ("activation last (ms)", lambda c: c["activation"]["last"]),
            ("RV septal face median (ms)", lambda c: c["activation"]["rv_septal_face_median"]),
            ("cable (mm)", lambda c: c["network"]["cable_mm"]), ("junctions", lambda c: c["network"]["junctions"]),
            ("trees under 100 mm", lambda c: len(starved(c)))]
    keys += [(f"{s_} cable (mm)", (lambda s_: lambda c: c["network"]["per_site"][s_]["cable_mm"])(s_)) for s_ in SITES]
    groups = {o: [c for c in res if c["order"] == o and not c.get("invalid") and c["rules"].get("qrs_off") is not None]
              for o in ("fixed", "shuffled")}
    comp = {}
    for name, f in keys:
        vals = {o: np.array([f(c) for c in g], dtype=np.float64) for o, g in groups.items()}
        med = {o: (axis_median(v) if name.startswith("axis") else float(np.nanmedian(v))) if len(v) else np.nan
               for o, v in vals.items()}
        p = None
        if all(len(v) >= 3 for v in vals.values()):
            if name.startswith("axis"):
                ctr = axis_median(np.r_[vals["fixed"], vals["shuffled"]])
                u0, u1 = wrap180(vals["fixed"] - ctr), wrap180(vals["shuffled"] - ctr)
            else:
                u0, u1 = vals["fixed"], vals["shuffled"]
            if np.ptp(np.r_[u0, u1]) > 0:
                p = float(mannwhitneyu(u0, u1, alternative="two-sided").pvalue)
        comp[name] = dict(fixed=vals["fixed"].tolist(), shuffled=vals["shuffled"].tolist(), median=med, p=p)
        fm = (lambda v: f"{v:.0f}") if name.startswith(("axis", "cable", "junctions")) or "cable" in name else \
             (lambda v: f"{v:.1f}") if "(ms)" in name else (lambda v: f"{v:.2f}") if name in ("R/S V1", "V6 q/R") else \
             (lambda v: f"{v:g}")
        txt = {o: (f"{fm(med[o])} ({fm(np.nanmin(v))} to {fm(np.nanmax(v))})" if len(v) else "-")
               for o, v in vals.items()}
        say(f"  {name:28s} fixed {txt['fixed']:24s} shuffled {txt['shuffled']:24s}"
            + ("" if p is None else f" Mann-Whitney p {p:.2f}"))
    for o, g in groups.items():
        cnt = np.bincount([c["met"] for c in g], minlength=8)
        fails = {d: sum(not c["crit"].get(k, False) for c in g) for k, d in vt.CRITERIA}
        say(f"  {o}: criteria met " + ", ".join(f"{k}/7: {cnt[k]}" for k in range(7, -1, -1) if cnt[k])
            + "; failing " + "; ".join(f"{d} {n}" for d, n in fails.items() if n))
    nd = {o: sum(1 for c in res if c["order"] == o and c.get("invalid")) for o in ("fixed", "shuffled")}
    if any(nd.values()):
        say(f"  dropped (network checks): fixed {nd['fixed']}, shuffled {nd['shuffled']}")

    # ---- decision (docstring, step 12)
    m = comp["criteria met"]["median"]
    dq = comp["QRS (ms)"]["median"]["shuffled"] - comp["QRS (ms)"]["median"]["fixed"]
    da = ang(comp["axis (deg)"]["median"]["shuffled"], comp["axis (deg)"]["median"]["fixed"])
    parts = dict(criteria_met=bool(m["fixed"] != m["shuffled"]), qrs=bool(abs(dq) > ORDER_RULE["qrs_ms"]),
                 axis=bool(da > ORDER_RULE["axis_deg"]))
    valid_all = all(len(g) == len(seeds) for g in groups.values())
    material = any(parts.values())
    say(f"\n6. Decision: median criteria met {m['fixed']:g} (fixed) and {m['shuffled']:g} (shuffled): "
        f"{'differ' if parts['criteria_met'] else 'the same'}; median QRS {dq:+.1f} ms (limit "
        f"{ORDER_RULE['qrs_ms']:g}); median axis {da:.0f} deg apart (limit {ORDER_RULE['axis_deg']:g})")
    if not (okO and okP):
        verdict = "no verdict: check O or P failed"
    elif not valid_all:
        verdict = (f"{'MATERIAL' if material else 'not material'}, but with networks dropped (fixed {nd['fixed']}, "
                   f"shuffled {nd['shuffled']}): read the table before deciding")
    elif material:
        verdict = ("MATERIAL: the growth order changes the result. Part (b) is to be rerun with the networks grown "
                   "in the authors' order (log.md section 22).")
    else:
        verdict = ("not material: the growth order does not change the result beyond the limits; the plugin's fixed "
                   "order stays (log.md section 22).")
    say(f"  {verdict}")
    info["result"] = dict(case=dict(x=x, cv=cv, start=start, met_there=best["met"]), seeds=seeds,
                          networks=[{k: v for k, v in c.items() if k != "X"} for c in res], comparison=comp,
                          decision=dict(rule=ORDER_RULE, parts=parts, qrs_median_difference_ms=dq,
                                        axis_median_difference_deg=da, material=bool(material), verdict=verdict))

    # ---- files
    hdr = (["order", "seed", "dropped", "criteria met", "criteria failed", "QRS (ms)", "axis (deg)", "R/S V1",
            "transition", "V6 q/R", "T checks", "QT (ms)", "QRS start", "distance", "last activation (ms)",
            "RV septal face median (ms)", "network last (ms)", "junctions", "cable (mm)", "trees under 100 mm"]
           + [f"{s_} cable (mm)" for s_ in SITES] + [f"{s_} junctions" for s_ in SITES]
           + [f"{s_} first branch grown (mm)" for s_ in SITES] + ["purkinje.vtu md5", "folder"])
    with open(os.path.join(a.out, "order_test_cases.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for c in res:
            if c.get("invalid"):
                w.writerow([c["order"], c["seed"], c["invalid"]] + [""] * (len(hdr) - 4) + [c["folder"]])
                continue
            r, nw = c["rules"], c["network"]
            w.writerow([c["order"], c["seed"], "", c["met"], "; ".join(d for k, d in vt.CRITERIA if not c["crit"][k]),
                        round(r["qrs_ms"], 1), round(r["axis"], 1), round(r["rs"]["V1"], 3), r["transition"],
                        round(r["v6_qR"], 3), r.get("t_checks"),
                        None if r.get("qt_ms") is None else round(r["qt_ms"], 1),
                        "normal" if not c["why"] else "; ".join(c["why"]), round(c["distance"], 6),
                        round(c["activation"]["last"], 1), round(c["activation"]["rv_septal_face_median"], 1),
                        round(c["network_last"], 1), nw["junctions"], round(nw["cable_mm"], 1),
                        "; ".join(f"{s_} {v:.0f}" for s_, v in starved(c).items())]
                       + [round(nw["per_site"][s_]["cable_mm"], 1) for s_ in SITES]
                       + [nw["per_site"][s_]["junctions"] for s_ in SITES]
                       + [round(nw["first_grown_mm"][s_], 1) for s_ in SITES]
                       + [nw["md5"]["purkinje.vtu"], c["folder"]])
    ok_cases = [c for c in res if not c.get("invalid")]
    np.savez_compressed(os.path.join(a.out, "order_test_ecg.npz"), t=t_file, leads=np.array(vt.LEADS),
                        labels=np.array([f"{c['order']}_seed{c['seed']:02d}" for c in ok_cases]),
                        X=np.array([c["X"] for c in ok_cases]),
                        case_stored=X_case if X_case is not None else np.zeros(0),
                        r28=X_r28)
    if not a.no_png:
        try:
            save_order_png(os.path.join(a.out, "order_test.png"), comp, x, verdict)
        except Exception as e:                  # a figure must not lose the results
            say(f"  (figure not written: {e})")
    shutil.rmtree(STATE["tmp"], ignore_errors=True)
    finish(a, info, t_start)


def save_order_png(path, comp, x, verdict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("QRS (ms)", "QRS (ms)"), ("axis (deg)", "axis (deg)"), ("R/S V1", "R/S in V1"),
              ("criteria met", "criteria met (of 7)"), ("cable (mm)", "cable (m)")]
    fig, axs = plt.subplots(1, len(panels), figsize=(17, 4.2))
    colors = dict(fixed="#6b6b6b", shuffled="#2a6fbb")
    for ax, (key, label) in zip(axs, panels):
        for j, o in enumerate(("fixed", "shuffled")):
            v = np.array(comp[key][o], dtype=np.float64) / (1000.0 if key == "cable (mm)" else 1.0)
            if not len(v):
                continue
            off = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.03
            ax.scatter(j + off, v, s=28, color=colors[o], zorder=3)
            med = comp[key]["median"][o] / (1000.0 if key == "cable (mm)" else 1.0)
            ax.plot([j - 0.25, j + 0.25], [med, med], color="#000000", lw=1.6, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["fixed order\n(plugin)", "shuffled\n(authors)"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        if key == "axis (deg)":
            for yv in (-30, 90):
                ax.axhline(yv, color="#c8c8c8", lw=0.8, ls="--", zorder=1)
        if key == "QRS (ms)":
            for yv in (60, 100):
                ax.axhline(yv, color="#c8c8c8", lw=0.8, ls="--", zorder=1)
        if key == "R/S V1":
            ax.axhline(1.0, color="#c8c8c8", lw=0.8, ls="--", zorder=1)
        if key == "criteria met":
            ax.set_yticks(range(0, 8))
            ax.set_ylim(-0.3, 7.3)
    st = ", ".join(f"{s_} {x[6 + i]:.1f} mm {x[11 + i]:+.1f} deg" for i, s_ in enumerate(SITES))
    fig.suptitle(f"Growth-order test: each seed grown in both orders (line: median; dashed: the criteria's limits)\n"
                 f"first branches {st}\n{verdict}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------- part robust (network randomness)
TRANSITIONS = ("V1", "V2", "V3", "V4", "V5", "V6", "none")
SPLIT_MEASURES = (                              # part robust, A1: the results split into set-up and seed
    ("QRS (ms)", lambda c: c["rules"]["qrs_ms"]),
    ("axis (deg)", lambda c: c["rules"]["axis"]),                       # as a unit vector (docstring, step 15)
    ("log2 R/S V1", lambda c: float(np.log2(max(c["rules"]["rs"]["V1"], 1e-6)))),
    ("transition (lead number)", lambda c: float(TRANSITIONS.index(c["rules"]["transition"]) + 1)),
    ("V6 q/R", lambda c: c["rules"]["v6_qR"]),
    ("T checks passed", lambda c: float(c["rules"].get("t_checks") or 0)),
    ("QT (ms)", lambda c: c["rules"].get("qt_ms")),
    ("criteria met", lambda c: float(c["met"])),
    ("distance to normal", lambda c: c["distance"]),
)


def evaluate_robust(task):
    """Part robust: one network of a case, task = (case number, x, seed, keep, pred): grown in a temporary folder,
    or in keep (kept, with make_purkinje.py's extra files), then part (b)'s model; with pred, its prediction is
    returned too (the 12 leads and the muscle's activation)."""
    i, x, seed, keep, pred = task
    x = [float(v) for v in x]
    if keep:
        shutil.rmtree(keep, ignore_errors=True)
    outd = keep or tempfile.mkdtemp(prefix="case_", dir=STATE["tmp"])
    try:
        try:
            sm, failed = grow_b(x, outd, extras=bool(keep), seed=seed)
            if failed:
                c = invalid(x, "make_purkinje.py checks failed: " + ", ".join(failed))
            else:
                net, bad = load_b(outd)
                if bad:
                    c = invalid(x, "; ".join(bad))
                else:
                    c = evaluate_core(x, net, keep=bool(pred))
                    c["network"] = network_stats(sm, net)
        except SystemExit as e:                 # make_purkinje.py and virtual_test.py stop with sys.exit
            c = invalid(x, f"network: {e}")
    finally:
        if not keep:
            shutil.rmtree(outd, ignore_errors=True)
    c.update(case=int(i), seed=int(seed), folder=keep)
    return c


def counted(c):
    """Part robust: a network counts with its criteria met if it was scored and every tree grew (at least GROWN_MM of
    cable); a network dropped by the network checks, without a QRS end, or with a tree stopped early counts 0."""
    return not c.get("invalid") and c.get("distance") is not None and not starved(c)


def case_summary(i, stage, x, nets):
    """Part robust: one case over its networks (one per seed)."""
    nets = sorted(nets, key=lambda c: c["seed"])
    mets = [int(c["met"]) if counted(c) else 0 for c in nets]
    dist = [float(c["distance"]) if counted(c) else np.inf for c in nets]
    return dict(case=int(i), stage=int(stage), x=[float(v) for v in x], seeds=[int(c["seed"]) for c in nets],
                mets=mets, median_met=float(np.median(mets)), median_distance=float(np.median(dist)), n=len(nets),
                n_counted=int(sum(counted(c) for c in nets)),
                n_dropped=int(sum(bool(c.get("invalid")) for c in nets)),
                n_unscored=int(sum(1 for c in nets if not c.get("invalid") and c.get("distance") is None)),
                n_short=int(sum(1 for c in nets if not c.get("invalid") and c.get("distance") is not None
                                and starved(c))),
                at_least_6=int(sum(m >= 6 for m in mets)))


def robust_key(s):
    """Part robust: the median criteria met over the seeds (higher first), then the median distance to normal."""
    return (-s["median_met"], s["median_distance"])


def robust_line(s):
    cv, start = starts_of(s["x"][:6])
    md = f"{s['median_distance']:.2f}" if np.isfinite(s["median_distance"]) else "-"
    zero = s["n"] - s["n_counted"]
    return (f"median {s['median_met']:g}/7 (seeds: {' '.join(map(str, s['mets']))}), median distance {md}, 6 or more in "
            f"{s['at_least_6']} of {s['n']}"
            + (f"; counted 0: {zero} (dropped {s['n_dropped']}, unscored {s['n_unscored']}, a tree under "
               f"{GROWN_MM:g} mm {s['n_short']})" if zero else "")
            + f" | {cv:.2f} m/s; " + ", ".join(f"{k} {start[k]:.1f}" for k in SITES) + " ms; first branches "
            + ", ".join(f"{k} {s['x'][6 + j]:.1f} mm {s['x'][11 + j]:+.1f} deg" for j, k in enumerate(SITES)))


def net_text(c):
    if c.get("invalid"):
        return f"dropped: {c['invalid']}"
    if c.get("distance") is None:
        return "QRS end not found"
    nw = c["network"]
    return (f"{vt.summary(dict(rules=c['rules'], first=c['first'], why=c['why'], met=c['met']))} | cable "
            f"{nw['cable_mm']:.0f} mm, {nw['junctions']} junctions"
            + (f"; trees under {GROWN_MM:g} mm: " + ", ".join(f"{k} {v:.0f}" for k, v in starved(c).items())
               if starved(c) else ""))


def split_components(Y):
    """One-way random-effects variance components (Searle et al. 1992) of Y, cases x seeds x d (d = 2 for the axis as
    a unit vector, Mardia & Jupp 2000), balanced: within a case, the seed's variance (the mean of the cases' variances
    over their seeds); between cases, the set-up's (the variance of the cases' means, less the seed's part of it,
    within / seeds). By the law of total variance the two add up to the variance of a result (Marrel et al. 2012;
    Hart et al. 2017)."""
    n = Y.shape[1]
    w = Y.var(axis=1, ddof=1).sum(-1)
    mu = Y.mean(axis=1)
    within = float(w.mean())
    between = max(0.0, float(mu.var(axis=0, ddof=1).sum()) - within / n)
    return within, between, w, mu


def variance_split(nets_by_case, seeds, boot, boot_seed):
    """A1 (docstring, step 15): each result's variance over the cases with every network scored, split into the
    seed's part and the set-up's, with a percentile bootstrap interval of the seed's share over the cases (Efron &
    Tibshirani 1993)."""
    rng = np.random.default_rng(boot_seed)
    rows = []
    for name, f in SPLIT_MEASURES:
        Ys = []
        for nets in nets_by_case.values():
            if len(nets) != len(seeds) or any(c.get("invalid") or c.get("distance") is None for c in nets):
                continue
            v = [f(c) for c in sorted(nets, key=lambda c: c["seed"])]
            if any(y is None for y in v):
                continue
            v = np.asarray(v, dtype=np.float64)
            Ys.append(np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], -1) if name.startswith("axis")
                      else v[:, None])
        if len(Ys) < 3:
            rows.append(dict(measure=name, cases=len(Ys)))
            continue
        Y = np.stack(Ys)
        m, n, _ = Y.shape
        within, between, w, mu = split_components(Y)
        tot = within + between
        idx = rng.integers(0, m, size=(boot, m))
        wb = w[idx].mean(1)
        tb = wb + np.maximum(0.0, mu[idx].var(axis=1, ddof=1).sum(-1) - wb / n)
        sb = wb[tb > 0] / tb[tb > 0]
        unit = 180.0 / np.pi if name.startswith("axis") else 1.0          # the axis: about degrees for small spreads
        rows.append(dict(measure=name, cases=int(m), seeds=int(n), within=within, between=between,
                         seed_share=(within / tot) if tot > 0 else None,
                         seed_share_ci=[float(v) for v in np.percentile(sb, [2.5, 97.5])] if len(sb) else None,
                         seed_sd=float(np.sqrt(within)) * unit, setup_sd=float(np.sqrt(between)) * unit))
    return rows


def spread_text(nets):
    """Median (range) over a case's scored networks."""
    ok = [c for c in nets if not c.get("invalid") and c.get("distance") is not None]
    if not ok:
        return "no network scored"
    out = []
    for name, f in SPLIT_MEASURES:
        v = [f(c) for c in ok]
        v = np.array([y for y in v if y is not None], dtype=np.float64)
        if not len(v):
            continue
        if name.startswith("axis"):
            med = axis_median(v)
            d = wrap180(v - med)
            out.append(f"axis {med:.0f} ({med + d.min():.0f} to {med + d.max():.0f})")
        else:
            fm = "{:.1f}" if "(ms)" in name else "{:.2f}" if name in ("log2 R/S V1", "V6 q/R", "distance to normal") \
                else "{:g}"
            out.append(f"{name} {fm.format(np.median(v))} ({fm.format(v.min())} to {fm.format(v.max())})")
    return "; ".join(out)


def robust_centres(summaries, k, lo, hi, frac_sep=0.1):
    """Stages 2 and 3: the k best cases by the robust ranking, at least frac_sep of each range apart (as part b)."""
    chosen = []
    for s in sorted(summaries, key=robust_key):
        u = (np.array(s["x"]) - lo) / (hi - lo)
        if all(np.max(np.abs(u - v)) >= frac_sep for v in chosen):
            chosen.append(u)
        if len(chosen) == k:
            break
    return [lo + u * (hi - lo) for u in chosen]


def no_inf(o):
    """JSON without Infinity: an infinite median distance (most networks counted 0) is written as null."""
    if isinstance(o, dict):
        return {k: no_inf(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [no_inf(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def robust_search(a, info, pool, t_start, t_file, P, T):
    """Part robust (docstring, steps 13-16)."""
    seeds = STATE["mpk"].parse_seeds(a.robust_seeds)
    if a.seed not in seeds:
        sys.exit(f"--robust-seeds must include --seed ({a.seed}): check R compares that seed's network")
    J = json.load(open(a.robust_reference))
    ref_x = [float(v) for v in J["result"]["best"]["x"]]
    if len(ref_x) != len(PARAMS_B):
        sys.exit(f"{a.robust_reference}: its best case has {len(ref_x)} values, not part (b)'s {len(PARAMS_B)}")
    info["inputs"]["robust_reference"] = dict(path=a.robust_reference, md5=vt.md5(a.robust_reference))
    lo = np.array([BOX_B[p][0] for p in PARAMS_B])
    hi = np.array([BOX_B[p][1] for p in PARAMS_B])
    stext = ", ".join(map(str, seeds)) if len(seeds) < 6 else f"{seeds[0]}-{seeds[-1]}"

    def run(tasks, what):
        t_s = time.time()
        it = pool.imap(evaluate_robust, tasks, chunksize=1) if pool else map(evaluate_robust, tasks)
        out = []
        every = 16 * len(seeds)
        for k, c in enumerate(it):
            out.append(c)
            if (k + 1) % every == 0 or k + 1 == len(tasks):
                say(f"  {what}: {k + 1} of {len(tasks)} networks, {time.time() - t_s:.0f} s")
        return out

    # ---- 4. the reference: run_b's set-up on the seeds, and check R
    say(f"\n4. Reference: the best case of {a.robust_reference} (run_b's set-up) on seeds {stext}")
    ref_nets = sorted(run([(-1, ref_x, sd, None, True) for sd in seeds], "reference"), key=lambda c: c["seed"])
    for c in ref_nets:
        say(f"  seed {c['seed']:2d}: {net_text(c)}")
    ref_sum = case_summary(-1, 0, ref_x, ref_nets)
    say(f"  {robust_line(ref_sum)}")
    csv_p = os.path.join(a.robust_order_test, "order_test_cases.csv")
    npz_p = os.path.join(a.robust_order_test, "order_test_ecg.npz")
    if os.path.exists(csv_p):
        rows = {int(r["seed"]): r for r in csv.DictReader(open(csv_p)) if r["order"] == "fixed"}
        Z = np.load(npz_p) if os.path.exists(npz_p) else None
        lab = [str(v) for v in Z["labels"]] if Z is not None else []
        md5_ok, leads_rel, compared = [], [], []
        for c in ref_nets:
            r = rows.get(c["seed"])
            if r is None or c.get("invalid"):
                continue
            compared.append(c["seed"])
            md5_ok.append(c["network"]["md5"]["purkinje.vtu"] == r["purkinje.vtu md5"])
            name = f"fixed_seed{c['seed']:02d}"
            if name in lab and c.get("X") is not None:
                Xo = np.asarray(Z["X"][lab.index(name)], dtype=np.float64)
                leads_rel.append(float(max(np.abs(c["X"][:, j] - Xo[:, j]).max() / np.ptp(Xo[:, j])
                                           for j in range(12))))
        worst = max(leads_rel) if leads_rel else None
        okR = check("R", bool(compared) and all(md5_ok) and (worst is None or worst <= 1e-9),
                    f"run_b's set-up on seeds {', '.join(map(str, compared))} gives the networks of {csv_p} (fixed "
                    f"order, purkinje.vtu md5): {sum(md5_ok)} of {len(compared)}; their leads against {npz_p}: "
                    + ("not compared (file missing)" if worst is None else f"largest difference {worst:.1e} of a "
                                                                            "lead's range"))
        info["checks"]["R"] = dict(seeds=compared, md5_same=md5_ok, leads_relative_difference=worst, passed=bool(okR))
    else:
        okR = True
        say(f"  check R not run: {csv_p} not found (the order test's networks, grown on this machine)")
        info["checks"]["R"] = dict(passed=None, note=f"{csv_p} not found")

    # ---- 5. the search
    say(f"\n5. Seed-robust search: part (b)'s stages ({a.n1} cases, then {a.centers} x {a.n2} around the best at +-25% "
        f"and +-10% of each range; sample seed {a.sample_seed}), every case grown from seeds {stext}; ranked by the "
        f"median criteria met over its networks (a network dropped, without a QRS end or with a tree under "
        f"{GROWN_MM:g} mm counts 0), then the median distance to normal")
    summaries, nets_by_case = {}, {}

    def run_stage(stage, X, first):
        X = quantize_b(X)
        res = run([(first + j, list(x), sd, None, False) for j, x in enumerate(X) for sd in seeds], f"stage {stage}")
        by = {}
        for c in res:
            by.setdefault(c["case"], []).append(c)
        for j, x in enumerate(X):
            nets_by_case[first + j] = by[first + j]
            summaries[first + j] = case_summary(first + j, stage, x, by[first + j])
        st = [summaries[first + j] for j in range(len(X))]
        cnt = {}
        for s in st:
            cnt[s["median_met"]] = cnt.get(s["median_met"], 0) + 1
        b = min(summaries.values(), key=robust_key)
        say(f"  stage {stage}: median criteria met " + ", ".join(f"{k:g}/7: {cnt[k]}" for k in sorted(cnt, reverse=True))
            + f"; best so far: median {b['median_met']:g}/7, 6 or more in {b['at_least_6']} of {b['n']}")
        return len(X)

    nid = run_stage(1, lhs(a.n1, lo, hi, a.sample_seed), 0)
    for stage, frac in ((2, 0.25), (3, 0.10)):
        Xs = []
        for j, c in enumerate(robust_centres(summaries.values(), a.centers, lo, hi)):
            l2 = np.maximum(lo, c - frac * (hi - lo))
            h2 = np.minimum(hi, c + frac * (hi - lo))
            Xs.append(lhs(a.n2, l2, h2, a.sample_seed + 100 * stage + j))
        nid += run_stage(stage, np.concatenate(Xs), nid)

    # ---- 6. results, the best case's networks (check H) and rule 2
    ranked = sorted(summaries.values(), key=robust_key)
    best = ranked[0]
    say(f"\n6. Results: {len(ranked)} cases, {len(ranked) * len(seeds)} networks")
    cnt = {}
    for s in ranked:
        cnt[s["median_met"]] = cnt.get(s["median_met"], 0) + 1
    say("  median criteria met over the seeds: " + ", ".join(f"{k:g}/7: {cnt[k]}" for k in sorted(cnt, reverse=True)))
    nets_all = [c for v in nets_by_case.values() for c in v]
    say(f"  networks: {sum(counted(c) for c in nets_all)} counted, {sum(bool(c.get('invalid')) for c in nets_all)} "
        f"dropped, {sum(1 for c in nets_all if not c.get('invalid') and c.get('distance') is None)} without a QRS end, "
        f"{sum(1 for c in nets_all if not c.get('invalid') and c.get('distance') is not None and starved(c))} with a "
        f"tree under {GROWN_MM:g} mm")
    say("  the 10 best (median criteria met, then median distance):")
    for s in ranked[:10]:
        say(f"    stage {s['stage']}, case {s['case']}: {robust_line(s)}")
    say(f"\n  best: case {best['case']} (stage {best['stage']}): {robust_line(best)}")
    best_nets = sorted(run([(best["case"], best["x"], sd, os.path.join(a.out, "networks", f"seed{sd:02d}"), True)
                            for sd in seeds], "the best case regrown, kept"), key=lambda c: c["seed"])
    for c in best_nets:
        say(f"  seed {c['seed']:2d}: {net_text(c)}")
    search_nets = {c["seed"]: c for c in nets_by_case[best["case"]]}

    def same(c, d):
        if bool(c.get("invalid")) or bool(d.get("invalid")):
            return bool(c.get("invalid")) == bool(d.get("invalid"))
        return (c["network"]["md5"] == d["network"]["md5"] and c["met"] == d["met"]
                and (c["distance"] == d["distance"] or abs(c["distance"] - d["distance"]) < 1e-9))
    okH = check("H", all(same(c, search_nets[c["seed"]]) for c in best_nets),
                f"the best case regrown in {os.path.join(a.out, 'networks')}/seedNN gives the search's networks (md5) "
                "and results, seed by seed")
    info["checks"]["H"] = dict(folder=os.path.join(a.out, "networks"), passed=bool(okH))
    x = best["x"]
    cmd = (f"python3 Purkinje/scripts/make_purkinje.py --seeds {seeds[0]}-{seeds[-1]} --out Purkinje/case01_r "
           "--first-length " + " ".join(f"{k}={x[6 + j]:.1f}" for j, k in enumerate(SITES)) + " --first-angle "
           + " ".join(f"{k}={x[11 + j]:.1f}" for j, k in enumerate(SITES)))
    cv, start = starts_of(x[:6])
    say(f"  start times for a run: " + ", ".join(f"{k} {start[k]:.1f} ms" for k in SITES) + f"; network speed {cv:.2f} m/s")
    say(f"  its networks, as make_purkinje.py writes them: {os.path.join(a.out, 'networks')}; the same as a case "
        f"folder:\n    {cmd}")
    wins = robust_key(best) < robust_key(ref_sum)
    verdict = (f"the seed-robust best case meets a median {best['median_met']:g} of 7 over seeds {stext} (6 or more in "
               f"{best['at_least_6']} of {best['n']}), against {ref_sum['median_met']:g} for run_b's set-up (6 or more "
               f"in {ref_sum['at_least_6']} of {ref_sum['n']}). "
               + ("It becomes the case of record: E2 runs its networks (log.md section 23, rule 2)." if wins else
                  "run_b's set-up stays the case of record; E2 is not run (log.md section 23, rule 2)."))
    if not (okR and okH):
        verdict = "no verdict: check R or H failed. " + verdict
    say(f"\n  Rule 2: {verdict}")

    # ---- 7. A1: the seed's share
    say(f"\n7. A1, the seed's share over stage 1 ({a.n1} cases x {len(seeds)} seeds; the cases with every network "
        f"scored; one-way variance components, bootstrap {a.boot} resamples of the cases)")
    split = variance_split({i: nets_by_case[i] for i in range(a.n1)}, seeds, a.boot, ROBUST["boot_seed"])
    say(f"  {'result':26s} {'cases':>5s}  {'seed share (95% interval)':>28s}  {'seed SD':>8s}  {'set-up SD':>9s}")
    for r in split:
        if r.get("seed_share") is None:
            say(f"  {r['measure']:26s} {r['cases']:5d}  (too few cases, or a result that does not vary)")
            continue
        ci = r["seed_share_ci"]
        fm = "{:8.2f}" if r["measure"] in ("log2 R/S V1", "V6 q/R", "distance to normal", "criteria met",
                                           "transition (lead number)", "T checks passed") else "{:8.1f}"
        say(f"  {r['measure']:26s} {r['cases']:5d}  {r['seed_share']:10.2f} ({ci[0]:.2f}-{ci[1]:.2f}){'':8s}  "
            f"{fm.format(r['seed_sd'])}  {fm.format(r['setup_sd']):>9s}"
            + ("  (axis: degrees, small spreads)" if r["measure"].startswith("axis") else ""))
    say("  over its seeds, median (range) of the scored networks (criteria met as scored; the ranking counts 0 for a "
        f"tree under {GROWN_MM:g} mm):")
    say(f"    run_b's set-up:   {spread_text(ref_nets)}")
    say(f"    seed-robust best: {spread_text(best_nets)}")
    full = [i for i in range(a.n1) if all(not c.get("invalid") and c.get("distance") is not None
                                          for c in nets_by_case[i]) and len(nets_by_case[i]) == len(seeds)]
    sens = {}
    if len(full) >= len(PARAMS_B) + 3:
        say("\n  Sensitivity of the seed-averaged results over stage 1 (partial rank correlation; * p < 0.01; "
            "last column: each case's spread of criteria met over its seeds)")
        Pm = np.array([summaries[i]["x"] for i in full])
        def mean_of(f):
            return np.array([np.mean([f(c) for c in nets_by_case[i]]) for i in full], dtype=np.float64)
        outs = [("QRS", mean_of(lambda c: c["rules"]["qrs_ms"])),
                ("axis", mean_of(lambda c: 30 * c["parts"]["axis"])),
                ("R/S V1", mean_of(lambda c: np.log2(max(c["rules"]["rs"]["V1"], 1e-6)))),
                ("trans", mean_of(lambda c: TRANSITIONS.index(c["rules"]["transition"]) + 1)),
                ("V6 q/R", mean_of(lambda c: c["rules"]["v6_qR"])),
                ("T fail", mean_of(lambda c: c["parts"]["t"])),
                ("start", mean_of(lambda c: c["parts"]["start"])),
                ("met", mean_of(lambda c: c["met"])),
                ("dist", mean_of(lambda c: c["distance"])),
                ("met SD", np.array([np.std([c["met"] for c in nets_by_case[i]], ddof=1) for i in full]))]
        for name, y in outs:
            sens[name] = {p: dict(prcc=r, p=pv) for p, (r, pv) in zip(PARAMS_B, prcc(Pm, y))}
        cell = lambda r, pv: "     -  " if r != r else f"{r:+7.2f}{'*' if pv < 0.01 else ' '}"
        say("  " + f"{'parameter':38s}" + "".join(f"{n:>8s}" for n, _ in outs))
        for p in PARAMS_B:
            say("  " + f"{PARAM_TEXT[p]:38s}" + "".join(cell(sens[n][p]["prcc"], sens[n][p]["p"]) for n, _ in outs))

    # ---- files
    hdr = (["stage", "case", "seed"] + [PARAM_TEXT[p] for p in PARAMS_B] + [f"{k} start (ms)" for k in SITES]
           + ["counted", "criteria met", "distance", "QRS (ms)", "axis (deg)"] + [f"R/S {k}" for k in vt.CHEST]
           + ["transition", "V6 q/R", "T checks", "QT (ms)", "QRS start", "criteria failed", "last activation (ms)",
              "RV septal face median (ms)", "junctions", "cable (mm)", f"trees under {GROWN_MM:g} mm"]
           + [f"{k} cable (mm)" for k in SITES] + ["purkinje.vtu md5", "dropped"])
    def net_row(stage, c):
        _, st = starts_of(c["x"][:6])
        row = [stage, c["case"], c["seed"]] + [round(v, 4) for v in c["x"]] + [round(st[k], 4) for k in SITES]
        if c.get("invalid"):
            return row + [0] + [""] * (len(hdr) - len(row) - 2) + [c["invalid"]]
        r, nw = c["rules"], c["network"]
        if c.get("distance") is None:
            return row + [0, c["met"], "", "QRS end not found"] + [""] * (len(hdr) - len(row) - 4)
        g = lambda v: float(f"{v:.8g}")          # enough digits for A1 to be recomputed from this file
        return (row + [int(counted(c)), c["met"], g(c["distance"]), g(r["qrs_ms"]), g(r["axis"])]
                + [g(r["rs"][k]) for k in vt.CHEST]
                + [r["transition"], g(r["v6_qR"]), r.get("t_checks"),
                   "" if r.get("qt_ms") is None else g(r["qt_ms"]), "normal" if not c["why"] else
                   "; ".join(c["why"]), "; ".join(d for k, d in vt.CRITERIA if not c["crit"][k]),
                   round(c["activation"]["last"], 1), round(c["activation"]["rv_septal_face_median"], 1),
                   nw["junctions"], round(nw["cable_mm"], 1),
                   "; ".join(f"{k} {v:.0f}" for k, v in starved(c).items())]
                + [round(nw["per_site"][k]["cable_mm"], 1) for k in SITES] + [nw["md5"]["purkinje.vtu"], ""])
    with open(os.path.join(a.out, "robust_cases.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for c in ref_nets:
            w.writerow(net_row("reference", c))
        for i in sorted(nets_by_case):
            for c in sorted(nets_by_case[i], key=lambda c: c["seed"]):
                w.writerow(net_row(summaries[i]["stage"], c))
    hdr2 = (["rank", "stage", "case"] + [PARAM_TEXT[p] for p in PARAMS_B] + [f"{k} start (ms)" for k in SITES]
            + ["median criteria met", "median distance", "6 or more", "networks", "counted", "dropped",
               "without QRS end", f"a tree under {GROWN_MM:g} mm"] + [f"seed {sd}" for sd in seeds])
    with open(os.path.join(a.out, "robust_by_case.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr2)
        for rk, s in [("reference", ref_sum)] + list(enumerate(ranked, 1)):
            _, st = starts_of(s["x"][:6])
            w.writerow([rk, s["stage"] if s["case"] >= 0 else "reference", s["case"]] + [round(v, 4) for v in s["x"]]
                       + [round(st[k], 4) for k in SITES]
                       + [s["median_met"], round(s["median_distance"], 6) if np.isfinite(s["median_distance"]) else "",
                          s["at_least_6"], s["n"], s["n_counted"], s["n_dropped"], s["n_unscored"], s["n_short"]]
                       + s["mets"])
    with open(os.path.join(a.out, "robust_split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["result", "cases", "seeds", "seed variance", "set-up variance", "seed share", "share 2.5%",
                    "share 97.5%", "seed SD", "set-up SD"])
        for r in split:
            if r.get("seed_share") is None:
                w.writerow([r["measure"], r["cases"]] + [""] * 8)
                continue
            w.writerow([r["measure"], r["cases"], r["seeds"], r["within"], r["between"], r["seed_share"],
                        r["seed_share_ci"][0], r["seed_share_ci"][1], r["seed_sd"], r["setup_sd"]])
    # the predictions of the kept networks, for the full beats (log.md section 23, A3): make_purkinje_run.py make
    # --member reads them as it reads a search's best case (the ECG's key, the activation's array)
    keep_ok = [c for c in ref_nets + best_nets if c.get("X") is not None]
    name_of = lambda c: ("reference" if c["case"] < 0 else "best") + f"_seed{c['seed']:02d}"
    np.savez_compressed(os.path.join(a.out, "robust_ecg.npz"), t=t_file, leads=np.array(vt.LEADS),
                        labels=np.array([name_of(c) for c in keep_ok]), X=np.array([c["X"] for c in keep_ok]),
                        x_reference=np.array(ref_x), x_best=np.array(best["x"]), params=np.array(PARAMS_B),
                        **{name_of(c): c["X"] for c in keep_ok})
    say(f"  wrote robust_ecg.npz (12 leads of {len(keep_ok)} networks; key per network, e.g. {name_of(keep_ok[0])})"
        if keep_ok else "  robust_ecg.npz: no network scored")
    act_p = os.path.join(a.out, "robust_activation.vtu")
    with_act = [c for c in keep_ok if c.get("a_net") is not None]
    if not a.no_vtu and with_act:
        vt.save_activation_vtu(act_p, P, T, [(name_of(c) + "_ms", c["a_net"]) for c in with_act])
        say(f"  wrote robust_activation.vtu (R28's mesh; ParaView: colour by <reference or best>_seedNN_ms)")
    for c in ref_nets + best_nets:
        if c.get("X") is not None:
            c["prediction"] = dict(ecg=os.path.join(a.out, "robust_ecg.npz"), ecg_key=name_of(c),
                                   activation=act_p if (not a.no_vtu and c.get("a_net") is not None) else None,
                                   activation_array=name_of(c) + "_ms")
    compact = lambda c: {k: v for k, v in c.items() if k not in ("X", "a_net")}
    info["result"] = no_inf(dict(
        seeds=seeds, rule2=dict(wins=bool(wins), verdict=verdict),
        reference=dict(summary=ref_sum, networks=[compact(c) for c in ref_nets]),
        best=dict(summary=best, networks=[compact(c) for c in best_nets], make_purkinje_command=cmd,
                  networks_folder=os.path.join(a.out, "networks")),
        top10=ranked[:10], median_met_counts={f"{k:g}": v for k, v in cnt.items()},
        split=split, sensitivity_stage1_seed_means=sens))
    if not a.no_png:
        try:
            save_robust_png(os.path.join(a.out, "robust.png"), split, ref_sum, best, verdict)
            say("  wrote robust.png")
        except Exception as e:                  # a figure must not lose the results
            say(f"  (figure not written: {e})")
    if pool:
        pool.close()
        pool.join()
    shutil.rmtree(STATE["tmp"], ignore_errors=True)
    finish(a, info, t_start)


def save_robust_png(path, split, ref_sum, best, verdict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in split if r.get("seed_share") is not None]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(rows))[::-1]
    sh = [r["seed_share"] for r in rows]
    lo_ = [r["seed_share"] - r["seed_share_ci"][0] for r in rows]
    hi_ = [r["seed_share_ci"][1] - r["seed_share"] for r in rows]
    a1.errorbar(sh, y, xerr=[lo_, hi_], fmt="o", color="#2a6fbb", ecolor="#2a6fbb", elinewidth=1.4, capsize=3, ms=6)
    a1.set_yticks(y)
    a1.set_yticklabels([r["measure"] for r in rows])
    a1.set_xlim(0, 1)
    a1.set_xlabel("share of the variance due to the seed (95% bootstrap interval)")
    a1.grid(axis="x", alpha=0.3)
    a1.set_title("A1: the seed's share over stage 1", fontsize=11)
    for j, (name, s, col) in enumerate((("run_b's set-up", ref_sum, "#6b6b6b"), ("seed-robust best", best, "#2a6fbb"))):
        v = np.array(s["mets"], dtype=np.float64)
        off = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.03
        a2.scatter(j + off, v, s=30, color=col, zorder=3)
        a2.plot([j - 0.25, j + 0.25], [s["median_met"]] * 2, color="#000000", lw=1.6, zorder=4)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["run_b's set-up", "seed-robust best"])
    a2.set_xlim(-0.6, 1.6)
    a2.set_yticks(range(0, 8))
    a2.set_ylim(-0.3, 7.3)
    a2.set_ylabel("criteria met (of 7); 0 if dropped or a tree stopped early")
    a2.grid(axis="y", alpha=0.3)
    a2.set_title("criteria met per seed (line: median)", fontsize=11)
    fig.suptitle("Seed-robust search: " + verdict, fontsize=9, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- part seeds
SEEDS_RULE = ("a ratio SD(ten-seed set-up) / SD(one-seed set-up) is below or above 1 only if its percentile and BCa "
              "95% intervals both exclude 1 on that side; consistent with 1 if both include 1; otherwise not separated "
              "(fixed before the run, 14 Dec 2026)")
QS_LOG2 = float(np.log2(1e-6))                  # log2 R/S in V1 of a network with no R wave (QS), as SPLIT_MEASURES


def sd_over(name, v):
    """SD over networks (ensemble.py's definition): the axis as a unit vector (Mardia & Jupp 2000), in degrees."""
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) < 2:
        return np.nan
    if name.startswith("axis"):
        u = np.stack([np.cos(np.radians(v)), np.sin(np.radians(v))], 1)
        return float(np.sqrt(u.var(axis=0, ddof=1).sum()) * 180.0 / np.pi)
    return float(v.std(ddof=1))


def sd_interval(name, v, boot, seed):
    """Percentile bootstrap 95% interval of one SD, the networks resampled (Efron & Tibshirani 1993)."""
    v = np.asarray(v, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bs = np.array([sd_over(name, v[rng.integers(0, len(v), len(v))]) for _ in range(boot)])
    bs = bs[np.isfinite(bs)]
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])] if len(bs) else [np.nan, np.nan]


def sd_ratio(name, one, ten, boot, seed):
    """SD(ten) / SD(one), the two samples resampled independently: percentile and BCa 95% intervals (Efron &
    Tibshirani 1993, ch. 13-14; acceleration from the jackknife over both samples). A resample whose denominator SD is
    0 gives an infinite ratio, kept as a large one; no interpolation between bootstrap values."""
    one, ten = np.asarray(one, dtype=np.float64), np.asarray(ten, dtype=np.float64)

    def f(i1, i10):
        num, den = sd_over(name, ten[i10]), sd_over(name, one[i1])
        return num / den if den > 0 else (np.inf if num > 0 else np.nan)
    m1, m10 = len(one), len(ten)
    full = f(np.arange(m1), np.arange(m10))
    rng = np.random.default_rng(seed)
    bs = np.array([f(rng.integers(0, m1, m1), rng.integers(0, m10, m10)) for _ in range(boot)])
    bs = bs[~np.isnan(bs)]
    if np.isnan(full) or len(bs) == 0:          # neither set-up spreads (every value the same): nothing to compare
        return dict(ratio=float("nan"), percentile=[float("nan")] * 2, bca=[float("nan")] * 2,
                    verdict="no spread in either set-up", resamples=int(len(bs)))
    pct = np.percentile(bs, [2.5, 97.5], method="inverted_cdf")
    z0 = norm.ppf((np.sum(bs < full) + 0.5 * np.sum(bs == full)) / len(bs))
    jk = np.array([f(np.delete(np.arange(m1), i), np.arange(m10)) for i in range(m1)]
                  + [f(np.arange(m1), np.delete(np.arange(m10), i)) for i in range(m10)])
    jk = jk[np.isfinite(jk)]
    d = jk.mean() - jk if len(jk) else np.zeros(1)
    acc = float(np.sum(d ** 3) / (6.0 * np.sum(d ** 2) ** 1.5)) if np.sum(d ** 2) > 0 else 0.0
    q = [norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    bca = np.percentile(bs, [100 * q[0], 100 * q[1]], method="inverted_cdf")
    if pct[0] > 1 and bca[0] > 1:
        verdict = "above 1"
    elif pct[1] < 1 and bca[1] < 1:
        verdict = "below 1"
    elif pct[0] <= 1 <= pct[1] and bca[0] <= 1 <= bca[1]:
        verdict = "consistent with 1"
    else:
        verdict = "not separated"
    return dict(ratio=float(full), percentile=[float(x) for x in pct], bca=[float(x) for x in bca],
                verdict=verdict, resamples=int(len(bs)))


def wilson(k, n, z=1.959964):
    """Wilson's 95% interval of a proportion k/n (Wilson 1927)."""
    if n == 0:
        return [np.nan, np.nan]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def seeds_check_rows(rows, SET, by):
    """Check S (docstring, step 17): each network whose set-up (same parameters, to 4 decimals as robust_cases.csv
    writes them) and seed part robust also grew must have that network's purkinje.vtu md5, criteria met and distance
    (8 significant digits in the file), or have been dropped there too. Returns (compared, [same per network])."""
    same, compared = [], 0
    cols = [PARAM_TEXT[p] for p in PARAMS_B]
    for _, cid, x, stage in SET:
        ref = {}
        for r in rows:
            if r["case"] == str(cid) and r["stage"] == stage and all(
                    abs(float(r[k]) - round(v, 4)) <= 1e-9 for k, v in zip(cols, x)):
                ref[int(r["seed"])] = r
        for c in by[cid]:
            r = ref.get(c["seed"])
            if r is None:
                continue
            compared += 1
            if c.get("invalid"):
                same.append(r["dropped"] != "")
                continue
            ok = (r["dropped"] == "" and r["purkinje.vtu md5"] == c["network"]["md5"]["purkinje.vtu"]
                  and int(r["criteria met"]) == int(c["met"]))
            if c.get("distance") is not None or r["distance"] != "":
                ok = ok and c.get("distance") is not None and r["distance"] != "" and abs(
                    float(r["distance"]) - float(c["distance"])) <= 1e-6 * max(1.0, abs(float(r["distance"])))
            same.append(bool(ok))
    return compared, same


def seeds_run(a, info, pool, t_start):
    """Part seeds (docstring, step 17)."""
    seeds = STATE["mpk"].parse_seeds(a.seeds_range)
    J1 = json.load(open(a.robust_reference))
    x1 = [float(v) for v in J1["result"]["best"]["x"]]
    J10 = json.load(open(a.seeds_robust))
    b10 = J10["result"]["best"]["summary"]
    x10, case10, stage10 = [float(v) for v in b10["x"]], int(b10["case"]), str(b10["stage"])
    for x, p in ((x1, a.robust_reference), (x10, a.seeds_robust)):
        if len(x) != len(PARAMS_B):
            sys.exit(f"{p}: its best case has {len(x)} values, not part (b)'s {len(PARAMS_B)}")
    info["inputs"]["seeds_one_seed_setup"] = dict(path=a.robust_reference, md5=vt.md5(a.robust_reference))
    info["inputs"]["seeds_ten_seed_setup"] = dict(path=a.seeds_robust, md5=vt.md5(a.seeds_robust))
    SET = (("one-seed set-up", -1, x1, "reference"), ("ten-seed set-up", case10, x10, stage10))
    stext = (f"{seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1))
             else ", ".join(map(str, seeds)))
    say(f"\n4. Seed ensembles: the one-seed set-up ({a.robust_reference}'s best, run_b's; tuned on seed 1) and the "
        f"ten-seed set-up ({a.seeds_robust}'s best, case {case10}; tuned on the median over seeds 1-10), each grown "
        f"from seeds {stext} ({len(seeds)} networks each) and scored with part (b)'s model")
    for name, _, x, _ in SET:
        _, st = starts_of(x[:6])
        say(f"  {name}: {x[0]:.2f} m/s; starts " + ", ".join(f"{k} {st[k]:.1f}" for k in SITES) + " ms; first branches "
            + ", ".join(f"{k} {x[6 + j]:.1f} mm {x[11 + j]:+.1f} deg" for j, k in enumerate(SITES)))
    tasks = [(cid, x, sd, None, False) for _, cid, x, _ in SET for sd in seeds]
    t_s = time.time()
    it = pool.imap(evaluate_robust, tasks, chunksize=1) if pool else map(evaluate_robust, tasks)
    nets = []
    for k, c in enumerate(it):
        nets.append(c)
        if (k + 1) % 50 == 0 or k + 1 == len(tasks):
            say(f"  {k + 1} of {len(tasks)} networks, {time.time() - t_s:.0f} s")
    by = {cid: sorted([c for c in nets if c["case"] == cid], key=lambda c: c["seed"]) for _, cid, _, _ in SET}

    # check S: the seeds part robust also grew give its networks and scores
    rows = list(csv.DictReader(open(a.seeds_check, encoding="utf-8"))) if os.path.exists(a.seeds_check) else []
    compared, same = seeds_check_rows(rows, SET, by)
    if rows:
        okS = check("S", compared > 0 and all(same),
                    f"networks of seeds that part robust also grew ({a.seeds_check}): {sum(same)} of {compared} have "
                    f"its purkinje.vtu md5, criteria met and distance")
    else:
        okS = None
        say(f"  check S not run: {a.seeds_check} not found")
    info["checks"]["S"] = dict(compared=compared, same=int(sum(same)), passed=okS)

    # every network
    hdr = (["set-up", "case", "seed", "counted"] + [name for name, _ in SPLIT_MEASURES]
           + ["criteria failed", "junctions", "cable (mm)", f"trees under {GROWN_MM:g} mm", "purkinje.vtu md5",
              "dropped"])
    with open(os.path.join(a.out, "seeds_cases.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for name, cid, _, _ in SET:
            for c in by[cid]:
                row = [name, cid, c["seed"]]
                if c.get("invalid"):
                    w.writerow(row + [0] + [""] * (len(hdr) - 5) + [c["invalid"]])
                    continue
                if c.get("distance") is None:
                    w.writerow(row + [0] + [""] * (len(hdr) - 5) + ["QRS end not found"])
                    continue
                g = lambda v: "" if v is None else float(f"{v:.8g}")
                nw = c["network"]
                w.writerow(row + [int(counted(c))] + [g(fun(c)) for _, fun in SPLIT_MEASURES]
                           + ["; ".join(d for k, d in vt.CRITERIA if not c["crit"][k]), nw["junctions"],
                              round(nw["cable_mm"], 1), "; ".join(f"{k} {v:.0f}" for k, v in starved(c).items()),
                              nw["md5"]["purkinje.vtu"], ""])

    # each set-up: criteria met by the search's rule, and each result's spread over the scored networks
    say(f"\n5. Each set-up over its {len(seeds)} networks (criteria met by the search's rule: 0 if dropped, without a "
        f"QRS end or with a tree under {GROWN_MM:g} mm; SDs over the scored networks, 95% bootstrap intervals)")
    res = []
    vals = {}
    for name, cid, _, _ in SET:
        cs = by[cid]
        scored = [c for c in cs if not c.get("invalid") and c.get("distance") is not None]
        mets = np.array([int(c["met"]) if counted(c) else 0 for c in cs])
        k6 = int(np.sum(mets >= 6))
        s1 = next((int(m) for c, m in zip(cs, mets) if c["seed"] == 1), None)
        vals[cid] = {m: [fun(c) for c in scored] for m, fun in SPLIT_MEASURES}
        sds = {m: dict(sd=sd_over(m, v), interval=sd_interval(m, v, a.boot, ROBUST["boot_seed"]))
               for m, v in vals[cid].items()}
        r = dict(setup=name, case=cid, x=SET[[s[1] for s in SET].index(cid)][2], networks=len(cs),
                 scored=len(scored), counted=int(sum(counted(c) for c in cs)),
                 dropped=int(sum(bool(c.get("invalid")) for c in cs)),
                 unscored=int(sum(1 for c in cs if not c.get("invalid") and c.get("distance") is None)),
                 short=int(sum(1 for c in scored if starved(c))),
                 criteria_met_counts=[int(np.sum(mets == v)) for v in range(8)], median_met=float(np.median(mets)),
                 at_least_6=k6, share_at_least_6=k6 / len(cs), share_at_least_6_interval=wilson(k6, len(cs)),
                 seed1_met=s1, sd=sds)
        res.append(r)
        say(f"\n  {name} (case {cid}): {len(cs)} networks; {r['dropped']} dropped, {r['unscored']} without a QRS "
            f"end, {r['short']} with a tree under {GROWN_MM:g} mm, {r['counted']} counted")
        say("    criteria met (0-7): " + ", ".join(f"{v}: {n}" for v, n in enumerate(r["criteria_met_counts"]))
            + f"; median {r['median_met']:g}; 6 or more: {k6} of {len(cs)} = {100 * k6 / len(cs):.1f}% "
              f"(95% {100 * r['share_at_least_6_interval'][0]:.1f}-{100 * r['share_at_least_6_interval'][1]:.1f}%)"
            + ("" if s1 is None else f"; seed 1: {s1}"))
        for m, d in sds.items():
            say(f"    SD {m:26s} {d['sd']:9.4g}  (95% {d['interval'][0]:.4g}-{d['interval'][1]:.4g})")

    # the comparison
    say(f"\n6. Spread of the ten-seed set-up against the one-seed set-up: SD ratio, percentile and BCa 95% intervals "
        f"({a.boot} resamples, seed {ROBUST['boot_seed']}). Rule: {SEEDS_RULE}")
    say(f"  {'result':30s} {'SD one-seed':>11s} {'SD ten-seed':>11s} {'ratio':>7s}  {'percentile':>15s}  "
        f"{'BCa':>15s}  verdict")
    ratios = []
    one, ten = vals[SET[0][1]], vals[SET[1][1]]
    extra = [("log2 R/S V1 (no QS networks)", "log2 R/S V1")]
    for label, m in [(n, n) for n, _ in SPLIT_MEASURES] + extra:
        v1, v10 = one[m], ten[m]
        if label != m:
            v1 = [v for v in v1 if v is not None and v > QS_LOG2 + 1e-9]
            v10 = [v for v in v10 if v is not None and v > QS_LOG2 + 1e-9]
        v1 = [v for v in v1 if v is not None]
        v10 = [v for v in v10 if v is not None]
        r = sd_ratio(m, v1, v10, a.boot, ROBUST["boot_seed"])
        r.update(result=label, n_one=len(v1), n_ten=len(v10), sd_one=sd_over(m, v1), sd_ten=sd_over(m, v10))
        ratios.append(r)
        fm = lambda v: "inf" if np.isinf(v) else ("-" if np.isnan(v) else f"{v:.3g}")
        say(f"  {label:30s} {r['sd_one']:11.4g} {r['sd_ten']:11.4g} {fm(r['ratio']):>7s}  "
            f"{fm(r['percentile'][0]):>6s}-{fm(r['percentile'][1]):<8s}  {fm(r['bca'][0]):>6s}-{fm(r['bca'][1]):<8s}  "
            f"{r['verdict']}")
    info["result"] = dict(seeds=seeds, setups=res, ratios=ratios, rule=SEEDS_RULE,
                          surrogate_note="the surrogate reproduces the full beats' spread for 7 of 9 results, not for "
                                         "log2 R/S in V1 (under) and V6 q/R (over): log.md section 23, 14 Dec 2026")
    if not a.no_png:
        try:
            save_seeds_png(os.path.join(a.out, "seeds.png"), res, ratios)
            say("  wrote seeds.png")
        except Exception as e:                  # a figure must not lose the results
            say(f"  (figure not written: {e})")
    if pool:
        pool.close()
        pool.join()
    shutil.rmtree(STATE["tmp"], ignore_errors=True)
    finish(a, info, t_start)


def save_seeds_png(path, res, ratios):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1, 1.3]))
    w = 0.38
    for j, (r, col) in enumerate(zip(res, ("#6b6b6b", "#2a6fbb"))):
        n = np.array(r["criteria_met_counts"], dtype=np.float64)
        a1.bar(np.arange(8) + (j - 0.5) * w, 100 * n / n.sum(), width=w, color=col,
               label=f"{r['setup']}: median {r['median_met']:g}, 6 or more {100 * r['share_at_least_6']:.0f}%")
    a1.set_xticks(range(8))
    a1.set_xlabel("criteria met (of 7); 0 if dropped, without a QRS end or with a tree under 100 mm")
    a1.set_ylabel("networks (%)")
    a1.legend(fontsize=9, frameon=False)
    a1.set_title(f"criteria met over {res[0]['networks']} seeds per set-up", fontsize=11)
    rows = [r for r in ratios if np.isfinite(r["ratio"])]
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        lo, hi = r["bca"]
        col = {"below 1": "#2a6fbb", "above 1": "#b5461f"}.get(r["verdict"], "#6b6b6b")
        a2.plot([lo, hi if np.isfinite(hi) else 50], [yy, yy], color=col, lw=2)
        a2.plot(r["ratio"], yy, "o", color=col)
    a2.axvline(1, color="#000000", lw=0.8)
    a2.set_xscale("log")
    a2.set_yticks(y)
    a2.set_yticklabels([r["result"] for r in rows], fontsize=9)
    a2.set_xlabel("SD ten-seed set-up / SD one-seed set-up (BCa 95% interval)")
    a2.set_title("spread over seeds: ten-seed against one-seed set-up", fontsize=11)
    a2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="healthy_01_5pt/run_sept2", help="R28's run folder")
    ap.add_argument("--xml", default="solver_healthy01_5pt_sept.xml", help="the run's XML, in --run")
    ap.add_argument("--results", default="8-procs", help="folder of result_*.vtu and ecglead_*.txt, in --run")
    ap.add_argument("--sites", default="healthy_01_5pt/healthy01_5pt_sites.csv", help="the five sites (domain_id)")
    ap.add_argument("--diag", default="healthy_01_5pt/healthy01_5pt_diag.vtu", help="UVC and septal face labels")
    ap.add_argument("--networks", default="Purkinje/case01", help="make_purkinje.py's output folder")
    ap.add_argument("--seed", type=int, default=1, help="the network (seed) searched")
    ap.add_argument("--coupling", default="Purkinje/run_seed01_test/coupling.json",
                    help="the coupling test's coupling.json (junction delay, launch)")
    ap.add_argument("--beat", default="Purkinje/run_seed01", help="the full beat's run folder (check E)")
    ap.add_argument("--part", choices=("a", "b", "order", "robust", "seeds"), default="a",
                    help="a: speed and start times; b: also each tree's first branch, a network grown per case; "
                         "order: the growth-order test (log.md section 22); robust: the seed-robust search and the "
                         "seed's share (log.md section 23)")
    ap.add_argument("--search-a", default="Purkinje/search_a/search_a.json",
                    help="part (b): part (a)'s result, whose best case is part (b)'s reference")
    ap.add_argument("--rank", choices=("complete", "criteria"), default="complete",
                    help="part (b): complete (default): cases with every tree grown (at least 100 mm of cable each) "
                         "first, then criteria met, then distance; criteria: criteria met, then distance")
    ap.add_argument("--check-g-networks", default=None,
                    help="part (b): the make_purkinje.py output folder whose seedNN check G compares with (default "
                         "--networks)")
    ap.add_argument("--make-purkinje", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            "make_purkinje.py"), help="part (b): make_purkinje.py")
    ap.add_argument("--plugin", default=("/opt/simvascular-purkinje/legacy-plugin/usr/local/sv/svplugins/2022-07-20/"
                                         "Purkinje-Plugin/2022-07-20/python/fractal-tree"),
                    help="part (b): the plugin's fractal-tree folder (as make_purkinje.py)")
    ap.add_argument("--order-case", default="Purkinje/search_b/search_b.json",
                    help="part order: the search result whose best case (speed, start times, first branches) is used")
    ap.add_argument("--order-seeds", default="1-10", help="part order: the seeds, each grown in both orders")
    ap.add_argument("--order-network", default="Purkinje/case01_b/seed01",
                    help="part order: the network the fixed order with --seed must give (check O)")
    ap.add_argument("--robust-seeds", default="1-10", help="part robust: the seeds each case is grown from")
    ap.add_argument("--robust-reference", default="Purkinje/search_b/search_b.json",
                    help="part robust: the search whose best case is the reference (run_b's set-up)")
    ap.add_argument("--robust-order-test", default="Purkinje/order_test",
                    help="part robust: the growth-order test's folder (check R: its fixed-order networks and leads)")
    ap.add_argument("--boot", type=int, default=ROBUST["boot"], help="parts robust and seeds: bootstrap resamples")
    ap.add_argument("--seeds-range", default="1-200", help="part seeds: the seeds each tuned set-up is grown from")
    ap.add_argument("--seeds-robust", default="Purkinje/robust/robust.json",
                    help="part seeds: the seed-robust search, whose best case is the ten-seed set-up")
    ap.add_argument("--seeds-check", default="Purkinje/robust/robust_cases.csv",
                    help="part seeds, check S: the networks part robust grew, to compare the shared seeds")
    ap.add_argument("--n1", type=int, default=256, help="stage 1: Latin-hypercube cases")
    ap.add_argument("--n2", type=int, default=32, help="stages 2 and 3: cases around each centre")
    ap.add_argument("--centers", type=int, default=4, help="stages 2 and 3: number of centres")
    ap.add_argument("--sample-seed", type=int, default=2026, help="seed of the Latin-hypercube samples")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="parallel processes")
    ap.add_argument("--fine-until", type=float, default=120.0, help="every frame is read up to this time, ms")
    ap.add_argument("--coarse-step", type=float, default=10.0, help="frame spacing after --fine-until, ms")
    ap.add_argument("--out", default=None, help="output folder (default Purkinje/search_a, Purkinje/search_b or "
                                                "Purkinje/order_test)")
    ap.add_argument("--no-png", action="store_true", help="no figure")
    ap.add_argument("--no-vtu", action="store_true", help="no activation .vtu")
    ap.add_argument("--force", action="store_true", help="overwrite an earlier report in --out")
    a = ap.parse_args()
    t_start = time.time()
    a.out = a.out or {"order": "Purkinje/order_test", "robust": "Purkinje/robust",
                      "seeds": "Purkinje/seed_ensembles"}.get(a.part, f"Purkinje/search_{a.part}")
    pre = a.pre = {"order": "order_test", "robust": "robust", "seeds": "seeds"}.get(a.part, f"search_{a.part}")
    os.makedirs(a.out, exist_ok=True)
    rep = os.path.join(a.out, f"{pre}_report.txt")
    if os.path.exists(rep) and not a.force:
        sys.exit(f"{rep} exists; use --force to overwrite or --out for another folder")
    if a.n1 < 8 or a.n2 < 2 or a.centers < 1 or a.workers < 1:
        sys.exit("--n1 >= 8, --n2 >= 2, --centers >= 1, --workers >= 1")
    asked, avail = a.workers, mem_available_gb()
    if a.part != "a" and avail is not None:      # each worker grows networks: keep the workers inside the memory
        a.workers = max(1, min(a.workers, int((avail - MEM_GB["base"]) / MEM_GB["worker"])))
    say(f"search_network.py (part {a.part})  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, vtk "
        f"{vtk.vtkVersion.GetVTKVersion()}; {a.workers} worker(s) of {os.cpu_count()} CPUs")
    if a.part != "a" and avail is not None:
        say(f"  memory available {avail:.1f} GB; needed about {MEM_GB['base']:g} GB + {MEM_GB['worker']:g} GB per worker"
            + (f"; --workers {asked} would not fit" if a.workers < asked else ""))
    PRM, BOXP = (PARAMS, BOX) if a.part == "a" else (PARAMS_B, BOX_B)
    info = dict(script=f"search_network.py (part {a.part})", date=time.strftime("%Y-%m-%d %H:%M:%S"),
                software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              vtk=vtk.vtkVersion.GetVTKVersion()),
                settings=dict(run=a.run, xml=a.xml, results=a.results, sites=a.sites, diag=a.diag, networks=a.networks,
                              seed=a.seed, coupling=a.coupling, beat=a.beat, n1=a.n1, n2=a.n2, centers=a.centers,
                              sample_seed=a.sample_seed, workers=a.workers, workers_asked=asked,
                              memory_available_gb=avail, fine_until_ms=a.fine_until,
                              coarse_step_ms=a.coarse_step, box=BOXP, check_E=CHECK_E, check_F_max=CHECK_F_MAX,
                              threshold_mV=vt.THRESHOLD_MV, part=a.part,
                              decimals=DECIMALS_B if a.part != "a" else None,
                              grown_mm=GROWN_MM if a.part != "a" else None,
                              rank=a.rank if a.part == "b" else "criteria",
                              search_a=a.search_a if a.part != "a" else None),
                sources=SOURCES, inputs={}, checks={})
    if a.part == "order":
        info["settings"].update(order_case=a.order_case, order_seeds=a.order_seeds, order_network=a.order_network,
                                order_rule=ORDER_RULE, make_purkinje=a.make_purkinje)
    if a.part == "robust":
        info["settings"].update(robust_seeds=a.robust_seeds, robust_reference=a.robust_reference,
                                robust_order_test=a.robust_order_test, boot=a.boot, boot_seed=ROBUST["boot_seed"],
                                make_purkinje=a.make_purkinje,
                                counted_as_zero="dropped, no QRS end, or a tree under 100 mm of cable")
    if a.part == "seeds":
        info["settings"].update(seeds_range=a.seeds_range, robust_reference=a.robust_reference,
                                seeds_robust=a.seeds_robust, seeds_check=a.seeds_check, boot=a.boot,
                                boot_seed=ROBUST["boot_seed"], make_purkinje=a.make_purkinje, rule=SEEDS_RULE,
                                counted_as_zero="dropped, no QRS end, or a tree under 100 mm of cable")

    # ---- 1. R28 (virtual_test.py, steps 1-4)
    say("\n1. R28's run, frames and model (virtual_test.py's code)")
    run, res_dir = a.run, os.path.join(a.run, a.results)
    xml_path = os.path.join(run, a.xml)
    xi = vt.parse_xml(xml_path)
    mesh_path = os.path.join(run, xi["mesh"])
    for k, p in (("xml", xml_path), ("mesh", mesh_path), ("sites", a.sites), ("diag", a.diag), ("coupling", a.coupling),
                 ("virtual_test.py", vt.__file__), ("search_network.py", os.path.abspath(__file__))):
        info["inputs"][k] = dict(path=p, md5=vt.md5(p))
    is_r28 = info["inputs"]["xml"]["md5"] == vt.R28_XML_MD5
    g = vt.read_vtu(mesh_path)
    P = vt.points_of(g)
    T = vt.cells_of(g, 4)
    dom = vtk_to_numpy(g.GetCellData().GetArray("DOMAIN_ID")).astype(np.int64)
    fib = vtk_to_numpy(g.GetCellData().GetArray("FIB_DIR")).astype(np.float64)
    del g
    El = np.array([np.loadtxt(os.path.join(run, f"{c}_coords.dat")) for c in "xyz"]).T
    D = [np.loadtxt(os.path.join(res_dir, f"ecglead_{k}.txt"), delimiter=",") for k in range(1, len(El) + 1)]
    t_file = D[0][:, 0]
    if len(El) != 10 or any(len(d) != len(t_file) or np.any(d[:, 0] != t_file) for d in D):
        sys.exit("expected 10 electrodes and ecglead files on one time grid")
    X_r28 = vt.to_leads(np.stack([d[:, 1] for d in D], 1))
    v0 = vt.initial_vm(run, xi)
    sites_csv = list(csv.DictReader(open(a.sites)))
    site_domain = {r["site"]: int(r["domain_id"]) for r in sites_csv}
    site_node = {r["site"]: int(r["node"]) for r in sites_csv}
    if sorted(site_domain) != sorted(SITES):
        sys.exit(f"{a.sites}: expected the sites {SITES}")
    mu = vt.Muscle(P, T, fib, El)
    del fib
    su = vt.Setup(mu, dom, xi, site_domain)
    say(f"  mesh {xi['mesh']}: {len(P):,} nodes, {len(T):,} tetrahedra; graph {len(mu.le):,} edges; R28's start times "
        + ", ".join(f"{s} {su.start[s]:g}" for s in SITES) + " ms")
    fr = vt.Frames(res_dir, xi["prefix"], xi["dt"], a.fine_until, a.coarse_step, P, v0, say)
    X_frames = vt.virtual_ecg(fr, mu.W, np.zeros(mu.n), t_file)
    qw = t_file <= a.fine_until
    cq = min(float(np.corrcoef(X_frames[qw, i], X_r28[qw, i])[0, 1]) for i in range(12))
    cb = min(float(np.corrcoef(X_frames[:, i], X_r28[:, i])[0, 1]) for i in range(12))
    okA = check("A", min(cq, cb) >= vt.CORR_MIN, f"R28's frames reproduce its ecglead files: lowest correlation "
                                                 f"{cq:.5f} (0-{a.fine_until:g} ms), {cb:.5f} (whole beat) >= {vt.CORR_MIN}")
    t_first = min(su.start.values())
    s_r28 = vt.score(t_file, X_r28, t_first)
    act = fr.activation()
    if is_r28:
        r = s_r28["rules"]
        L = vt.R28_LOGGED
        okC = all([abs(r["qrs_ms"] - L["qrs_ms"]) < 0.051, abs(r["qt_ms"] - L["qt_ms"]) < 0.051,
                   round(r["axis"]) == L["axis"], r["transition"] == L["transition"],
                   abs(r["v6_qR"] - L["v6_qR"]) < 0.0051, r["t_checks"] == L["t_checks"],
                   (not s_r28["why"]) == L["start_normal"], vt.first_text(s_r28["first"]) == L["first"],
                   all(abs(r["rs"][k] - L["rs"][k]) < 0.0051 for k in vt.CHEST)])
        check("C", okC, f"the run log's rules on R28's ecglead files give R28's logged values (QRS {L['qrs_ms']} ms, "
                        f"axis {L['axis']:g}, {L['first']})")
        okD = bool(abs(np.nanmax(act) - L["act_last"]) < 0.051 and abs(np.nanpercentile(act, 95) - L["act_p95"]) < 0.051)
        check("D", okD, f"R28's activation from its frames: last {np.nanmax(act):.1f} ms, 95% by "
                        f"{np.nanpercentile(act, 95):.1f} ms (logged {L['act_last']} and {L['act_p95']})")
    else:
        okC = okD = True
        say("  (not R28's XML: checks C and D are skipped)")
    th, a_base, rms = su.fit(act, lambda s_: None)
    vf, vt_ = (float(x) for x in np.exp(th[:2]))
    okB = check("B", rms <= vt.FIT_RMS_MAX, f"model of R28's set-up fitted to its activation: RMS {rms:.2f} ms <= "
                                            f"{vt.FIT_RMS_MAX} ms; muscle {vf:.3f} / {vt_:.3f} m/s along / across")
    info["checks"].update(A=dict(corr_qrs=cq, corr_beat=cb, passed=okA), B=dict(rms_ms=rms, vf=vf, vt=vt_, passed=okB),
                          C=dict(passed=bool(okC)), D=dict(passed=bool(okD)))
    if not (okA and okB and okC and okD):
        finish(a, info, t_start, stop="a check of R28's set-up failed")

    dg = vt.read_vtu(a.diag, point_arrays=("uvc_intraventricular", "septum_rv_face"), cell_arrays=())
    if np.abs(vt.points_of(dg) - P).max() > 1e-6:
        sys.exit(f"{a.diag}: nodes differ from the mesh")
    iv = vtk_to_numpy(dg.GetPointData().GetArray("uvc_intraventricular")).astype(np.float64)
    rvf = vtk_to_numpy(dg.GetPointData().GetArray("septum_rv_face")).astype(np.float64) > 0.5
    regions = dict(lv=np.sign(iv) == np.sign(iv[site_node["LV_sept"]]), rvf=rvf)

    # ---- the network
    say(f"\n2. The network (seed {a.seed}) and the coupling test")
    par = json.load(open(os.path.join(a.networks, "parameters.json")))
    net_dom = int(par["domains"]["network"])
    stim_start = {int(k): float(v) for k, v in par["domains"]["stimulus"].items()}
    rf = vtk.vtkXMLPolyDataReader()
    rf.SetFileName(os.path.join(a.networks, "endo_face.vtp"))
    rf.Update()
    face_xyz = vt.points_of(rf.GetOutput())
    face_node = vtk_to_numpy(rf.GetOutput().GetPointData().GetArray("GlobalNodeID")).astype(np.int64) - 1
    if np.abs(P[face_node] - face_xyz).max() > 1e-9:
        sys.exit("endo_face.vtp: coordinates differ from the mesh's nodes")
    folder = os.path.join(a.networks, f"seed{a.seed:02d}")
    need = ("purkinje.vtu", "purkinje_domain.dat", "purkinje_endnodes.txt")
    sums = {f: vt.md5(os.path.join(folder, f)) for f in need}
    info["inputs"]["network"] = dict(folder=folder, md5=sums)
    rec = json.load(open(os.path.join(folder, "network.json"))).get("files_md5", {})
    ok = check("network files", all(rec.get(f) == sums[f] for f in sums), "md5 of " + ", ".join(sums)
               + " as in network.json")
    net = vt.load_network(folder, net_dom, stim_start, face_xyz, face_node, {s: P[site_node[s]] for s in SITES})
    ok &= check("junctions", net["jdist"].max() <= 1e-6 and len(np.unique(net["jn"])) == len(net["jn"]),
                f"{len(net['ends'])} junctions, each on its own face node")
    miss = [s for s in SITES if net["root"].get(s) is None or not net["stim"].get(s)]
    ok &= check("roots", not miss, "five roots with stimulus elements" if not miss else "missing: " + ", ".join(miss))
    C = json.load(open(a.coupling))
    trees = {q["site"]: q for q in C["result"]["trees"]}
    pmj = float(C["result"]["junctions"]["delay_captured"]["median"])
    launch = {s: float(trees[s]["launch_ms"]) for s in SITES} if all(s in trees for s in SITES) else None
    ok &= check("coupling test", C["result"].get("verdict") == "PROCEED" and launch is not None and 0 < pmj < 15,
                f"{a.coupling}: verdict {C['result'].get('verdict')}; junction delay (median of "
                f"{C['result']['junctions']['captured']} captured junctions) {pmj:.2f} ms; launch "
                + (", ".join(f"{s} {launch[s]:.2f}" for s in SITES) if launch else "missing") + " ms")
    info["coupling"] = dict(junction_delay_ms=pmj, launch_ms=launch, date=C.get("date"))
    if not ok:
        finish(a, info, t_start, stop="a check of the network or the coupling test failed")
    say("  model: muscle without the stand-in at the fitted speeds; network at the searched speed; network to muscle "
        f"after {pmj:.2f} ms, muscle to network without delay; each tree from its root's stimulus elements at its "
        "start time plus its launch")

    STATE.update(mu=mu, net=net, vf=vf, vt=vt_, pmj=pmj, launch=launch, a_base=a_base, t_file=t_file,
                 regions=regions, net_dom=net_dom, stim_start=stim_start, face_xyz=face_xyz, face_node=face_node,
                 site_xyz={s: P[site_node[s]] for s in SITES}, seed=a.seed,
                 rank_complete=a.part == "b" and a.rank == "complete")
    if a.part != "a":
        ok = setup_b(a, info, par, xml_path, mesh_path)
        if not ok:
            finish(a, info, t_start, stop="part (b): make_purkinje.py's set-up does not match --networks")
    t0 = time.time()
    STATE["fe"] = FastECG(fr, mu.W)
    say(f"  fast virtual ECG prepared in {time.time() - t0:.0f} s")

    # ---- 3. checks E and F
    say(f"\n3. Check E (this model against your full beat, {a.beat}) and check F (fast ECG)")
    x_r28 = np.array([2.0, su.start["LV_sept"], su.start["LV_ant"], su.start["LV_post"],
                      su.start["RV_sept"] - min(su.start[s] for s in LV_SITES),
                      su.start["RV_mod"] - min(su.start[s] for s in LV_SITES)])
    ref = evaluate(x_r28, keep=True)
    t0 = time.time()
    X_slow = vt.virtual_ecg(fr, mu.W, ref["a_net"] - a_base, t_file)
    rel = float(max(np.abs(ref["X"][:, i] - X_slow[:, i]).max() / np.ptp(X_slow[:, i]) for i in range(12)))
    okF = check("F", rel <= CHECK_F_MAX, f"fast ECG against virtual_test.py's virtual_ecg: largest difference {rel:.1e} "
                                         f"of a lead's range <= {CHECK_F_MAX:g} ({time.time() - t0:.0f} s for virtual_ecg)")
    info["checks"]["F"] = dict(largest_relative_difference=rel, passed=okF)
    del X_slow
    say(f"  R28's timing, 2 m/s (this model): {line(ref)}")
    bdir = os.path.join(a.beat, "8-procs")
    X_beat = None
    if os.path.exists(os.path.join(bdir, "ecglead_1.txt")):
        DB = [np.loadtxt(os.path.join(bdir, f"ecglead_{k}.txt"), delimiter=",") for k in range(1, 11)]
        if not all(len(d) == len(t_file) and np.allclose(d[:, 0], t_file) for d in DB):
            sys.exit(f"{bdir}: the ecglead files are not on R28's time grid")
        X_beat = vt.to_leads(np.stack([d[:, 1] for d in DB], 1))
        s_beat = vt.score(t_file, X_beat, t_first)
        say(f"  your full beat:                  {vt.summary(s_beat)}")
        w = t_file <= CHECK_E["window_ms"]
        corr = [float(np.corrcoef(ref["X"][w, i], X_beat[w, i])[0, 1]) for i in range(12)]
        same = all(ref["crit"][k] == s_beat["crit"][k] for k in ref["crit"])
        dq = ref["rules"]["qrs_ms"] - s_beat["rules"]["qrs_ms"]
        detail = (f"the same pass and fail on the seven criteria: {same}; QRS {dq:+.1f} ms (within "
                  f"{CHECK_E['qrs_ms']:g}); lead correlation 0-{CHECK_E['window_ms']:g} ms median {np.median(corr):.3f} "
                  f"(>= {CHECK_E['median_corr']}), lowest {min(corr):.3f} ({vt.LEADS[int(np.argmin(corr))]})")
        actE = None
        av = os.path.join(a.beat, "beat_activation.vtu")
        if os.path.exists(av):
            gb = vt.read_vtu(av, point_arrays=("activation_ms",), cell_arrays=())
            dd, kk = cKDTree(vt.points_of(gb)).query(P)
            if dd.max() < 1e-6:
                diff = vtk_to_numpy(gb.GetPointData().GetArray("activation_ms")).astype(np.float64)[kk] - ref["a_net"]
                actE = dict(median=float(np.median(diff)), p5=float(np.percentile(diff, 5)),
                            p95=float(np.percentile(diff, 95)))
                detail += (f"; activation, full beat minus model: median {actE['median']:+.2f} ms (5-95% "
                           f"{actE['p5']:+.2f} to {actE['p95']:+.2f})")
            del gb
        okE = check("E", same and abs(dq) <= CHECK_E["qrs_ms"] and np.median(corr) >= CHECK_E["median_corr"], detail)
        info["checks"]["E"] = dict(same_criteria=bool(same), qrs_difference_ms=dq, corr=dict(zip(vt.LEADS, corr)),
                                   activation_difference_ms=actE, passed=okE)
    else:
        okE = check("E", False, f"no ecglead files in {bdir}")
        info["checks"]["E"] = dict(passed=False)
    if not (okE and okF):
        finish(a, info, t_start, stop="check E or F failed")

    # reference cases: R28's timing at 2, 3, 4 m/s
    refs = [ref] + [evaluate(np.r_[cv, x_r28[1:]]) for cv in (3.0, 4.0)]
    say("  R28's timing at 2 / 3 / 4 m/s (this model):")
    for c in refs:
        say(f"    {line(c)}")
    info["reference"] = [{k: v for k, v in c.items() if k not in ("X", "a_net")} for c in refs]

    if a.part == "order":                       # the growth-order test (docstring, steps 11 and 12)
        pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
        _, okG = check_g(a, info, pool, refs)
        if not okG:
            if pool:
                pool.terminate()
            finish(a, info, t_start, stop="check G failed")
        order_test(a, info, pool, t_start, t_file, X_r28)
        return
    if a.part == "robust":                      # the seed-robust search and A1 (docstring, steps 13-16)
        pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
        _, okG = check_g(a, info, pool, refs)
        if not okG:
            if pool:
                pool.terminate()
            finish(a, info, t_start, stop="check G failed")
        robust_search(a, info, pool, t_start, t_file, P, T)
        return
    if a.part == "seeds":                       # the two tuned set-ups on many seeds (docstring, step 17)
        pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
        _, okG = check_g(a, info, pool, refs)
        if not okG:
            if pool:
                pool.terminate()
            finish(a, info, t_start, stop="check G failed")
        seeds_run(a, info, pool, t_start)
        return

    # ---- 4. the search
    lo = np.array([BOXP[p][0] for p in PRM])
    hi = np.array([BOXP[p][1] for p in PRM])
    say("\n4. Search (" + "; ".join(f"{PARAM_TEXT[p]} {BOXP[p][0]:g}-{BOXP[p][1]:g}" for p in PRM) + ")")
    cases = []
    ctx = mp.get_context("fork")
    pool = ctx.Pool(a.workers) if a.workers > 1 else None
    fun = evaluate if a.part == "a" else evaluate_b
    prep = (lambda X: X) if a.part == "a" else quantize_b
    every = 32 if a.part == "a" else 16
    ref_b = None
    if a.part == "b":
        ref_b, okG = check_g(a, info, pool, refs)
        if not okG:
            if pool:
                pool.terminate()
            finish(a, info, t_start, stop="check G failed")

    def run_stage(stage, X):
        t_s = time.time()
        X = prep(X)
        it = pool.imap(fun, list(X), chunksize=1) if pool else map(fun, list(X))
        out = []
        for i, c in enumerate(it):
            c["stage"] = stage
            out.append(c)
            if (i + 1) % every == 0 or i + 1 == len(X):
                b = min(cases + out, key=rank_key)
                bd = "-" if b["distance"] is None else f"{b['distance']:.2f}"
                say(f"  stage {stage}: {i + 1} of {len(X)} cases, {time.time() - t_s:.0f} s; best so far {b['met']}/7, "
                    f"distance {bd}" + ("" if not STATE["rank_complete"] else
                                        "; every tree grown" if not starved(b) else "; trees stopped early"))
        cases.extend(out)
        cnt = np.bincount([c["met"] for c in out if not c.get("invalid")], minlength=8)
        nd = sum(1 for c in out if c.get("invalid"))
        say(f"  stage {stage}: criteria met " + ", ".join(f"{k}/7: {cnt[k]}" for k in range(8) if cnt[k])
            + (f"; {nd} dropped (network checks)" if nd else ""))
        return out

    def centres(k, frac_sep=0.1):
        chosen = []
        for c in sorted([c for c in cases if not c.get("invalid")], key=rank_key):
            u = (np.array(c["x"]) - lo) / (hi - lo)
            if all(np.max(np.abs(u - v)) >= frac_sep for v in chosen):
                chosen.append(u)
            if len(chosen) == k:
                break
        return [lo + u * (hi - lo) for u in chosen]

    stage1 = run_stage(1, lhs(a.n1, lo, hi, a.sample_seed))
    for stage, frac in ((2, 0.25), (3, 0.10)):
        Xs = []
        for i, c in enumerate(centres(a.centers)):
            l2 = np.maximum(lo, c - frac * (hi - lo))
            h2 = np.minimum(hi, c + frac * (hi - lo))
            Xs.append(lhs(a.n2, l2, h2, a.sample_seed + 100 * stage + i))
        run_stage(stage, np.concatenate(Xs))
    if pool:
        pool.close()
        pool.join()

    # ---- 5. results
    ranked = sorted([c for c in cases if c["distance"] is not None], key=rank_key)
    best = ranked[0]
    dropped = [c for c in cases if c.get("invalid")]
    say(f"\n5. Results: {len(cases)} cases" + (f", {len(dropped)} dropped (network checks)" if dropped else ""))
    for c in dropped[:5]:
        say(f"    dropped: {line(c)}")
    valid = [c for c in cases if not c.get("invalid")]
    cnt = np.bincount([c["met"] for c in valid], minlength=8)
    say("  criteria met: " + ", ".join(f"{k}/7: {cnt[k]}" for k in range(8) if cnt[k]))
    fails = {k: sum(not c["crit"].get(k, False) for c in valid) for k, _ in vt.CRITERIA}
    say("  cases failing each criterion: " + "; ".join(f"{d} {fails[k]}" for k, d in vt.CRITERIA))
    okc = [c for c in cases if c["distance"] is not None]
    rr = [c["rules"] for c in okc]
    tr = sorted({r["transition"] for r in rr}, key=lambda k: ["V1", "V2", "V3", "V4", "V5", "V6", "none"].index(k))
    reach = dict(qrs_ms=[min(r["qrs_ms"] for r in rr), max(r["qrs_ms"] for r in rr)],
                 axis=[min(r["axis"] for r in rr), max(r["axis"] for r in rr)],
                 rs_v1_lowest=min(r["rs"]["V1"] for r in rr), transitions=tr,
                 v6_qR_lowest=min(r["v6_qR"] for r in rr), t_checks_highest=max(r.get("t_checks") or 0 for r in rr),
                 start_findings_fewest=min(c["parts"]["start"] for c in okc))
    say(f"  range over all cases: QRS {reach['qrs_ms'][0]:.1f}-{reach['qrs_ms'][1]:.1f} ms; axis "
        f"{reach['axis'][0]:.0f} to {reach['axis'][1]:.0f} deg; R/S in V1 lowest {reach['rs_v1_lowest']:.2f}; "
        f"transitions {', '.join(tr)}; V6 q/R lowest {reach['v6_qR_lowest']:.2f}; T checks at most "
        f"{reach['t_checks_highest']}/9; QRS-start findings at fewest {reach['start_findings_fewest']:.0f}")
    if a.part == "b":
        gr = {s: np.array([c["network"]["first_grown_mm"][s] / c["x"][6 + i] for c in valid])
              for i, s in enumerate(SITES)}
        reach["first_grown_over_asked"] = {s: dict(median=float(np.median(v)), p5=float(np.percentile(v, 5)),
                                                   p95=float(np.percentile(v, 95))) for s, v in gr.items()}
        say("  first branch as grown / as asked (median, 5-95%): " + "; ".join(
            f"{s} {np.median(v):.2f} ({np.percentile(v, 5):.2f}-{np.percentile(v, 95):.2f})" for s, v in gr.items()))
    say("  the 10 best (" + ("every tree grown first, then " if STATE["rank_complete"] else "")
        + "criteria met, then distance):")
    for c in ranked[:10]:
        say(f"    stage {c['stage']}: {line(c)}")
    say(f"\n  best: {line(best)}")
    if a.part == "a":
        bx = evaluate(np.array(best["x"]), keep=True)
        base = refs[0]
        base_name = "R28's timing at 2 m/s"
    else:
        bx, okH, cmd = best_b(a, info, best)
        base = ref_b
        base_name = "part (a)'s best"
    failed = [d for k, d in vt.CRITERIA if not bx["crit"][k]]
    say("  failed: " + ("; ".join(failed) if failed else "none") + "; distance by criterion "
        + ", ".join(f"{k} {v:.2f}" for k, v in bx["parts"].items()))
    ac, ar = bx["activation"], base["activation"]
    say(f"  activation (model): last {ac['last']:.1f} ms ({base_name} {ar['last']:.1f}), 95% by "
        f"{ac['p95']:.1f} ({ar['p95']:.1f}), RV septal face median {ac['rv_septal_face_median']:.1f} "
        f"({ar['rv_septal_face_median']:.1f}), LV last {ac['lv_last']:.1f}, RV last {ac['rv_last']:.1f}; network "
        f"last {bx['network_last']:.1f} ms")
    r28_met = int(s_r28.get("met", 0))
    if a.part == "a":
        verdict = (f"the best case meets {bx['met']} of 7 criteria (R28's stand-in {r28_met} of 7; the full beat 2 of "
                   "7). " + (f"Speed and start times reach R28's {r28_met} of 7: a candidate for the next run (its "
                             "network conductivity calibrated first if the speed is not 2 m/s)." if bx["met"] >= r28_met
                             else f"Speed and start times inside the physiological timing do not reach R28's "
                                  f"{r28_met} of 7: part (b), the first branches, is needed (log.md section 15)."))
    else:
        allg = [c for c in ranked if not starved(c)]
        if STATE["rank_complete"]:
            other = min(ranked, key=crit_key)
            other = None if other is best or crit_key(other) == crit_key(best) else other
            o_title, o_sub, o_case, o_key = ("best by the criteria alone", "best_network_criteria",
                                             "Purkinje/case01_b_criteria", "best_criteria_alone")
        else:
            other = allg[0] if allg and allg[0] is not best else None
            o_title, o_sub, o_case, o_key = (f"best with every tree grown (at least {GROWN_MM:g} mm of cable each)",
                                             "best_network_all_trees", "Purkinje/case01_b_grown", "best_all_trees_grown")
        sv = starved(bx)
        top = max(bx["met"], other["met"] if other is not None else 0)
        verdict = (f"the best case meets {bx['met']} of 7 criteria (part (a)'s best {base['met']} of 7; R28's stand-in "
                   f"{r28_met} of 7). {len(allg)} of {len(ranked)} cases have every tree grown (at least {GROWN_MM:g} "
                   "mm of cable each); " + (f"the best case's {' and '.join(sv)} tree{'s' if len(sv) > 1 else ''} "
                                            "stopped early." if sv else "the best case's trees all grew."))
        if other is not None:
            verdict += f" The {o_title} meets {other['met']} of 7 (below)."
        verdict += (f" A case reaches R28's {r28_met} of 7: a candidate for the next run, after its network is written "
                    "and checked and its conductivity calibrated." if top >= r28_met else
                    f" No case reaches R28's {r28_met} of 7 with first branches, speed and start times inside these "
                    "ranges (log.md section 16).")
    say(f"  {verdict}")
    gx = None
    if a.part == "b":
        say(f"  the best network, as make_purkinje.py writes it: {os.path.join(a.out, 'best_network')}; to write it "
            f"for a run:\n    {cmd}")
        say("  start times for the run: " + ", ".join(f"{s} {bx['start'][s]:.1f} ms" for s in SITES)
            + f"; network speed {bx['cv']:.2f} m/s")
        if other is not None:
            say(f"\n  {o_title} (number {ranked.index(other) + 1} of the ranking): {line(other)}")
            gx, okH2, cmd2 = best_b(a, info, other, o_sub, "H2", f"the {o_title}", o_case)
            failed2 = [d for k, d in vt.CRITERIA if not gx["crit"][k]]
            say("  failed: " + ("; ".join(failed2) if failed2 else "none") + "; distance by criterion "
                + ", ".join(f"{k} {v:.2f}" for k, v in gx["parts"].items()))
            say(f"  its network, as make_purkinje.py writes it: {os.path.join(a.out, o_sub)}; to write it for a run:"
                f"\n    {cmd2}")
            say("  start times for the run: " + ", ".join(f"{s} {gx['start'][s]:.1f} ms" for s in SITES)
                + f"; network speed {gx['cv']:.2f} m/s")

    # sensitivity over stage 1
    say("\n6. Sensitivity over stage 1 (partial rank correlation; * p < 0.01; - a result that does not vary, or fewer "
        "cases than parameters + 2)")
    ok1 = [c for c in stage1 if c["distance"] is not None]
    Pm = np.array([c["x"] for c in ok1])
    outs = [("QRS (ms)", [c["rules"]["qrs_ms"] for c in ok1]),
            ("axis outside the range (deg)", [30 * c["parts"]["axis"] for c in ok1]),
            ("log2 R/S V1", [np.log2(max(c["rules"]["rs"]["V1"], 1e-6)) for c in ok1]),
            ("transition (lead number)", [(["V1", "V2", "V3", "V4", "V5", "V6", "none"].index(c["rules"]["transition"])
                                           + 1) for c in ok1]),
            ("V6 q/R", [c["rules"]["v6_qR"] for c in ok1]),
            ("failed T checks", [c["parts"]["t"] for c in ok1]),
            ("QRS-start findings", [c["parts"]["start"] for c in ok1]),
            ("criteria met", [c["met"] for c in ok1]),
            ("distance", [c["distance"] for c in ok1])]
    if a.part == "b":
        outs.append((f"trees under {GROWN_MM:g} mm of cable", [len(starved(c)) for c in ok1]))
    sens = {}
    for name, y in outs:
        res = prcc(Pm, np.asarray(y, dtype=np.float64))
        sens[name] = {p: dict(prcc=r, p=pv) for p, (r, pv) in zip(PRM, res)}
    cell = lambda r, pv: "     -  " if r != r else f"{r:+7.2f}{'*' if pv < 0.01 else ' '}"
    short = ["QRS", "axis", "R/S V1", "trans", "V6 q/R", "T fail", "start", "met", "dist", "stopped"][:len(outs)]
    say("  " + f"{'parameter':38s}" + "".join(f"{h:>8s}" for h in short))
    for p in PRM:
        say("  " + f"{PARAM_TEXT[p]:38s}" + "".join(cell(sens[n][p]["prcc"], sens[n][p]["p"]) for n, _ in outs))
    info["sensitivity_stage1"] = sens

    # ---- outputs
    hdr = (["stage"] + [PARAM_TEXT[p] for p in PRM] + [f"{s} start (ms)" for s in SITES]
           + ["criteria met", "distance", "QRS (ms)", "QRS onset (ms)", "QRS end (ms)", "axis (deg)"]
           + [f"R/S {k}" for k in vt.CHEST] + ["transition", "V6 q/R", "T checks", "T not normal", "QT (ms)",
                                                 "QRS start", "QRS-start findings", "criteria failed",
                                                 "last activation (ms)", "RV septal face median (ms)"]
           + (["network nodes", "junctions"] + [f"{s} first branch grown (mm)" for s in SITES]
              + [f"{s} cable (mm)" for s in SITES] + [f"trees under {GROWN_MM:g} mm", "dropped"]
              if a.part == "b" else []))
    with open(os.path.join(a.out, f"{pre}_cases.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(hdr)
        for c in cases:
            r = c["rules"]
            row = [c["stage"]] + [round(v, 4) for v in c["x"]] + [round(c["start"][s], 4) for s in SITES]
            if c.get("invalid"):
                wr.writerow(row + [""] * (len(hdr) - len(row) - 1) + [c["invalid"]])
                continue
            nb = ([c["network"]["nodes"], c["network"]["junctions"]]
                  + [round(c["network"]["first_grown_mm"][s], 2) for s in SITES]
                  + [round(c["network"]["per_site"][s]["cable_mm"], 1) for s in SITES] + [len(starved(c)), ""]
                  if a.part == "b" else [])
            if r.get("qrs_off") is None:
                wr.writerow(row + [c["met"], "", "QRS end not found"] + [""] * (len(hdr) - len(row) - 3 - len(nb)) + nb)
                continue
            wr.writerow(row + [c["met"], round(c["distance"], 3 if a.part == "a" else 6), round(r["qrs_ms"], 1),
                               round(r["qrs_on"], 1),
                               round(r["qrs_off"], 1), round(r["axis"], 1)]
                        + [round(r["rs"][k], 3) for k in vt.CHEST]
                        + [r["transition"], round(r["v6_qR"], 3), r.get("t_checks"), ", ".join(vt.t_failed(r)),
                           round(r["qt_ms"], 1) if r.get("qt_ms") is not None else "", vt.first_text(c["first"]),
                           "; ".join(c["why"]), "; ".join(d for k, d in vt.CRITERIA if not c["crit"][k]),
                           round(c["activation"]["last"], 1), round(c["activation"]["rv_septal_face_median"], 1)]
                        + nb)
    keep_out = ("X", "a_net", "net")
    info["result"] = dict(n_cases=len(cases), n_dropped=len(dropped),
                          criteria_met_counts={str(k): int(cnt[k]) for k in range(8)},
                          failing=fails, range_over_cases=reach, verdict=verdict,
                          best={k: v for k, v in bx.items() if k not in keep_out},
                          top10=[{k: v for k, v in c.items() if k not in keep_out} for c in ranked[:10]])
    if a.part == "b":
        info["result"].update(make_purkinje_command=cmd, check_H=okH,
                              reference={k: v for k, v in base.items() if k not in keep_out},
                              rank=a.rank, grown_mm=GROWN_MM, n_all_trees_grown=len(allg))
        if gx is not None:
            info["result"]["other"] = dict(title=o_title, folder=o_sub, key=o_key, make_purkinje_command=cmd2,
                                           check_H2=okH2,
                                           case={k: v for k, v in gx.items() if k not in keep_out})
    bkey = "r28_timing_2mps" if a.part == "a" else "part_a_best"
    extra = {} if gx is None else {o_key: gx["X"], f"x_{o_key}": np.array(gx["x"])}
    np.savez_compressed(os.path.join(a.out, f"{pre}_best_ecg.npz"), t=t_file, leads=np.array(vt.LEADS),
                        best=bx["X"], **{bkey: base["X"]}, x=np.array(bx["x"]), params=np.array(PRM), **extra)
    say(f"  wrote {pre}_best_ecg.npz (12 leads of the best case" + (f", of the {o_title}" if extra else "")
        + f" and of {base_name})")
    if not a.no_png:
        save_png(os.path.join(a.out, f"{pre}_ecg.png"), t_file, bx, X_beat, X_r28, a.seed, a.part)
        say(f"  wrote {pre}_ecg.png")
    if not a.no_vtu:
        names = (("best_ms", "R28_timing_2mps_ms", "best_minus_R28_timing_ms") if a.part == "a" else
                 ("best_ms", "part_a_best_ms", "best_minus_part_a_best_ms"))
        arrs = [(names[0], bx["a_net"]), (names[1], base["a_net"]), (names[2], bx["a_net"] - base["a_net"])]
        if gx is not None:
            names += (f"{o_key}_ms",)
            arrs.append((names[-1], gx["a_net"]))
        vt.save_activation_vtu(os.path.join(a.out, f"{pre}_activation.vtu"), P, T, arrs)
        say(f"  wrote {pre}_activation.vtu (ParaView: colour by " + ", ".join(names) + ")")
    finish(a, info, t_start)


def save_png(path, t, bx, X_beat, X_r28, seed, part="a"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = bx["start"]
    title = (f"Search ({part}), seed {seed}: best case {bx['met']} of 7 | {bx['cv']:.2f} m/s; LV_sept {st['LV_sept']:.1f}, "
             f"LV_ant {st['LV_ant']:.1f}, LV_post {st['LV_post']:.1f}, RV_sept {st['RV_sept']:.1f}, RV_mod "
             f"{st['RV_mod']:.1f} ms")
    if part == "b":
        title += "\nfirst branches: " + ", ".join(f"{s} {bx['x'][6 + i]:.1f} mm {bx['x'][11 + i]:+.1f} deg"
                                                   for i, s in enumerate(SITES))
    pairs = [("I", "V1"), ("II", "V2"), ("III", "V3"), ("aVR", "V4"), ("aVL", "V5"), ("aVF", "V6")]
    fig, axs = plt.subplots(6, 2, figsize=(16, 13), sharex=True)
    for i, pr in enumerate(pairs):
        for j, lead in enumerate(pr):
            ax = axs[i, j]
            k = vt.LEADS.index(lead)
            ax.plot(t, X_r28[:, k], color="#9a9a9a", lw=1.0, label="R28 (stand-in)")
            if X_beat is not None:
                ax.plot(t, X_beat[:, k], color="#2a6fbb", lw=1.2, ls="--", label="your full beat (seed 1, R28's timing, 2 m/s)")
            ax.plot(t, bx["X"][:, k], color="#000000", lw=1.3, label="best case (virtual)")
            ax.axhline(0, color="#c8c8c8", lw=0.6, zorder=0)
            ax.set_ylabel(lead, rotation=0, labelpad=18, fontsize=11, fontweight="bold")
            ax.grid(alpha=0.25)
            ax.set_xlim(t[0], t[-1])
            if i == 5:
                ax.set_xlabel("Time (ms)")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if part == "b" else 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return str(o)


def finish(a, info, t_start, stop=None):
    if stop:
        say(f"\nSTOPPED: {stop}")
    info["failed"] = vt.FAILED
    info["seconds"] = time.time() - t_start
    end = ("all checks passed" if not vt.FAILED and not stop else
           ("FAILED: " + ", ".join(vt.FAILED) if vt.FAILED else "stopped"))
    say(f"\n{end} ({info['seconds'] / 60:.1f} min)")
    with open(os.path.join(a.out, f"{a.pre}.json"), "w") as f:
        json.dump(info, f, indent=1, default=jsonable)
    with open(os.path.join(a.out, f"{a.pre}_report.txt"), "w") as f:
        f.write("\n".join(vt.LINES) + "\n")
    sys.exit(0 if not vt.FAILED and not stop else 1)


if __name__ == "__main__":
    main()
