"""
tp06_cell.py -- the ten Tusscher-Panfilov 2006 (TP06) ventricular cell, ported line for line from svMultiPhysics'
Code/Source/solver/physics/electrophysiology/src/IonicModelTTP.cpp (main, commit 82b6431), vectorised over cells with
numpy (log.md section 21, cells and cables; section 23, initial state). Parameters are read from the runs' TTP XML
files. Time step as the solver's forward Euler (IonicModel::integ_fe): f from the old state, the gates advanced by the
Rush-Larsen exponential update, then X += dt * f. Units: mV, ms, pA/pF, mM.
Checked against the solver's own unit-test reference (tests/unitTests/reference_data/ionic_ttp_endo_trajectory.csv,
an independent CellML-derived driver: dt 0.005 ms, -52 pA/pF at 10-11 ms, 120,000 steps): every one of the 19
variables at its 20 rows within the unit test's tolerance, 1e-10 x (1 + |value|); limit_cycle.py repeats the check.
"""
import re
import xml.etree.ElementTree as ET

import numpy as np

STATE = ["V", "K_i", "Na_i", "Ca_i", "Ca_ss", "Ca_sr", "R_bar"]
GATES = ["x_r1_rectifier", "x_r2_rectifier", "x_s_rectifier", "m_fast_Na", "h_fast_Na", "j_fast_Na", "d_slow_in",
         "f_slow_in", "f2_slow_in", "fcass_slow_in", "s_out", "r_out"]
ZONES = {"epicardium": 1, "endocardium": 2, "myocardium": 3}


def read_params(path, **override):
    root = ET.parse(path).getroot()
    zone = root.find("Myocardial_zone").text.strip()
    t = root.find("TTP")
    p = {c.tag: float(c.text) for c in t if c.text and c.text.strip() and c.tag not in
         ("Initial_states", "Initial_gating_variables")}
    x0 = {c.tag: float(c.text) for c in t.find("Initial_states")}
    g0 = {c.tag: float(c.text) for c in t.find("Initial_gating_variables")}
    p.update(override)
    return p, ZONES[zone], np.array([x0[k] for k in STATE]), np.array([g0[k] for k in GATES])


def update_g(zone, dt, X, G):
    V, Ca_ss = X[0], X[4]
    xr1, xr2, xs, m, h, j, d, f, f2, fcass, s, r = G
    ex = np.exp
    out = np.empty_like(G)
    xr1i = 1 / (1 + ex(-(26 + V) / 7)); a = 450 / (1 + ex(-(45 + V) / 10)); b = 6 / (1 + ex((30 + V) / 11.5))
    out[0] = xr1i - (xr1i - xr1) * ex(-dt / (a * b))
    xr2i = 1 / (1 + ex((88 + V) / 24)); a = 3 / (1 + ex(-(60 + V) / 20)); b = 1.12 / (1 + ex(-(60 - V) / 20))
    out[1] = xr2i - (xr2i - xr2) * ex(-dt / (a * b))
    xsi = 1 / (1 + ex(-(5 + V) / 14)); a = 1400 / np.sqrt(1 + ex((5 - V) / 6)); b = 1 / (1 + ex((V - 35) / 15))
    out[2] = xsi - (xsi - xs) * ex(-dt / (a * b + 80))
    mi = 1 / (1 + ex(-(56.86 + V) / 9.03)) ** 2
    a = 1 / (1 + ex(-(60 + V) / 5)); b = 0.1 / (1 + ex((35 + V) / 5)) + 0.1 / (1 + ex((V - 50) / 200))
    out[3] = mi - (mi - m) * ex(-dt / (a * b))
    hi = 1 / (1 + ex((71.55 + V) / 7.43)) ** 2
    hi_v = V >= -40
    ah = np.where(hi_v, 0.0, 5.7e-2 * ex(-(80 + V) / 6.8))
    bh = np.where(hi_v, 0.77 / (0.13 * (1 + ex(-(10.66 + V) / 11.1))), 2.7 * ex(0.079 * V) + 310000 * ex(0.3485 * V))
    out[4] = hi - (hi - h) * ex(-dt * (ah + bh))
    aj = np.where(hi_v, 0.0, -(25428 * ex(0.2444 * V) + 6.948e-6 * ex(-0.04391 * V)) * (V + 37.78)
                  / (1 + ex(0.311 * (79.23 + V))))
    bj = np.where(hi_v, 0.6 * ex(5.7e-2 * V) / (1 + ex(-0.1 * (V + 32))),
                  0.02424 * ex(-0.01052 * V) / (1 + ex(-0.1378 * (40.14 + V))))
    out[5] = hi - (hi - j) * ex(-dt * (aj + bj))
    di = 1 / (1 + ex(-(8 + V) / 7.5))
    tau = (1.4 / (1 + ex(-(35 + V) / 13)) + 0.25) * (1.4 / (1 + ex((5 + V) / 5))) + 1 / (1 + ex((50 - V) / 20))
    out[6] = di - (di - d) * ex(-dt / tau)
    fi = 1 / (1 + ex((20 + V) / 7))
    tau = 1102.5 * ex(-(V + 27) ** 2 / 225) + 200 / (1 + ex((13 - V) / 10)) + 180 / (1 + ex((30 + V) / 10)) + 20
    out[7] = fi - (fi - f) * ex(-dt / tau)
    f2i = 0.67 / (1 + ex((35 + V) / 7)) + 0.33
    tau = 562 * ex(-(27 + V) ** 2 / 240) + 31 / (1 + ex((25 - V) / 10)) + 80 / (1 + ex((30 + V) / 10))
    out[8] = f2i - (f2i - f2) * ex(-dt / tau)
    c = 1 / (1 + (Ca_ss / 0.05) ** 2)
    out[9] = (0.6 * c + 0.4) - ((0.6 * c + 0.4) - fcass) * ex(-dt / (80 * c + 2))
    if zone in (1, 3):
        si = 1 / (1 + ex((20 + V) / 5))
        tau = 85 * ex(-(V + 45) ** 2 / 320) + 5 / (1 + ex((V - 20) / 5)) + 3
    else:
        si = 1 / (1 + ex((28 + V) / 5))
        tau = 1000 * ex(-(V + 67) ** 2 / 1000) + 8
    out[10] = si - (si - s) * ex(-dt / tau)
    ri = 1 / (1 + ex((20 - V) / 6)); tau = 9.5 * ex(-(V + 40) ** 2 / 1800) + 0.8
    out[11] = ri - (ri - r) * ex(-dt / tau)
    return out


def currents(p, X, G):
    V, K_i, Na_i, Ca_i, Ca_ss, Ca_sr, R_bar = X
    xr1, xr2, xs, m, h, j, d, f, f2, fcass, s, r = G
    ex, lg = np.exp, np.log
    RT = p["Rc"] * p["Tc"] / p["Fc"]
    E_K = RT * lg(p["K_o"] / K_i); E_Na = RT * lg(p["Na_o"] / Na_i); E_Ca = 0.5 * RT * lg(p["Ca_o"] / Ca_i)
    E_Ks = RT * lg((p["K_o"] + p["p_KNa"] * p["Na_o"]) / (K_i + p["p_KNa"] * Na_i))
    sq5 = np.sqrt(p["K_o"] / 5.4)
    c = {}
    c["I_Na"] = p["G_Na"] * m ** 3 * h * j * (V - E_Na)
    c["I_to"] = p["G_to"] * r * s * (V - E_K)
    a = 0.1 / (1 + ex(0.06 * (V - E_K - 200)))
    b = (3 * ex(2e-4 * (V - E_K + 100)) + ex(0.1 * (V - E_K - 10))) / (1 + ex(-0.5 * (V - E_K)))
    c["I_K1"] = p["G_K1"] * sq5 * a / (a + b) * (V - E_K)
    c["I_Kr"] = p["G_Kr"] * sq5 * xr1 * xr2 * (V - E_K)
    c["I_Ks"] = p["G_Ks"] * xs ** 2 * (V - E_Ks)
    a = 2 * (V - 15) / RT
    c["I_CaL"] = p["G_CaL"] * d * f * f2 * fcass * 2 * a * p["Fc"] * (0.25 * Ca_ss * ex(a) - p["Ca_o"]) / (ex(a) - 1)
    e1 = ex(p["gamma"] * V / RT); e2 = ex((p["gamma"] - 1) * V / RT)
    c["I_NaCa"] = p["K_NaCa"] * (e1 * Na_i ** 3 * p["Ca_o"] - e2 * p["Na_o"] ** 3 * Ca_i * p["alpha"]) / (
        (p["K_mNai"] ** 3 + p["Na_o"] ** 3) * (p["K_mCa"] + p["Ca_o"]) * (1 + p["K_sat"] * e2))
    c["I_NaK"] = p["p_NaK"] * p["K_o"] * Na_i / ((p["K_o"] + p["K_mK"]) * (Na_i + p["K_mNa"]) *
                                                  (1 + 0.1245 * ex(-0.1 * V / RT) + 0.0353 * ex(-V / RT)))
    c["I_pCa"] = p["G_pCa"] * Ca_i / (p["K_pCa"] + Ca_i)
    c["I_pK"] = p["G_pK"] * (V - E_K) / (1 + ex((25 - V) / 5.98))
    c["I_bCa"] = p["G_bCa"] * (V - E_Ca)
    c["I_bNa"] = p["G_bNa"] * (V - E_Na)
    return c, dict(E_K=E_K, E_Na=E_Na, E_Ca=E_Ca, E_Ks=E_Ks)


def getf(p, X, G, I_stim):
    V, K_i, Na_i, Ca_i, Ca_ss, Ca_sr, R_bar = X
    c, _ = currents(p, X, G)
    k_casr = p["max_sr"] - (p["max_sr"] - p["min_sr"]) / (1 + (p["EC"] / Ca_sr) ** 2)
    I_leak = p["V_leak"] * (Ca_sr - Ca_i)
    I_up = p["Vmax_up"] / (1 + (p["K_up"] / Ca_i) ** 2)
    k1 = p["k1p"] / k_casr
    O = k1 * R_bar * Ca_ss ** 2 / (p["k3"] + k1 * Ca_ss ** 2)
    I_rel = p["V_rel"] * O * (Ca_sr - Ca_ss)
    I_xfer = p["V_xfer"] * (Ca_ss - Ca_i)
    Cm, V_c, Fc, V_sr, V_ss = p["Cm"], p["V_c"], p["Fc"], p["V_sr"], p["V_ss"]
    dX = np.empty_like(X)
    I_ion = sum(c[k] for k in ("I_Na", "I_to", "I_K1", "I_Kr", "I_Ks", "I_CaL", "I_NaCa", "I_NaK", "I_pCa", "I_pK",
                                "I_bCa", "I_bNa"))
    dX[0] = -(I_ion + I_stim)
    dX[1] = -(Cm / (V_c * Fc)) * (c["I_K1"] + c["I_to"] + c["I_Kr"] + c["I_Ks"] + c["I_pK"] - 2 * c["I_NaK"] + I_stim)
    dX[2] = -(Cm / (V_c * Fc)) * (c["I_Na"] + c["I_bNa"] + 3 * (c["I_NaK"] + c["I_NaCa"]))
    n1 = (I_leak - I_up) * V_sr / V_c + I_xfer
    n2 = -(Cm / (V_c * Fc)) * (c["I_bCa"] + c["I_pCa"] - 2 * c["I_NaCa"]) / 2
    dX[3] = (n1 + n2) / (1 + p["K_bufc"] * p["Buf_c"] / (Ca_i + p["K_bufc"]) ** 2)
    dX[4] = ((-c["I_CaL"] * Cm / (2 * Fc) + I_rel * V_sr - V_c * I_xfer) / V_ss) / (
        1 + p["K_bufss"] * p["Buf_ss"] / (Ca_ss + p["K_bufss"]) ** 2)
    dX[5] = (I_up - I_leak - I_rel) / (1 + p["K_bufsr"] * p["Buf_sr"] / (Ca_sr + p["K_bufsr"]) ** 2)
    dX[6] = -p["k2p"] * k_casr * Ca_ss * R_bar + p["k4"] * (1 - R_bar)
    return dX, c


def step(p, zone, X, G, dt, I_stim):
    """one forward Euler step as IonicModel::integ_fe"""
    f, c = getf(p, X, G, I_stim)
    G = update_g(zone, dt, X, G)
    return X + dt * f, G, c
