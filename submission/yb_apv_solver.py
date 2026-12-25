#!/usr/bin/env python3
"""Pure Python 3 stdlib relativistic atomic parity violation solver & audit for PC-1828 (Yb, Z=70).

Upgrades the archive non-relativistic screened-Schrodinger toy model (solve.py, shared wrapper
with PC-4911 Cs) to:
  1. Exact analytic Z=1 Hydrogen 1s-2p-2s benchmarks and explicit audit of solve.py's
     omitted +2 u_s u_p / r contact-operator term (ratio +1/3 in the same operator ordering,
     with no sign flip) and one-sided r_0=h gradient error (+50% for u_p ~ r^2).
  2. Exact logarithmic-grid RK4 radial Dirac-Coulomb solver verified against the analytical
     Sommerfeld formula for Z=1 and Z=70 (1s_{1/2}, 2s_{1/2}, 2p_{1/2}).
  3. Two-parameter Fermi (2pF) finite nuclear charge distribution and electrostatic potential
     for the even Yb isotopic chain A = 168, 170, 172, 174, 176 (Angeli & Marinova 2013).
  4. Exact finite-nucleus Uehling vacuum polarization potential (K_3 / K_2 quadrature),
     verified against the point-nucleus K_2(2 r / alpha) limit.
  5. Green-Sellin-Zachor (GSZ) effective single-valence Dirac potentials calibrated to NIST
     Yb II (Z_c=2, 6s_{1/2}, 5d_{3/2}, 6p_{1/2}, 6p_{3/2}) and Yb I (Z_c=1, effective comparison).
  6. Exact O(N) Dirac-Sternheimer radial Green's function solver (zero basis truncation error;
     includes bound states, positive-energy continuum, and negative-energy Dirac sea) compared
     against auto-bracketed explicit bound-state sum-over-states (n_p = 2..10) and verified by
     Wronskian constancy and differential residual.
  7. Exact relativistic enhancement factor K_r (comparing Z=70 Dirac to the alpha->alpha/100
     non-relativistic limit on the identical GSZ potential and Fermi nucleus) and analytic
     Bouchiat-Bouchiat R_rel.
  8. Direct nuclear-interior weak overlap factors q_n, q_p, neutron-skin sensitivity
     d(ln |E_PV|) / d(Delta r_np), isotopic ratios E_PV(A)/E_PV(174) compared with
     Antypas et al. (2019), and atomic-model cancellation check.
  9. Sub-percent uncertainty budget for neutral Yb I k_PV (explicitly disclosing that this
     is a partial result: single-valence Dirac+Sternheimer+nuclear-ratio benchmark, not a
     full two-valence CI+MBPT+all-order QED calculation of neutral Yb I 6s^2 1S_0 -> 5d6s 3D_1).

Zero third-party dependencies. Deterministic output (no RNG, no wall-clock timestamps).
"""

import hashlib
import json
import math
import os

# Fundamental physical constants (CODATA 2018 / PDG)
ALPHA = 1.0 / 137.035999084
C_LIGHT = 1.0 / ALPHA
ME_GEV = 0.51099895000e-3
GF_GEV2 = 1.1663787e-5
GF_AU = GF_GEV2 * (ME_GEV ** 2) * ALPHA          # ~2.222516e-14 Hartree * a_0^3
FM_TO_A0 = 1.0e-15 / 5.29177210903e-11           # 1 fm in Bohr radii
HA_TO_CM1 = 219474.63136320
Z_YB = 70
T_SKIN_DEFAULT_FM = 2.30
A_FERMI_DEFAULT_FM = T_SKIN_DEFAULT_FM / (4.0 * math.log(3.0))
SIN2_THETA_W_0 = 0.23867                         # Erler & Ramsey-Musolf (2005), PRD 72, 073003

# Angeli & Marinova (2013), ADNDT 99, 69-95: experimental rms nuclear charge radii (fm)
YB_ISOTOPES = [
    {"A": 168, "N": 98,  "r_ch_fm": 5.2702},
    {"A": 170, "N": 100, "r_ch_fm": 5.2853},
    {"A": 172, "N": 102, "r_ch_fm": 5.2995},
    {"A": 174, "N": 104, "r_ch_fm": 5.3108},
    {"A": 176, "N": 106, "r_ch_fm": 5.3215},
]

# Antypas et al. (2019), Nat. Phys. 15, 120-123 / PRA 100, 012503:
# zeta/beta (mV/cm) with total (stat in parens, common syst 0.06 mV/cm)
ANTYPAS_2019 = {
    170: {"zeta_over_beta": -22.81, "stat": 0.22, "syst": 0.06},
    172: {"zeta_over_beta": -23.24, "stat": 0.10, "syst": 0.06},
    174: {"zeta_over_beta": -23.89, "stat": 0.11, "syst": 0.06},
    176: {"zeta_over_beta": -24.12, "stat": 0.10, "syst": 0.06},
}

# NIST Atomic Spectra Database energies (cm^-1)
NIST_YB2_IP_CM1 = 98207.0
NIST_YB2_LEVELS = {
    "6s_1/2": -NIST_YB2_IP_CM1 / HA_TO_CM1,
    "5d_3/2": -(NIST_YB2_IP_CM1 - 22960.80) / HA_TO_CM1,
    "5d_5/2": -(NIST_YB2_IP_CM1 - 24332.69) / HA_TO_CM1,
    "6p_1/2": -(NIST_YB2_IP_CM1 - 27061.82) / HA_TO_CM1,
    "6p_3/2": -(NIST_YB2_IP_CM1 - 30392.23) / HA_TO_CM1,
}
NIST_YB1_IP_CM1 = 50443.2
NIST_YB1_LEVELS = {
    "6s2_1S0":   -NIST_YB1_IP_CM1 / HA_TO_CM1,
    "5d6s_3D1":  -(NIST_YB1_IP_CM1 - 24489.102) / HA_TO_CM1,
    "6s6p_3P1":  -(NIST_YB1_IP_CM1 - 17992.007) / HA_TO_CM1,
    "6s6p_1P1":  -(NIST_YB1_IP_CM1 - 25068.222) / HA_TO_CM1,
    "4f13_5d6s2": -(NIST_YB1_IP_CM1 - 28857.014) / HA_TO_CM1,
}


def exact_dirac_coulomb_energy(Z, n, kappa, alpha=ALPHA):
    """Analytical Sommerfeld Dirac-Coulomb bound-state energy E = eps - m c^2 (Hartree)."""
    c = 1.0 / alpha
    gam = math.sqrt(kappa * kappa - (Z * alpha) ** 2)
    denom = n - abs(kappa) + gam
    return c * c * (1.0 / math.sqrt(1.0 + (Z * alpha / denom) ** 2) - 1.0)


def fermi_c_from_rms(r_rms_fm, a_fm=A_FERMI_DEFAULT_FM):
    """Solve for the 2pF half-density radius c (fm) reproducing exact rms radius r_rms_fm."""
    def rms_of_c(c):
        rmax = c + 28.0 * a_fm
        n = 800
        dr = rmax / n
        i2 = 0.0
        i4 = 0.0
        for i in range(n + 1):
            r = i * dr
            w = 0.5 if (i == 0 or i == n) else 1.0
            x = (r - c) / a_fm
            f = 0.0 if x > 80.0 else 1.0 / (1.0 + math.exp(x))
            r2 = r * r
            i2 += w * r2 * f
            i4 += w * r2 * r2 * f
        return math.sqrt(i4 / i2)

    lo, hi = 0.4 * r_rms_fm, 1.6 * r_rms_fm
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if rms_of_c(mid) < r_rms_fm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_log_grid(rmin, rmax, N):
    """Uniform grid in t = ln(r) storing 2N+1 points so RK4 midpoints sit on grid entries."""
    M = 2 * N
    dt_h = math.log(rmax / rmin) / M
    t_h = [math.log(rmin) + i * dt_h for i in range(M + 1)]
    r_h = [math.exp(x) for x in t_h]
    return r_h, 2.0 * dt_h, N


def build_fermi_potential_and_density(c_a0, a_a0, r_h):
    """Return unit-charge nuclear potential V_nuc(r) and normalized 3D density rho_3d(r)
    (with int 4 pi r^2 rho_3d(r) dr = 1), plus numerical rms radius check (in a_0)."""
    rmax = c_a0 + 30.0 * a_a0
    nf = 2000
    dr = rmax / nf
    rf = [i * dr for i in range(nf + 1)]
    ff = [0.0 if (r - c_a0) / a_a0 > 80.0 else 1.0 / (1.0 + math.exp((r - c_a0) / a_a0)) for r in rf]
    cum2 = [0.0] * (nf + 1)
    cum1 = [0.0] * (nf + 1)
    cum4 = [0.0] * (nf + 1)
    for i in range(1, nf + 1):
        r0, r1 = rf[i - 1], rf[i]
        cum1[i] = cum1[i - 1] + 0.5 * dr * (r0 * ff[i - 1] + r1 * ff[i])
        cum2[i] = cum2[i - 1] + 0.5 * dr * (r0 * r0 * ff[i - 1] + r1 * r1 * ff[i])
        cum4[i] = cum4[i - 1] + 0.5 * dr * ((r0 ** 4) * ff[i - 1] + (r1 ** 4) * ff[i])
    norm = cum2[nf]
    tot1 = cum1[nf]
    rms_a0 = math.sqrt(cum4[nf] / norm)
    inv_4pi_norm = 1.0 / (4.0 * math.pi * norm)
    vn = []
    rh = []
    for r in r_h:
        if r >= rmax:
            vn.append(-1.0 / r)
            rh.append(0.0)
        else:
            pos = r / dr
            i = min(int(pos), nf - 1)
            frac = pos - i
            c2 = cum2[i] + frac * (cum2[i + 1] - cum2[i])
            c1 = cum1[i] + frac * (cum1[i + 1] - cum1[i])
            fv = ff[i] + frac * (ff[i + 1] - ff[i])
            vn.append(-(c2 / r + (tot1 - c1)) / norm if r > 0.0 else -tot1 / norm)
            rh.append(fv * inv_4pi_norm)
    return vn, rh, rms_a0


def build_uehling_potential(c_a0, a_a0, r_h, Z=Z_YB, alpha=ALPHA):
    """Exact finite-nucleus Uehling vacuum polarization potential via K_3 quadrature:
       V_Ueh(r) = -(alpha^2 Z)/(6 pi r) int_0^inf (dr'/r') rho_rad(r')
                  * [K_3(2|r-r'|/alpha) - K_3(2(r+r')/alpha)].
    Also returns K_3(0) accuracy error and point-nucleus K_2 comparison samples.
    """
    n_th = 96
    dth = (0.5 * math.pi) / n_th
    th_pts = [(j + 0.5) * dth for j in range(n_th)]
    u_pts = [math.sin(th) for th in th_pts]
    w3 = [(1.0 + 0.5 * u * u) * (math.cos(th) ** 2) * dth for u, th in zip(u_pts, th_pts)]
    w2 = [w / u for w, u in zip(w3, u_pts)]

    def K3(x):
        if x >= 60.0:
            return 0.0
        s = 0.0
        for u, w in zip(u_pts, w3):
            arg = x / u
            if arg < 60.0:
                s += w * math.exp(-arg)
        return s

    def K2(x):
        if x >= 60.0:
            return 0.0
        s = 0.0
        for u, w in zip(u_pts, w2):
            arg = x / u
            if arg < 60.0:
                s += w * math.exp(-arg)
        return s

    xs = [0.0] + [10.0 ** (-6.0 + 7.8 * i / 360.0) for i in range(361)]
    k3s = [K3(x) for x in xs]

    def k3_interp(x):
        if x <= 0.0:
            return k3s[0]
        if x >= xs[-1]:
            return 0.0
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            m = (lo + hi) >> 1
            if xs[m] <= x:
                lo = m
            else:
                hi = m
        f = (x - xs[lo]) / (xs[hi] - xs[lo])
        return k3s[lo] + f * (k3s[hi] - k3s[lo])

    rmax = c_a0 + 20.0 * a_a0
    nrp = 120
    drp = rmax / nrp
    rps = [(j + 0.5) * drp for j in range(nrp)]
    rhor = [0.0 if (rp - c_a0) / a_a0 > 80.0 else rp * rp / (1.0 + math.exp((rp - c_a0) / a_a0)) for rp in rps]
    sn = sum(rhor) * drp
    rhor = [x / sn for x in rhor]

    inv_a = 2.0 / alpha
    pref = -(alpha * alpha * Z) / (6.0 * math.pi)
    pref_pt = -(2.0 * alpha * Z) / (3.0 * math.pi)
    v_ueh = []
    for r in r_h:
        if r * inv_a > 55.0:
            v_ueh.append(0.0)
            continue
        if r > 5.0 * rmax:
            # Outside 5x nuclear cutoff, finite-size corrections are O((R_nuc/r)^2) < 5e-4;
            # evaluate exact K_2(2r/alpha) directly to avoid K_3 subtraction cancellation.
            v_ueh.append(pref_pt * K2(inv_a * r) / r)
            continue
        acc = 0.0
        for rp, rr in zip(rps, rhor):
            acc += (rr / rp) * (k3_interp(inv_a * abs(r - rp)) - k3_interp(inv_a * (r + rp)))
        v_ueh.append(pref * acc * drp / r)

    # Compare finite-nucleus Uehling with exact point-nucleus K_2(2r/alpha) at benchmark radii
    pt_checks = []
    for r_tgt in [1.0e-4, 5.0e-4, 1.0e-3, 3.0e-3, 1.0e-2]:
        idx = min(range(len(r_h)), key=lambda i: abs(r_h[i] - r_tgt))
        rr = r_h[idx]
        v_pt = -(2.0 * alpha * Z) / (3.0 * math.pi * rr) * K2(inv_a * rr)
        pt_checks.append({
            "r_a0": rr,
            "v_ueh_finite": v_ueh[idx],
            "v_ueh_point_K2": v_pt,
            "ratio_finite_over_point": v_ueh[idx] / v_pt,
        })

    return v_ueh, abs(k3s[0] - 9.0 * math.pi / 32.0), pt_checks


def build_gsz_potential(r_h, vn_u, Zc, H, d, Z=Z_YB, v_ueh=None):
    """V(r) = Z V_nuc(r) + [(Z - Z_c) - (Z - Z_c)/(1 + H(exp(r/d)-1))]/r (+ optional V_Ueh)."""
    Zm = float(Z) - float(Zc)
    V = [0.0] * len(r_h)
    for i, x in enumerate(r_h):
        u = x / d
        scr = Zm / (1.0 + H * (math.exp(u) - 1.0)) if u < 100.0 else 0.0
        val = float(Z) * vn_u[i] + (Zm - scr) / x
        if v_ueh is not None:
            val += v_ueh[i]
        V[i] = val
    return V


def dirac_integrate_out(r_h, V_h, dt, N, kappa, E, mode="fermi", Z=Z_YB, alpha=ALPHA, imax=None):
    """RK4 outward integration on t = ln(r) of:
       dP/dt = -kappa P + alpha r (E - V + 2 c^2) Q
       dQ/dt =  kappa Q - alpha r (E - V) P
    """
    if imax is None:
        imax = N
    c = 1.0 / alpha
    two_c2 = 2.0 * c * c
    P = [0.0] * (imax + 1)
    Q = [0.0] * (imax + 1)
    r0 = r_h[0]
    if mode == "point":
        gam = math.sqrt(kappa * kappa - (Z * alpha) ** 2)
        P[0] = r0 ** gam
        Q[0] = P[0] * (gam + kappa) / (Z * alpha)
    else:
        V0 = V_h[0]
        if kappa < 0:
            l = -kappa - 1
            P[0] = r0 ** (l + 1)
            Q[0] = -alpha * (E - V0) * r0 * P[0] / (2 * l + 3)
        else:
            Q[0] = r0 ** kappa
            P[0] = alpha * (E - V0 + two_c2) * r0 * Q[0] / (2 * kappa + 1)
    p = P[0]
    q = Q[0]
    nodes = 0
    for i in range(imax):
        k0 = 2 * i
        ri, rm, rj = r_h[k0], r_h[k0 + 1], r_h[k0 + 2]
        vi, vm, vj = V_h[k0], V_h[k0 + 1], V_h[k0 + 2]
        a1 = alpha * ri * (E - vi + two_c2)
        b1 = -alpha * ri * (E - vi)
        am = alpha * rm * (E - vm + two_c2)
        bm = -alpha * rm * (E - vm)
        a2 = alpha * rj * (E - vj + two_c2)
        b2 = -alpha * rj * (E - vj)
        k1p = -kappa * p + a1 * q
        k1q = kappa * q + b1 * p
        p2 = p + 0.5 * dt * k1p
        q2 = q + 0.5 * dt * k1q
        k2p = -kappa * p2 + am * q2
        k2q = kappa * q2 + bm * p2
        p3 = p + 0.5 * dt * k2p
        q3 = q + 0.5 * dt * k2q
        k3p = -kappa * p3 + am * q3
        k3q = kappa * q3 + bm * p3
        p4 = p + dt * k3p
        q4 = q + dt * k3q
        k4p = -kappa * p4 + a2 * q4
        k4q = kappa * q4 + b2 * p4
        pn = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        qn = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        if p * pn < 0.0:
            nodes += 1
        p = pn
        q = qn
        P[i + 1] = p
        Q[i + 1] = q
        if abs(p) > 1.0e150:
            inv = 1.0 / abs(p)
            p *= inv
            q *= inv
            for m in range(i + 2):
                P[m] *= inv
                Q[m] *= inv
    return P, Q, nodes


def dirac_integrate_in(r_h, V_h, dt, N, kappa, E, imin, alpha=ALPHA):
    """RK4 inward integration from r_max enforcing exponential bound-state decay."""
    c = 1.0 / alpha
    two_c2 = 2.0 * c * c
    P = [0.0] * (N + 1)
    Q = [0.0] * (N + 1)
    lam = math.sqrt(max(1.0e-30, -2.0 * E * (1.0 + 0.5 * E * alpha * alpha)))
    P[N] = 1.0
    Q[N] = -lam / (alpha * (E + two_c2))
    p = P[N]
    q = Q[N]
    for i in range(N, imin, -1):
        k0 = 2 * i
        ri, rm, rj = r_h[k0], r_h[k0 - 1], r_h[k0 - 2]
        vi, vm, vj = V_h[k0], V_h[k0 - 1], V_h[k0 - 2]
        a1 = alpha * ri * (E - vi + two_c2)
        b1 = -alpha * ri * (E - vi)
        am = alpha * rm * (E - vm + two_c2)
        bm = -alpha * rm * (E - vm)
        a2 = alpha * rj * (E - vj + two_c2)
        b2 = -alpha * rj * (E - vj)
        k1p = -kappa * p + a1 * q
        k1q = kappa * q + b1 * p
        p2 = p - 0.5 * dt * k1p
        q2 = q - 0.5 * dt * k1q
        k2p = -kappa * p2 + am * q2
        k2q = kappa * q2 + bm * p2
        p3 = p - 0.5 * dt * k2p
        q3 = q - 0.5 * dt * k2q
        k3p = -kappa * p3 + am * q3
        k3q = kappa * q3 + bm * p3
        p4 = p - dt * k3p
        q4 = q - dt * k3q
        k4p = -kappa * p4 + a2 * q4
        k4q = kappa * q4 + b2 * p4
        p = p - (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        q = q - (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        if abs(p) > 1.0e100:
            inv = 1.0 / abs(p)
            p *= inv
            q *= inv
            for m in range(i, N + 1):
                P[m] *= inv
                Q[m] *= inv
        P[i - 1] = p
        Q[i - 1] = q
    return P, Q


def target_node_count(kappa, n_q):
    return n_q - (abs(kappa) if kappa < 0 else kappa + 1)


def count_nodes_at(r_h, V_h, dt, N, kappa, E, mode="fermi", Z=Z_YB, alpha=ALPHA):
    im = N - 15
    for i in range(N, 10, -1):
        rr = r_h[2 * i]
        if V_h[2 * i] + kappa * (kappa + 1) / (2.0 * rr * rr) < E:
            im = min(N - 20, max(20, i))
            break
    _, _, nd = dirac_integrate_out(r_h, V_h, dt, N, kappa, E, mode=mode, Z=Z, alpha=alpha, imax=im)
    return nd


def solve_dirac_bound(r_h, V_h, dt, N, kappa, n_q, elo, ehi, mode="fermi", Z=Z_YB, alpha=ALPHA, tol=1.0e-12):
    target = target_node_count(kappa, n_q)

    def match(E):
        im = N - 15
        for i in range(N, 10, -1):
            rr = r_h[2 * i]
            if V_h[2 * i] + kappa * (kappa + 1) / (2.0 * rr * rr) < E:
                im = min(N - 20, max(20, i))
                break
        Po, Qo, nd = dirac_integrate_out(r_h, V_h, dt, N, kappa, E, mode=mode, Z=Z, alpha=alpha, imax=im)
        Pi, Qi = dirac_integrate_in(r_h, V_h, dt, N, kappa, E, imin=im, alpha=alpha)
        return nd, Po[im] * Qi[im] - Qo[im] * Pi[im], im, Po, Qo, Pi, Qi

    a, b = elo, ehi
    for _ in range(90):
        m = 0.5 * (a + b)
        nm, wm, *_ = match(m)
        if nm > target:
            b = m
        elif nm < target:
            a = m
        else:
            sgn = -1.0 if (target % 2 == 1) else 1.0
            if sgn * wm < 0.0:
                a = m
            else:
                b = m
        if abs(b - a) <= tol * max(1.0, abs(m)):
            break

    E = 0.5 * (a + b)
    nd, W, im, Po, Qo, Pi, Qi = match(E)
    P = [0.0] * (N + 1)
    Q = [0.0] * (N + 1)
    for i in range(im + 1):
        P[i] = Po[i]
        Q[i] = Qo[i]
    sc = (Po[im] / Pi[im]) if abs(Po[im]) >= abs(Qo[im]) else (Qo[im] / Qi[im])
    for i in range(im + 1, N + 1):
        P[i] = Pi[i] * sc
        Q[i] = Qi[i] * sc

    norm2 = 0.0
    for i in range(N + 1):
        w = 1.0 if (i == 0 or i == N) else (4.0 if i % 2 == 1 else 2.0)
        norm2 += w * (P[i] * P[i] + Q[i] * Q[i]) * r_h[2 * i]
    norm2 *= dt / 3.0
    inv = 1.0 / math.sqrt(norm2)
    P = [x * inv for x in P]
    Q = [x * inv for x in Q]
    # Canonical sign convention: positive upper component near origin (first nonzero entry > 0)
    sign_ref = 1.0
    for i in range(1, min(N, 50)):
        if abs(P[i]) > 1.0e-30:
            sign_ref = 1.0 if P[i] >= 0.0 else -1.0
            break
    if sign_ref < 0.0:
        P = [-x for x in P]
        Q = [-x for x in Q]
    return E, P, Q, nd, W


def auto_bracket_bound(r_h, V_h, dt, N, kappa, n_q, e_min=-1000.0, e_max=-1.0e-4, mode="fermi", Z=Z_YB, alpha=ALPHA):
    """Find a guaranteed [lo, hi] bracket enclosing the exact node count transition."""
    target = target_node_count(kappa, n_q)
    # Log-spaced scan over -E
    pts = []
    n_scan = 42
    lmin, lmax = math.log(-e_min), math.log(-e_max)
    for k in range(n_scan + 1):
        e = -math.exp(lmin + (lmax - lmin) * k / n_scan)
        nd = count_nodes_at(r_h, V_h, dt, N, kappa, e, mode=mode, Z=Z, alpha=alpha)
        pts.append((e, nd))
    # First point with nd >= target gives hi (Wait: lower E has fewer nodes!)
    lo = e_min
    hi = e_max
    for i in range(len(pts) - 1):
        e0, n0 = pts[i]
        e1, n1 = pts[i + 1]
        if n0 <= target <= n1:
            if n0 < target:
                lo = e0
            if n1 > target:
                hi = e1
                break
            hi = e1
    # Ensure strict enclosure: nd(lo) <= target and nd(hi) >= target + 1 if possible
    for i in range(len(pts)):
        if pts[i][1] < target:
            lo = pts[i][0]
    for i in range(len(pts) - 1, -1, -1):
        if pts[i][1] > target:
            hi = pts[i][0]
    return lo, hi


def simpson_r_dipole(r_h, dt, N, Pa, Qa, Pb, Qb):
    s = 0.0
    for i in range(N + 1):
        w = 1.0 if (i == 0 or i == N) else (4.0 if i % 2 == 1 else 2.0)
        rr = r_h[2 * i]
        s += w * (Pa[i] * Pb[i] + Qa[i] * Qb[i]) * rr * rr
    return s * dt / 3.0


def simpson_weak_radial(r_h, dt, N, Pa, Qa, Pb, Qb, rho_3d_h):
    """<a | rho_3d gamma_5 | b> / i = int_0^inf rho_3d(r) [P_a(r) Q_b(r) - Q_a(r) P_b(r)] dr."""
    s = 0.0
    for i in range(N + 1):
        rho = rho_3d_h[2 * i]
        if rho == 0.0:
            continue
        w = 1.0 if (i == 0 or i == N) else (4.0 if i % 2 == 1 else 2.0)
        s += w * rho * (Pa[i] * Qb[i] - Qa[i] * Pb[i]) * r_h[2 * i]
    return s * dt / 3.0


def sternheimer_weak(r_h, V_h, dt, N, kappa_p, E_s, P_s, Q_s, rho_3d_h, mode="fermi", Z=Z_YB, alpha=ALPHA):
    """Exact O(N) Dirac-Sternheimer solver via 2x2 Green's function (variation of parameters)
    for (H_D(kappa_p) - E_s) |dpsi> = -rho_3d(r) gamma_5 |s>.

    Because rho_3d(r) has compact support inside r <= r_nuc, c_1(r) = 0 and c_2(r) = c_2_tot
    for all r > r_nuc, while inside r <= r_nuc we evaluate the full two-sided integral
    so that the differential residual can be verified everywhere.
    """
    i_nuc = 0
    for i in range(N + 1):
        if rho_3d_h[2 * i] > 0.0:
            i_nuc = min(N - 10, i + 6)
    P1, Q1, _ = dirac_integrate_out(r_h, V_h, dt, N, kappa_p, E_s, mode=mode, Z=Z, alpha=alpha, imax=i_nuc)
    P2, Q2 = dirac_integrate_in(r_h, V_h, dt, N, kappa_p, E_s, imin=0, alpha=alpha)
    ws = [P1[i] * Q2[i] - Q1[i] * P2[i] for i in range(10, i_nuc + 1)]
    W = ws[-1]
    w_spread = (max(ws) - min(ws)) / abs(W)

    # Full two-sided variation of parameters inside r <= r_nuc (trapezoid cumulative on t-grid)
    g2 = [alpha * rho_3d_h[2 * i] * (P1[i] * Q_s[i] - Q1[i] * P_s[i]) * r_h[2 * i] / W for i in range(i_nuc + 1)]
    g1 = [alpha * rho_3d_h[2 * i] * (P_s[i] * Q2[i] - Q_s[i] * P2[i]) * r_h[2 * i] / W for i in range(i_nuc + 1)]
    c2 = [0.0] * (i_nuc + 1)
    for i in range(1, i_nuc + 1):
        c2[i] = c2[i - 1] + 0.5 * dt * (g2[i - 1] + g2[i])
    c1 = [0.0] * (i_nuc + 1)
    for i in range(i_nuc - 1, -1, -1):
        c1[i] = c1[i + 1] + 0.5 * dt * (g1[i] + g1[i + 1])

    # High-accuracy Simpson integral for the exterior amplitude c2_tot (r > r_nuc)
    c2_simpson = 0.0
    for i in range(i_nuc + 1):
        w = 1.0 if (i == 0 or i == i_nuc) else (4.0 if i % 2 == 1 else 2.0)
        c2_simpson += w * g2[i]
    c2_simpson *= dt / 3.0

    dP = [0.0] * (N + 1)
    dQ = [0.0] * (N + 1)
    for i in range(i_nuc + 1):
        dP[i] = c1[i] * P1[i] + c2[i] * P2[i]
        dQ[i] = c1[i] * Q1[i] + c2[i] * Q2[i]
    for i in range(i_nuc + 1, N + 1):
        dP[i] = c2_simpson * P2[i]
        dQ[i] = c2_simpson * Q2[i]

    # Check outer ODE residual in the atomic region r_nuc < r <= 10 a_0 using 4th-order
    # centered stencil (matching RK4 order), normalized by local RHS operator magnitude.
    c = 1.0 / alpha
    two_c2 = 2.0 * c * c
    max_res = 0.0
    for i in range(i_nuc + 6, N - 6):
        rr = r_h[2 * i]
        if rr > 10.0:
            break
        if abs(dP[i]) < 1.0e-6 * abs(dP[i_nuc + 6]):
            continue
        dp_dt = (-dP[i + 2] + 8.0 * dP[i + 1] - 8.0 * dP[i - 1] + dP[i - 2]) / (12.0 * dt)
        dq_dt = (-dQ[i + 2] + 8.0 * dQ[i + 1] - 8.0 * dQ[i - 1] + dQ[i - 2]) / (12.0 * dt)
        vv = V_h[2 * i]
        a_term = alpha * rr * (E_s - vv + two_c2) * dQ[i]
        b_term = alpha * rr * (E_s - vv) * dP[i]
        r1 = dp_dt + kappa_p * dP[i] - a_term
        r2 = dq_dt - kappa_p * dQ[i] + b_term
        s1 = max(abs(dp_dt), abs(kappa_p * dP[i]), abs(a_term), 1.0e-30)
        s2 = max(abs(dq_dt), abs(kappa_p * dQ[i]), abs(b_term), 1.0e-30)
        val = max(abs(r1) / s1, abs(r2) / s2)
        if val > max_res:
            max_res = val

    return dP, dQ, w_spread, max_res, i_nuc


def hydrogen_weak_bug_audit():
    """Exact analytic Z=1 Hydrogen 1s-2p-2s check + solve.py weak(u) omission audit.

    In the s->p ordering <s_{1/2}|rho gamma_5|p_{1/2}>/i -> (alpha/2)(u_s u_p' - u_p u_s' + 2 u_s u_p/r),
    R_1s(r) = 2 exp(-r) and R_2p(r) = r exp(-r/2)/(2 sqrt(6)) give exact contact limit +sqrt(6)/4.
    solve.py line 45 computes 0.5*(u_s u_p' - u_s' u_p), omitting +2 u_s u_p/r, which yields
    +sqrt(6)/12: ratio +1/3 (factor-of-3 underestimate, NO sign flip).
    Equivalently, in the p->s ordering <p_{1/2}|rho gamma_5|s_{1/2}>/i -> (alpha/2)(u_p u_s' - u_s u_p' - 2 u_s u_p/r),
    the exact limit is -sqrt(6)/4 and omitting -2 u_s u_p/r gives -sqrt(6)/12: again ratio +1/3.
    The relative minus sign between the two orderings is solely the Hermitian conjugation
    <s|rho gamma_5|p> = -<p|rho gamma_5|s>, not caused by omitting the 2 u_s u_p / r term.
    """
    exact_contact_sp_sym = math.sqrt(6.0) / 4.0
    omit_contact_sp = 1.0 / (2.0 * math.sqrt(6.0))
    exact_contact_ps_sym = -exact_contact_sp_sym
    omit_contact_ps = -omit_contact_sp
    rows = []
    for R in [0.096, 0.048, 0.024, 0.012, 0.003]:
        # Integrate 4 pi r^2 rho_R(r) * [w(r) / r^2] dr on fine uniform grid inside [0, 12 R]
        nr = 1200
        rmax = 12.0 * R
        dr = rmax / nr
        i_ex_sp = 0.0
        i_omit_sp = 0.0
        i_ex_ps = 0.0
        i_omit_ps = 0.0
        norm = 0.0
        inv_r2 = 1.0 / (R * R)
        pref = 4.0 / (math.sqrt(math.pi) * (R ** 3))
        for k in range(1, nr):
            r = k * dr
            w = 4.0 if k % 2 == 1 else 2.0
            e1 = math.exp(-r)
            e2 = math.exp(-0.5 * r)
            u1 = 2.0 * r * e1
            du1 = 2.0 * (1.0 - r) * e1
            c2 = 1.0 / (2.0 * math.sqrt(6.0))
            u2 = c2 * r * r * e2
            du2 = c2 * (2.0 * r - 0.5 * r * r) * e2
            # Density weight 4 pi r^2 rho_R(r)
            wt = pref * r * r * math.exp(-r * r * inv_r2)
            norm += w * wt
            w_ex_sp_red = 0.5 * (u1 * du2 - u2 * du1 + 2.0 * u1 * u2 / r) / (r * r)
            w_omit_sp_red = 0.5 * (u1 * du2 - du1 * u2) / (r * r)
            w_ex_ps_red = 0.5 * (u2 * du1 - u1 * du2 - 2.0 * u1 * u2 / r) / (r * r)
            w_omit_ps_red = 0.5 * (u2 * du1 - u1 * du2) / (r * r)
            i_ex_sp += w * wt * w_ex_sp_red
            i_omit_sp += w * wt * w_omit_sp_red
            i_ex_ps += w * wt * w_ex_ps_red
            i_omit_ps += w * wt * w_omit_ps_red
        norm *= dr / 3.0
        i_ex_sp *= dr / 3.0
        i_omit_sp *= dr / 3.0
        i_ex_ps *= dr / 3.0
        i_omit_ps *= dr / 3.0
        rows.append({
            "R_a0": R,
            "gaussian_norm": norm,
            "w_exact_sp_sym": i_ex_sp,
            "w_solvepy_omit_sp": i_omit_sp,
            "ratio_omit_over_exact": i_omit_sp / i_ex_sp,
            "w_exact_ps_sym": i_ex_ps,
            "w_omit_ps": i_omit_ps,
            "ratio_ps_omit_over_exact": i_omit_ps / i_ex_ps,
        })

    # One-sided np.gradient boundary error demonstration at r_0 = h for u_p(r) = c r^2
    # Exact d(u_p)/dr at r_0=h is 2 c h; one-sided (u_p(2h)-u_p(h))/h = 3 c h (+50% error!).
    # Centered with Dirichlet u_p(0)=0: (u_p(2h)-0)/(2h) = 2 c h (0% error!).
    h_demo = 0.006
    du_onesided_ratio = ((2 * h_demo) ** 2 - h_demo ** 2) / (h_demo * (2.0 * h_demo))
    du_dirichlet_ratio = ((2 * h_demo) ** 2 - 0.0) / (2.0 * h_demo * (2.0 * h_demo))

    # Exact analytic Hydrogen 2s-2p dipole <2s | r | 2p> = -3 sqrt(3)
    exact_2s_2p = -3.0 * math.sqrt(3.0)
    return {
        "exact_contact_sp_sym_limit": exact_contact_sp_sym,
        "solvepy_omit_contact_sp_limit": omit_contact_sp,
        "analytic_ratio_omit_over_exact": omit_contact_sp / exact_contact_sp_sym,
        "exact_contact_ps_sym_limit": exact_contact_ps_sym,
        "omit_contact_ps_limit": omit_contact_ps,
        "analytic_ratio_ps_omit_over_exact": omit_contact_ps / exact_contact_ps_sym,
        "conjugation_sign_sp_over_ps": exact_contact_sp_sym / exact_contact_ps_sym,
        "solvepy_line45_code": "return .5*((rho*u)@np.gradient(p,h,axis=0)-(rho*np.gradient(u,h))@p)",
        "solvepy_line45_note": (
            "Omitting the +-2 u_s u_p / r term alone yields ratio +1/3 (factor-of-3 underestimate, "
            "no sign flip) in either operator ordering. solve.py line 45 uses the s->p ordering "
            "u_s u_p' - u_s' u_p, opposite in overall sign to the p->s ordering u_p u_s' - u_s u_p' "
            "solely by Hermitian conjugation <s|rho gamma_5|p> = -<p|rho gamma_5|s>."
        ),
        "gaussian_width_convergence": rows,
        "r0_h_onesided_grad_ratio_for_p_state": du_onesided_ratio,
        "r0_h_dirichlet_grad_ratio_for_p_state": du_dirichlet_ratio,
        "exact_H_2s_2p_dipole_a0": exact_2s_2p,
    }


def calibrate_gsz_H(r_h, vn_u, dt, N, Zc, d, e6s_target, mode="fermi", alpha=ALPHA):
    """Bisect GSZ parameter H so the 6s_{1/2} Dirac eigenvalue matches NIST e6s_target."""
    lo, hi = 0.5, 25.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        V = build_gsz_potential(r_h, vn_u, Zc, mid, d, Z=Z_YB)
        e6s, *_ = solve_dirac_bound(r_h, V, dt, N, -1, 6, -3.0, -0.02, mode=mode, Z=Z_YB, alpha=alpha, tol=1.0e-9)
        if e6s < e6s_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_all(archive_summary_path=None):
    # 1. Exact Hydrogen weak-operator bug audit
    h_bug = hydrogen_weak_bug_audit()

    # 2. Point-nucleus Dirac-Coulomb exact benchmark (Z=1 and Z=70)
    r_dc, dt_dc, N_dc = make_log_grid(1.0e-7, 60.0, 1000)
    dc_checks = []
    for Z_test, states in [(1, [(-1, 1), (-1, 2), (1, 2)]), (70, [(-1, 1), (-1, 2), (1, 2)])]:
        V_pt = [-float(Z_test) / x for x in r_dc]
        for kap, nq in states:
            e_ex = exact_dirac_coulomb_energy(Z_test, nq, kap)
            e_num, P, Q, nd, _ = solve_dirac_bound(
                r_dc, V_pt, dt_dc, N_dc, kap, nq, 1.5 * e_ex, 0.3 * e_ex, mode="point", Z=Z_test, tol=1.0e-13
            )
            dc_checks.append({
                "Z": Z_test, "n": nq, "kappa": kap,
                "E_num_Ha": e_num, "E_exact_Ha": e_ex,
                "rel_err": abs(e_num - e_ex) / abs(e_ex),
                "nodes": nd,
            })
            if Z_test == 1 and nq == 2 and kap == -1:
                P2s_h, Q2s_h = P, Q
            if Z_test == 1 and nq == 2 and kap == +1:
                P2p_h, Q2p_h = P, Q
    h_2s_2p_dirac = simpson_r_dipole(r_dc, dt_dc, N_dc, P2s_h, Q2s_h, P2p_h, Q2p_h)
    h_bug["dirac_Z1_2s_2p_dipole_a0"] = h_2s_2p_dirac
    h_bug["dirac_Z1_2s_2p_rel_diff_from_NR"] = (
        abs(abs(h_2s_2p_dirac) - abs(h_bug["exact_H_2s_2p_dipole_a0"])) / abs(h_bug["exact_H_2s_2p_dipole_a0"])
    )

    # 3. Main Yb logarithmic grid (1e-6 to 60 a_0, N=800 -> 1601 RK4 grid points)
    r_h, dt, N = make_log_grid(1.0e-6, 60.0, 800)

    # Precompute 2pF potentials & densities for all 5 even Yb isotopes
    iso_data = {}
    iso_table = []
    for iso in YB_ISOTOPES:
        A = iso["A"]
        r_rms_fm = iso["r_ch_fm"]
        c_fm = fermi_c_from_rms(r_rms_fm, A_FERMI_DEFAULT_FM)
        vn_u, rh_3d, rms_chk_a0 = build_fermi_potential_and_density(
            c_fm * FM_TO_A0, A_FERMI_DEFAULT_FM * FM_TO_A0, r_h
        )
        iso_data[A] = {"c_fm": c_fm, "vn_u": vn_u, "rho_3d": rh_3d, "r_ch_fm": r_rms_fm, "N": iso["N"]}
        iso_table.append({
            "A": A, "N": iso["N"], "r_ch_fm": r_rms_fm,
            "c_fermi_fm": c_fm, "t_skin_fm": T_SKIN_DEFAULT_FM,
            "a_fermi_fm": A_FERMI_DEFAULT_FM,
            "rms_reconstructed_fm": rms_chk_a0 / FM_TO_A0,
            "rms_rel_err": abs(rms_chk_a0 / FM_TO_A0 - r_rms_fm) / r_rms_fm,
            "Q_W_tree": -iso["N"] + Z_YB * (1.0 - 4.0 * SIN2_THETA_W_0),
            "Q_W_SM_rad": -0.989 * iso["N"] + 0.071 * Z_YB,
        })

    # 4. Exact finite-nucleus Uehling VP for 174Yb
    c174_a0 = iso_data[174]["c_fm"] * FM_TO_A0
    a_a0 = A_FERMI_DEFAULT_FM * FM_TO_A0
    v_ueh_174, k3_zero_err, ueh_pt_checks = build_uehling_potential(c174_a0, a_a0, r_h, Z=Z_YB)

    # 5. Calibrate GSZ potential for Yb II (Zc=2, d=0.60) and Yb I (Zc=1, d=1.30)
    H_yb2 = calibrate_gsz_H(r_h, iso_data[174]["vn_u"], dt, N, 2.0, 0.60, NIST_YB2_LEVELS["6s_1/2"])
    H_yb1 = calibrate_gsz_H(r_h, iso_data[174]["vn_u"], dt, N, 1.0, 1.30, NIST_YB1_LEVELS["6s2_1S0"])

    V_yb2 = build_gsz_potential(r_h, iso_data[174]["vn_u"], 2.0, H_yb2, 0.60)
    V_yb2_ueh = build_gsz_potential(r_h, iso_data[174]["vn_u"], 2.0, H_yb2, 0.60, v_ueh=v_ueh_174)
    V_yb1 = build_gsz_potential(r_h, iso_data[174]["vn_u"], 1.0, H_yb1, 1.30)

    def eval_levels(V, label, nist_ref, is_yb2=True):
        e6s, P6s, Q6s, nd6s, _ = solve_dirac_bound(r_h, V, dt, N, -1, 6, -2.0, -0.05, tol=1.0e-12)
        e5d, P5d, Q5d, nd5d, _ = solve_dirac_bound(r_h, V, dt, N, +2, 5, -2.0, -0.01, tol=1.0e-12)
        e6p1, P6p1, Q6p1, nd6p1, _ = solve_dirac_bound(r_h, V, dt, N, +1, 6, -2.0, -0.01, tol=1.0e-12)
        e6p3, _, _, nd6p3, _ = solve_dirac_bound(r_h, V, dt, N, -2, 6, -2.0, -0.01, tol=1.0e-12)
        info = {
            "label": label,
            "E_6s_1/2_Ha": e6s, "E_5d_3/2_Ha": e5d,
            "E_6p_1/2_Ha": e6p1, "E_6p_3/2_Ha": e6p3,
            "nodes": {"6s": nd6s, "5d3/2": nd5d, "6p1/2": nd6p1, "6p3/2": nd6p3},
            "dE_5d_6s_cm1": (e5d - e6s) * HA_TO_CM1,
            "dE_6p1_5d_cm1": (e6p1 - e5d) * HA_TO_CM1,
            "fs_6p_cm1": (e6p3 - e6p1) * HA_TO_CM1,
        }
        if is_yb2:
            info["err_5d_3/2_pct"] = 100.0 * (e5d - nist_ref["5d_3/2"]) / abs(nist_ref["5d_3/2"])
            info["err_6p_1/2_pct"] = 100.0 * (e6p1 - nist_ref["6p_1/2"]) / abs(nist_ref["6p_1/2"])
            info["err_6p_3/2_pct"] = 100.0 * (e6p3 - nist_ref["6p_3/2"]) / abs(nist_ref["6p_3/2"])
        return info, (e6s, P6s, Q6s), (e5d, P5d, Q5d), (e6p1, P6p1, Q6p1)

    yb2_info, (e6s, P6s, Q6s), (e5d, P5d, Q5d), (e6p1, P6p1, Q6p1) = eval_levels(
        V_yb2, "Yb II (Zc=2, d=0.60)", NIST_YB2_LEVELS, True
    )
    yb2_info["H"] = H_yb2
    yb2_info["d"] = 0.60

    yb1_info, (e6s_1, P6s_1, Q6s_1), (e5d_1, P5d_1, Q5d_1), (e6p1_1, P6p1_1, Q6p1_1) = eval_levels(
        V_yb1, "Yb I (Zc=1, d=1.30)", NIST_YB1_LEVELS, False
    )
    yb1_info["H"] = H_yb1
    yb1_info["d"] = 1.30

    # 6. Exact Dirac-Sternheimer (zero truncation) vs auto-bracketed Sum-Over-States (2p..10p)
    dP_st, dQ_st, w_spread, ode_res, i_nuc = sternheimer_weak(
        r_h, V_yb2, dt, N, +1, e6s, P6s, Q6s, iso_data[174]["rho_3d"]
    )
    amp_stern = simpson_r_dipole(r_h, dt, N, P5d, Q5d, dP_st, dQ_st)
    # Reduced amplitude factor |<5d_{3/2}||C^1||6p_{1/2}>| = sqrt(4/3) = 2/sqrt(3).
    # m = 1/2 z-component angular factor |<d_{3/2}, 1/2|cos(theta)|p_{1/2}, 1/2>| = sqrt(2)/3
    # (equivalently |<d_{3/2}||C^1||p_{1/2}> * (-1)^{3/2-1/2} * 3j(3/2, 1, 1/2; -1/2, 0, 1/2)|
    #  = sqrt(4/3) / sqrt(6) = sqrt(2)/3).
    ang_factor_mhalf = math.sqrt(2.0) / 3.0
    tj_mhalf_abs = 1.0 / math.sqrt(6.0)
    epv_unit_factor = (GF_AU / (2.0 * math.sqrt(2.0))) * 104.0 / 1.0e-11
    epv_radial_1e11 = abs(amp_stern) * epv_unit_factor
    epv_reduced_1e11 = epv_radial_1e11 * math.sqrt(4.0 / 3.0)
    epv_mhalf_1e11 = epv_radial_1e11 * ang_factor_mhalf
    # GSZ reduced E1 matrix element |<6s_{1/2}||r||6p_{1/2}>| (|<p_{1/2}||C^1||s_{1/2}>| = sqrt(2/3))
    red_e1_6s_6p = abs(simpson_r_dipole(r_h, dt, N, P6s, Q6s, P6p1, Q6p1)) * math.sqrt(2.0 / 3.0)

    # Reciprocity / Hermiticity cross-check using right-hand-side Sternheimer evaluated at E = e6s
    # Note: for the exact operator <5d|r|(E_6s - H_D)^{-1} rho gamma_5|6s>, compare grid refinement N=800 vs N=1200!
    r_f, dt_f, N_f = make_log_grid(1.0e-6, 60.0, 1200)
    vn_u_f, rh_3d_f, _ = build_fermi_potential_and_density(c174_a0, a_a0, r_f)
    V_yb2_f = build_gsz_potential(r_f, vn_u_f, 2.0, H_yb2, 0.60)
    e6s_f, P6s_f, Q6s_f, _, _ = solve_dirac_bound(r_f, V_yb2_f, dt_f, N_f, -1, 6, -2.0, -0.05, tol=1.0e-12)
    e5d_f, P5d_f, Q5d_f, _, _ = solve_dirac_bound(r_f, V_yb2_f, dt_f, N_f, +2, 5, -2.0, -0.01, tol=1.0e-12)
    dP_f, dQ_f, w_spread_f, ode_res_f, _ = sternheimer_weak(
        r_f, V_yb2_f, dt_f, N_f, +1, e6s_f, P6s_f, Q6s_f, rh_3d_f
    )
    amp_stern_f = simpson_r_dipole(r_f, dt_f, N_f, P5d_f, Q5d_f, dP_f, dQ_f)
    grid_conv_rel = abs(amp_stern_f - amp_stern) / abs(amp_stern_f)

    # Auto-bracketed bound-state sum-over-states for n_p = 2..10 (p_{1/2}, all cleanly inside R_max=60 a_0)
    sos_terms = []
    cum = 0.0
    for np_q in range(2, 11):
        lo, hi = auto_bracket_bound(r_h, V_yb2, dt, N, +1, np_q, e_min=-800.0, e_max=-0.02)
        ep, Pp, Qp, ndp, _ = solve_dirac_bound(r_h, V_yb2, dt, N, +1, np_q, lo, hi, tol=1.0e-12)
        if ndp != target_node_count(+1, np_q):
            raise RuntimeError(f"Node mismatch for {np_q}p1/2: got {ndp}, expected {target_node_count(+1, np_q)}")
        wm = simpson_weak_radial(r_h, dt, N, Pp, Qp, P6s, Q6s, iso_data[174]["rho_3d"])
        dm = simpson_r_dipole(r_h, dt, N, P5d, Q5d, Pp, Qp)
        term = dm * wm / (e6s - ep)
        cum += term
        sos_terms.append({
            "n": np_q, "nodes": ndp, "E_Ha": ep,
            "dip_5d_p": dm, "weak_p_6s": wm,
            "term": term, "cum": cum,
            "cum_over_sternheimer": cum / amp_stern,
        })

    # 7. Exact Uehling VP shift on 174Yb II Sternheimer amplitude
    e6s_u, P6s_u, Q6s_u, _, _ = solve_dirac_bound(r_h, V_yb2_ueh, dt, N, -1, 6, -2.0, -0.05, tol=1.0e-12)
    e5d_u, P5d_u, Q5d_u, _, _ = solve_dirac_bound(r_h, V_yb2_ueh, dt, N, +2, 5, -2.0, -0.01, tol=1.0e-12)
    dP_u, dQ_u, _, _, _ = sternheimer_weak(r_h, V_yb2_ueh, dt, N, +1, e6s_u, P6s_u, Q6s_u, iso_data[174]["rho_3d"])
    amp_ueh = simpson_r_dipole(r_h, dt, N, P5d_u, Q5d_u, dP_u, dQ_u)
    ueh_shift_pct = 100.0 * (abs(amp_ueh) - abs(amp_stern)) / abs(amp_stern)
    ueh_dE_6s_cm1 = (e6s_u - e6s) * HA_TO_CM1

    # 8. Exact relativistic enhancement K_r (Dirac vs alpha_eff = alpha / 100 on identical GSZ+Fermi)
    alpha_nr = ALPHA / 100.0
    e6s_nr, P6s_nr, Q6s_nr, _, _ = solve_dirac_bound(r_h, V_yb2, dt, N, -1, 6, -2.0, -0.05, alpha=alpha_nr, tol=1.0e-12)
    e6p_nr, P6p_nr, Q6p_nr, _, _ = solve_dirac_bound(r_h, V_yb2, dt, N, +1, 6, -2.0, -0.01, alpha=alpha_nr, tol=1.0e-12)
    e5d_nr, P5d_nr, Q5d_nr, _, _ = solve_dirac_bound(r_h, V_yb2, dt, N, +2, 5, -2.0, -0.01, alpha=alpha_nr, tol=1.0e-12)
    w_rel_6s6p = simpson_weak_radial(r_h, dt, N, P6p1, Q6p1, P6s, Q6s, iso_data[174]["rho_3d"])
    w_nr_6s6p = 100.0 * simpson_weak_radial(r_h, dt, N, P6p_nr, Q6p_nr, P6s_nr, Q6s_nr, iso_data[174]["rho_3d"])
    dP_nr, dQ_nr, _, _, _ = sternheimer_weak(
        r_h, V_yb2, dt, N, +1, e6s_nr, P6s_nr, Q6s_nr, iso_data[174]["rho_3d"], alpha=alpha_nr
    )
    amp_nr = 100.0 * simpson_r_dipole(r_h, dt, N, P5d_nr, Q5d_nr, dP_nr, dQ_nr)
    # Analytic Bouchiat-Bouchiat factor for Z=70
    gam70 = math.sqrt(1.0 - (Z_YB * ALPHA) ** 2)
    r_unif_a0 = math.sqrt(5.0 / 3.0) * 5.3108 * FM_TO_A0
    R_bb = 4.0 * ((2.0 * Z_YB * r_unif_a0) ** (2.0 * gam70 - 2.0)) / (math.gamma(2.0 * gam70 + 1.0) ** 2)
    R_bb_finite = ((1.0 + 2.0 * gam70) / 3.0) * R_bb

    # 9. Nuclear-interior overlap q_n, neutron-skin sensitivity, and isotope ratios
    def eval_amp_for_rho(V, e_s, P_s, Q_s, P_d, Q_d, rho_3d, alpha_use=ALPHA):
        dP_, dQ_, _, _, _ = sternheimer_weak(r_h, V, dt, N, +1, e_s, P_s, Q_s, rho_3d, alpha=alpha_use)
        return simpson_r_dipole(r_h, dt, N, P_d, Q_d, dP_, dQ_)

    # Reference tight core density (R_rms -> 0.5 fm) to measure finite-nucleus q factor
    c_ref = fermi_c_from_rms(0.5, 0.05) * FM_TO_A0
    _, rho_ref, _ = build_fermi_potential_and_density(c_ref, 0.05 * FM_TO_A0, r_h)
    amp_ref_174 = eval_amp_for_rho(V_yb2, e6s, P6s, Q6s, P5d, Q5d, rho_ref)
    q_p_174 = amp_stern / amp_ref_174

    skin_sweep = []
    for drnp in [0.00, 0.10, 0.15, 0.20, 0.25, 0.30]:
        rn_fm = 5.3108 + drnp
        cn_a0 = fermi_c_from_rms(rn_fm, A_FERMI_DEFAULT_FM) * FM_TO_A0
        _, rho_n, _ = build_fermi_potential_and_density(cn_a0, a_a0, r_h)
        amp_n = eval_amp_for_rho(V_yb2, e6s, P6s, Q6s, P5d, Q5d, rho_n)
        q_n = amp_n / amp_ref_174
        qw_eff = -104.0 * q_n + Z_YB * (1.0 - 4.0 * SIN2_THETA_W_0) * q_p_174
        skin_sweep.append({
            "delta_r_np_fm": drnp, "r_n_fm": rn_fm,
            "q_n": q_n, "q_p": q_p_174, "q_n_over_q_p": q_n / q_p_174,
            "Q_W_eff_tree": qw_eff,
        })
    # Finite-difference slope d(ln |Q_W_eff|) / d(Delta r_np) in % / fm
    slope_pct_per_fm = 100.0 * (
        math.log(abs(skin_sweep[-1]["Q_W_eff_tree"]) / abs(skin_sweep[0]["Q_W_eff_tree"]))
        / (skin_sweep[-1]["delta_r_np_fm"] - skin_sweep[0]["delta_r_np_fm"])
    )

    # Skin-thickness t sensitivity at fixed r_rms = 5.3108 fm
    t_sens = []
    for t_fm in [2.10, 2.30, 2.50]:
        af = t_fm / (4.0 * math.log(3.0))
        cf = fermi_c_from_rms(5.3108, af)
        vn_t, rh_t, _ = build_fermi_potential_and_density(cf * FM_TO_A0, af * FM_TO_A0, r_h)
        Vt = build_gsz_potential(r_h, vn_t, 2.0, H_yb2, 0.60)
        e6s_t, P6s_t, Q6s_t, _, _ = solve_dirac_bound(r_h, Vt, dt, N, -1, 6, -2.0, -0.05, tol=1.0e-12)
        e5d_t, P5d_t, Q5d_t, _, _ = solve_dirac_bound(r_h, Vt, dt, N, +2, 5, -2.0, -0.01, tol=1.0e-12)
        amp_t = eval_amp_for_rho(Vt, e6s_t, P6s_t, Q6s_t, P5d_t, Q5d_t, rh_t)
        t_sens.append({"t_fm": t_fm, "c_fm": cf, "amp": amp_t, "rel_to_2.30_pct": 100.0 * (amp_t - amp_stern) / amp_stern})

    # Isotope-chain ratios R_{A, 174} = E_PV(A) / E_PV(174) across atomic models!
    models = [
        ("YbII_d0.60", 2.0, 0.60, H_yb2, ALPHA),
        ("YbII_d1.00", 2.0, 1.00, calibrate_gsz_H(r_h, iso_data[174]["vn_u"], dt, N, 2.0, 1.00, NIST_YB2_LEVELS["6s_1/2"]), ALPHA),
        ("YbI_d1.30",  1.0, 1.30, H_yb1, ALPHA),
        ("YbII_NR",    2.0, 0.60, H_yb2, alpha_nr),
    ]
    model_results = {}
    for mname, Zc_m, d_m, H_m, al_m in models:
        amps_A = {}
        epv_sm_A = {}
        for iso in YB_ISOTOPES:
            A = iso["A"]
            N_neu = iso["N"]
            # Assume fixed neutron skin delta_r_np = 0.20 fm baseline for ratio evaluation
            rn_fm = iso["r_ch_fm"] + 0.20
            cn_a0 = fermi_c_from_rms(rn_fm, A_FERMI_DEFAULT_FM) * FM_TO_A0
            _, rho_n, _ = build_fermi_potential_and_density(cn_a0, a_a0, r_h)
            Vm = build_gsz_potential(r_h, iso_data[A]["vn_u"], Zc_m, H_m, d_m)
            e_s, Ps, Qs, _, _ = solve_dirac_bound(r_h, Vm, dt, N, -1, 6, -2.0, -0.05, alpha=al_m, tol=1.0e-12)
            e_d, Pd, Qd, _, _ = solve_dirac_bound(r_h, Vm, dt, N, +2, 5, -2.0, -0.01, alpha=al_m, tol=1.0e-12)
            a_p = eval_amp_for_rho(Vm, e_s, Ps, Qs, Pd, Qd, iso_data[A]["rho_3d"], alpha_use=al_m)
            a_n = eval_amp_for_rho(Vm, e_s, Ps, Qs, Pd, Qd, rho_n, alpha_use=al_m)
            # Effective weak amplitude proportional to [-0.989 N a_n + 0.071 Z a_p]
            # (with a_p ~= a_n to ~0.1%, isolating finite-nucleus shift!)
            amps_A[A] = a_n if al_m == ALPHA else 100.0 * a_n
            epv_sm_A[A] = (-0.989 * N_neu * a_n + 0.071 * Z_YB * a_p) * (1.0 if al_m == ALPHA else 100.0)
        model_results[mname] = {
            "amp_174": amps_A[174],
            "ratios_E_PV_over_174": {str(A): epv_sm_A[A] / epv_sm_A[174] for A in [168, 170, 172, 174, 176]},
            "ratios_atomic_factor_over_174": {str(A): amps_A[A] / amps_A[174] for A in [168, 170, 172, 174, 176]},
        }

    # Compare model ratios with Antypas et al. (2019) measured zeta/beta ratios
    exp_comparison = []
    for A in [170, 172, 176]:
        mA = ANTYPAS_2019[A]
        m174 = ANTYPAS_2019[174]
        r_exp = mA["zeta_over_beta"] / m174["zeta_over_beta"]
        # Propagate statistical errors (common syst largely cancels in ratio; quote stat-only and full)
        sig_stat = abs(r_exp) * math.sqrt((mA["stat"] / mA["zeta_over_beta"]) ** 2 + (m174["stat"] / m174["zeta_over_beta"]) ** 2)
        r_sm = model_results["YbII_d0.60"]["ratios_E_PV_over_174"][str(A)]
        exp_comparison.append({
            "pair": f"{A}/174",
            "exp_zeta_beta_ratio": r_exp,
            "exp_stat_err": sig_stat,
            "SM_YbII_ratio": r_sm,
            "N_over_104": iso_data[A]["N"] / 104.0,
            "pull_sigma": (r_exp - r_sm) / sig_stat,
        })

    # Spread of absolute amp_174 vs spread of ratio 176/174 across relativistic models
    rel_models = ["YbII_d0.60", "YbII_d1.00", "YbI_d1.30"]
    abs_vals = [abs(model_results[m]["amp_174"]) for m in rel_models]
    rat_176 = [model_results[m]["ratios_E_PV_over_174"]["176"] for m in rel_models]
    atom_176 = [model_results[m]["ratios_atomic_factor_over_174"]["176"] for m in rel_models]
    cancellation_summary = {
        "rel_models": rel_models,
        "abs_amp_174_min": min(abs_vals),
        "abs_amp_174_max": max(abs_vals),
        "abs_amp_174_ratio_max_over_min": max(abs_vals) / min(abs_vals),
        "ratio_176_174_spread_pct": 100.0 * (max(rat_176) - min(rat_176)) / (sum(rat_176) / len(rat_176)),
        "atomic_factor_176_174_spread_pct": 100.0 * (max(atom_176) - min(atom_176)) / (sum(atom_176) / len(atom_176)),
    }

    # 10. Sub-percent uncertainty budget for neutral Yb I single-isotope Q_W extraction
    # Using Antypas et al. (2019) ~0.5% exp precision on |zeta/beta| in 174Yb (sqrt(0.11^2+0.06^2)/23.89 = 0.52%)
    exp_174_pct = 100.0 * math.sqrt(0.11 ** 2 + 0.06 ** 2) / 23.89
    # Illustrative quadrature check: sigma(Q_W) = sqrt(sigma_exp^2 + sigma_kPV^2 + sigma_beta^2 + sigma_nuc^2)
    def quad(*xs):
        return math.sqrt(sum(x * x for x in xs))

    budget = {
        "exp_zeta_over_beta_174Yb_pct": exp_174_pct,
        "current_neutral_Yb_kPV_theory_pct": 10.0,
        "current_total_QW_single_iso_pct_if_beta_10pct": quad(exp_174_pct, 10.0, 10.0, 0.2),
        "sub1pct_QW_scenario": {
            "target_QW_pct": 1.0,
            "exp_pct": exp_174_pct,
            "required_each_of_kPV_beta_pct": math.sqrt(max(0.0, 1.0 ** 2 - exp_174_pct ** 2 - 0.15 ** 2) / 2.0),
            "required_kPV_if_beta_0.2pct": math.sqrt(max(0.0, 1.0 ** 2 - exp_174_pct ** 2 - 0.2 ** 2 - 0.15 ** 2)),
            "assumed_nuclear_plus_QED_pct": 0.15,
            "check_quad_pct": quad(
                exp_174_pct,
                math.sqrt(max(0.0, 1.0 ** 2 - exp_174_pct ** 2 - 0.15 ** 2) / 2.0),
                math.sqrt(max(0.0, 1.0 ** 2 - exp_174_pct ** 2 - 0.15 ** 2) / 2.0),
                0.15,
            ),
        },
        "dominant_yb1_denominator_cm1": 24489.102 - 25068.222,
        "ratio_yb1_left_to_right_denom": 25068.222 / abs(24489.102 - 25068.222),
        "uehling_vp_shift_pct": ueh_shift_pct,
        "neutron_skin_slope_pct_per_fm": slope_pct_per_fm,
        "skin_0.05fm_QW_pct": 0.05 * abs(slope_pct_per_fm),
    }

    # Include compact archive summary digest + verified global stats if present
    arch = None
    if archive_summary_path and os.path.exists(archive_summary_path):
        raw = open(archive_summary_path, "rb").read()
        ad = json.loads(raw.decode("utf-8"))
        arch = {
            "sha256_archive_summary": hashlib.sha256(raw).hexdigest(),
            "solve_py_sha256": ad["solve_py_sha256"],
            "solve_py_bytes": ad["solve_py_bytes"],
            "n_shards": ad["n_shards"],
            "global_stats": ad["global_stats"],
            "task7_k11_ea_Ha": ad["shards"][7]["reps"]["0"]["ea"],
            "task7_k11_eb_Ha": ad["shards"][7]["reps"]["0"]["eb"],
            "task7_k20_ea_Ha": ad["shards"][7]["reps"]["63"]["ea"],
            "task7_k20_eb_Ha": ad["shards"][7]["reps"]["63"]["eb"],
            "task7_k11_frac_6p": ad["shards"][7]["reps"]["0"]["term_6p"] / ad["shards"][7]["reps"]["0"]["sum32"],
            "task7_j192_sum_h006_to_00075": [ad["shards"][t]["reps"]["192"]["sum32"] for t in [4, 5, 6, 7]],
            "all_shards_max_abs_second": max(s["max_abs_second"] for s in ad["shards"]),
        }

    # Comparison of corrected Yb II 6s_{1/2} -> 5d_{3/2} (m = 1/2) amplitude with published values
    # in common units of 10^{-11} i |e| a_0 (-Q_W / N).
    # Note: arXiv:1104.0086 quotes 0.62(20) x 10^{-12} Q_W i e a_0 (z-component), converting via
    # |x| = 0.1 * c * N to 6.26(2.02) for 171Yb+ (N=101) and 6.45(2.08) for 174Yb+ (N=104).
    lit_sahoo_ccsd_t = 8.4702
    lit_sahoo_df = 6.5311
    lit_mani_prcc = 7.626
    lit_mani_df = 7.002
    lit_df_coeff = 0.62
    lit_df_err = 0.20
    lit_df_171 = 0.1 * lit_df_coeff * 101.0
    lit_df_171_err = 0.1 * lit_df_err * 101.0
    lit_df_174 = 0.1 * lit_df_coeff * 104.0
    lit_df_174_err = 0.1 * lit_df_err * 104.0
    lit_yb_plus = {
        "units": "10^-11 i |e| a_0 (-Q_W / N)",
        "this_work_YbII_174_mhalf": epv_mhalf_1e11,
        "this_work_5p1_2_mhalf": sos_terms[3]["term"] * epv_unit_factor * ang_factor_mhalf,
        "this_work_6p1_2_mhalf": sos_terms[4]["term"] * epv_unit_factor * ang_factor_mhalf,
        "Sahoo_Das_2011_arXiv_1107_1288": {
            "isotope": "171Yb+ (N=101)",
            "DF": lit_sahoo_df,
            "DF_core": 0.6441,
            "DF_vir": 5.8870,
            "CCSD": 8.5126,
            "CCSD_T": lit_sahoo_ccsd_t,
            "lo_CCSDvT": 8.4704,
            "rel_diff_this_vs_CCSD_T_pct": 100.0 * (epv_mhalf_1e11 - lit_sahoo_ccsd_t) / lit_sahoo_ccsd_t,
            "rel_diff_this_vs_DF_pct": 100.0 * (epv_mhalf_1e11 - lit_sahoo_df) / lit_sahoo_df,
        },
        "Mani_2012_arXiv_1211_0335": {
            "isotope": "171Yb+ (N=101)",
            "DF": lit_mani_df,
            "PRCC": lit_mani_prcc,
            "rel_diff_this_vs_PRCC_pct": 100.0 * (epv_mhalf_1e11 - lit_mani_prcc) / lit_mani_prcc,
            "rel_diff_this_vs_DF_pct": 100.0 * (epv_mhalf_1e11 - lit_mani_df) / lit_mani_df,
        },
        "Dzuba_Flambaum_2011_arXiv_1104_0086": {
            "coeff_1e12_QW": lit_df_coeff,
            "err_1e12_QW": lit_df_err,
            "conv_171Yb_plus_N101": lit_df_171,
            "conv_171Yb_plus_err": lit_df_171_err,
            "rel_diff_this_vs_171_pct": 100.0 * (epv_mhalf_1e11 - lit_df_171) / lit_df_171,
            "pull_vs_171_sigma": (epv_mhalf_1e11 - lit_df_171) / lit_df_171_err,
            "conv_174Yb_plus_N104": lit_df_174,
            "conv_174Yb_plus_err": lit_df_174_err,
            "rel_diff_this_vs_174_pct": 100.0 * (epv_mhalf_1e11 - lit_df_174) / lit_df_174,
            "pull_vs_174_sigma": (epv_mhalf_1e11 - lit_df_174) / lit_df_174_err,
        },
        "nuclear_size_offset_171_vs_174_pct_approx": 0.1,
    }

    return {
        "problem": "PC-001828",
        "claim": "partial result",
        "disclosure": (
            "Single-valence effective Dirac+Sternheimer+Fermi+Uehling+isotope-ratio benchmark "
            "for Yb (Z=70); shared solve.py wrapper with PC-4911 (Cs, Z=55). Does NOT perform "
            "two-valence CI+MBPT+all-order QED needed for <1% ab initio neutral Yb I k_PV."
        ),
        "constants": {
            "alpha": ALPHA,
            "G_F_au": GF_AU,
            "sin2_theta_W_0": SIN2_THETA_W_0,
            "t_skin_fm": T_SKIN_DEFAULT_FM,
            "a_fermi_fm": A_FERMI_DEFAULT_FM,
        },
        "hydrogen_weak_bug_audit": h_bug,
        "dirac_coulomb_benchmarks": dc_checks,
        "fermi_isotopes": iso_table,
        "uehling_vp": {
            "K3_zero_abs_err": k3_zero_err,
            "point_K2_comparison": ueh_pt_checks,
            "yb2_174_E_PV_shift_pct": ueh_shift_pct,
            "yb2_174_dE_6s_cm1": ueh_dE_6s_cm1,
        },
        "gsz_calibration": {
            "YbII": yb2_info,
            "YbI": yb1_info,
            "NIST_YbII_Ha": NIST_YB2_LEVELS,
            "NIST_YbI_Ha": NIST_YB1_LEVELS,
        },
        "sternheimer_yb2_174": {
            "radial_amplitude_GF_QW_unit": amp_stern,
            "angular_factor_d32_p12_mhalf": ang_factor_mhalf,
            "reduced_to_mhalf_3j_abs": tj_mhalf_abs,
            "E_PV_radial_1e11_i_ea0_minusQW_over_N": epv_radial_1e11,
            "E_PV_reduced_1e11_i_ea0_minusQW_over_N": epv_reduced_1e11,
            "E_PV_mhalf_1e11_i_ea0_minusQW_over_N": epv_mhalf_1e11,
            "reduced_E1_6s12_6p12_a0": red_e1_6s_6p,
            "reduced_E1_5d32_6p12_a0": abs(sos_terms[4]["dip_5d_p"]) * math.sqrt(4.0 / 3.0),
            "dE_6p12_6s12_cm1": (e6p1 - e6s) * HA_TO_CM1,
            "literature_comparison_Yb_plus": lit_yb_plus,
            "wronskian_rel_spread": w_spread,
            "outer_ode_max_rel_residual": ode_res,
            "i_nuc": i_nuc,
            "grid_refinement_800_to_1200_rel_diff": grid_conv_rel,
            "sum_over_states_2p_to_10p": sos_terms,
            "bound_sum_2p_to_10p_over_sternheimer": cum / amp_stern,
            "frac_5p1_2": sos_terms[3]["term"] / amp_stern,
            "frac_6p1_2": sos_terms[4]["term"] / amp_stern,
            "continuum_and_rydberg_plus_sea_pct": 100.0 * (1.0 - cum / amp_stern),
        },
        "relativistic_enhancement": {
            "gamma_Z70": gam70,
            "R_unif_174_fm": r_unif_a0 / FM_TO_A0,
            "Bouchiat_Bouchiat_R_rel": R_bb,
            "Bouchiat_Bouchiat_R_rel_finite": R_bb_finite,
            "numeric_Kr_6s_6p_weak_ME": abs(w_rel_6s6p / w_nr_6s6p),
            "numeric_Kr_full_sternheimer_E_PV": abs(amp_stern / amp_nr),
            "E_6s_NR_Ha": e6s_nr, "E_6p_NR_Ha": e6p_nr, "E_5d_NR_Ha": e5d_nr,
        },
        "neutron_skin_and_isotopes": {
            "q_p_174": q_p_174,
            "skin_sweep_174": skin_sweep,
            "slope_dlnQW_dDeltaRnp_pct_per_fm": slope_pct_per_fm,
            "skin_thickness_t_sensitivity": t_sens,
            "model_results": model_results,
            "exp_comparison_Antypas2019": exp_comparison,
            "cancellation_summary": cancellation_summary,
        },
        "uncertainty_budget_yb1": budget,
        "archive_audit": arch,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    arch_path = os.path.join(here, "archive_audit_summary.json")
    out_path = os.path.join(here, "results.json")
    res = compute_all(arch_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
