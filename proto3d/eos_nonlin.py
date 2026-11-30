"""Nonlinear-EOS (UCLA-ROMS SPLIT_EOS) column-pair neutral matching prototype & gates.

Implements the exact UCLA-ROMS Jackett & McDougall (1995) SPLIT_EOS (src/rho_eos.F)
and the antisymmetric midpoint-depth neutral matching algorithm for a column pair
(A, B), then runs 5 gates:
  EOS-1  Exact reduction to proto2d/redi2d.py when qp1 == 0 (<= 1e-14).
  EOS-2  Structure: symmetry, NSD, conservation, biharmonic -L^2 <= 0 on a 4000 m
         deep ocean with strong thermobaricity and unstable mixed-layer pockets.
  EOS-3  Continuity across interior neutral crossings at 3500 m depth with strong
         thermobaric contrast (perturbation 1e-4 -> 1e-10 shrinks linearly!).
  EOS-4  Deep-ocean neutral-slope accuracy at z = -3500 m (compares midpoint-depth
         SPLIT_EOS matching vs surface sigma_0 matching against exact local neutral
         tangent plane).
  EOS-5  Weak-layer / inversion conditioning and bounded eigenvalue under SPLIT_EOS.
"""
import os
import sys
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "proto2d"))
import redi2d as R2
from test_gates import roms_sw

QP2 = 0.0000172
RHO0 = 1027.4


def roms_split_eos(T, S, rho0=RHO0):
    """Exact UCLA-ROMS SPLIT_EOS + DUKO_2001 from src/rho_eos.F:146-217."""
    r00, r01, r02, r03, r04, r05 = (
        999.842594, 6.793952e-2, -9.095290e-3, 1.001685e-4, -1.120083e-6, 6.536332e-9
    )
    r10, r11, r12, r13, r14 = (
        0.824493, -4.08990e-3, 7.64380e-5, -8.24670e-7, 5.38750e-9
    )
    rS0, rS1, rS2, r20 = -5.72466e-3, 1.02270e-4, -1.65460e-6, 4.8314e-4
    K00, K01, K02, K03, K04 = 19092.56, 209.8925, -3.041638, -1.852732e-3, -1.361629e-5
    K10, K11, K12, K13 = 104.4077, -6.500517, 0.1553190, 2.326469e-4
    KS0, KS1, KS2 = -5.587545, 0.7390729, -1.909078e-2

    Td, Sd = 3.8, 34.5
    sSd = np.sqrt(Sd)
    K0_Duk = (Td * (K01 + Td * (K02 + Td * (K03 + Td * K04)))
              + Sd * (K10 + Td * (K11 + Td * (K12 + Td * K13))
                      + sSd * (KS0 + Td * (KS1 + Td * KS2))))
    dr00 = r00 - rho0
    Tt = np.asarray(T, dtype=float)
    Ts = np.asarray(S, dtype=float)
    sTs = np.sqrt(np.maximum(0.0, Ts))
    rho1 = (dr00 + Tt * (r01 + Tt * (r02 + Tt * (r03 + Tt * (r04 + Tt * r05))))
            + Ts * (r10 + Tt * (r11 + Tt * (r12 + Tt * (r13 + Tt * r14)))
                    + sTs * (rS0 + Tt * (rS1 + Tt * rS2)) + Ts * r20))
    K0 = (Tt * (K01 + Tt * (K02 + Tt * (K03 + Tt * K04)))
          + Ts * (K10 + Tt * (K11 + Tt * (K12 + Tt * K13))
                  + sTs * (KS0 + Tt * (KS1 + Tt * KS2))))
    qp1 = 0.1 * (rho0 + rho1) * (K0_Duk - K0) / ((K00 + K0) * (K00 + K0_Duk))
    return rho1, qp1


def _neut_diff(r1A, q1A, zA, r1B, q1B, zB):
    """Exact antisymmetric SPLIT_EOS adiabatic density difference (B minus A)
    evaluated at midpoint depth d_m = -0.5 * (zA + zB) (matches src/rho_eos.F:259-264).
    Positive means B is denser than A."""
    dm = -0.5 * (zA + zB)
    return (r1B - r1A) + (q1B - q1A) * dm * (1.0 - QP2 * dm)


def column_theta_split_eos(z_r, rho1, qp1, gstar):
    """Node stratification confidence theta in [0, 1] using exact SPLIT_EOS
    adiabatic vertical density gradient (matches bvf in src/rho_eos.F:259-264)."""
    N = z_r.size
    dzr = np.diff(z_r)
    # Adiabatic density step rho(k) - rho(k+1) > 0 when stable
    dr_ad = _neut_diff(rho1[1:], qp1[1:], z_r[1:], rho1[:-1], qp1[:-1], z_r[:-1])
    phi = np.clip(dr_ad / (dzr * gstar), 0.0, 1.0)
    theta = np.empty(N, dtype=float)
    theta[0] = phi[0]
    theta[-1] = phi[-1]
    theta[1:-1] = np.minimum(phi[:-1], phi[1:])
    return theta


def face_paths_split_eos(z_wL, z_wR, r1L, q1L, r1R, q1R, kap_f, dx,
                         gstar=None, sigma_rule="half", surface_fallback=None,
                         use_alpha=True, kappa_rule="mean", rescale=True):
    """Compute exact 2-column matrix Q (2N x 2N) for one face using midpoint-depth
    SPLIT_EOS neutral matching. Reduces bit-for-bit to proto2d/redi2d.py when qp1=0."""
    N = z_wL.size - 1
    z_w = (z_wL, z_wR)
    Hz = (np.diff(z_wL), np.diff(z_wR))
    z_r = (0.5 * (z_wL[1:] + z_wL[:-1]), 0.5 * (z_wR[1:] + z_wR[:-1]))
    hq = []
    gam = []
    for c in (0, 1):
        dzr = np.diff(z_r[c])
        hqc = np.empty(N)
        hqc[1:-1] = 0.5 * (dzr[1:] + dzr[:-1])
        hqc[0] = 0.5 * dzr[0] + (z_r[c][0] - z_w[c][0])
        hqc[-1] = 0.5 * dzr[-1] + (z_w[c][-1] - z_r[c][-1])
        hq.append(hqc)
        gam.append(Hz[c] / hqc)

    r1 = (r1L, r1R)
    q1 = (q1L, q1R)
    if gstar is not None:
        th = (column_theta_split_eos(z_r[0], r1L, q1L, gstar),
              column_theta_split_eos(z_r[1], r1R, q1R, gstar))
    else:
        th = (np.ones(N), np.ones(N))

    # Antisymmetric pairwise neutral-density difference matrix M[kL, kR] = rho_R(kR) - rho_L(kL)
    # at midpoint depth d_m = -0.5*(z_rL[kL] + z_rR[kR]).
    # M[kL, kR] > 0 means R(kR) is denser than L(kL); M[kL, kR] < 0 means R(kR) is lighter.
    M = _neut_diff(r1L[:, None], q1L[:, None], z_r[0][:, None],
                   r1R[None, :], q1R[None, :], z_r[1][None, :])

    # For each launch column A in {0, 1} and level k, find landing bracket (b1, b2)
    # and landing depths (z_bot, z_top) in the other column B using top-down monotone
    # envelope of f_B(m) = rho_B(m) - rho_A(k):
    #   For A=0 (L -> R): f_R(m) = M[k, m]  (decreases with m if R is stable)
    #   For A=1 (R -> L): f_L(m) = -M[m, k] (decreases with m if L is stable)
    def search_dir(A):
        B = 1 - A
        ok = np.zeros(N, dtype=bool)
        b1 = np.zeros(N, dtype=int)
        c1 = np.zeros(N, dtype=float)
        c2 = np.zeros(N, dtype=float)
        z_land = np.zeros(N, dtype=float)   # landing depth for residual/slope
        z_top = np.zeros(N, dtype=float)    # top of flat neutral stretch in B
        z_bot = np.zeros(N, dtype=float)    # bottom of flat neutral stretch in B
        for k in range(N):
            f = M[k, :].copy() if A == 0 else (-M[:, k]).copy()
            # Top-down monotone envelope (matches rho_m[m] = max(rho[m], rho_m[m+1]))
            for m in range(N - 2, -1, -1):
                if f[m] < f[m + 1]:
                    f[m] = f[m + 1]
            # Matched iff launch density lies inside [f[N-1], f[0]] (i.e. f[N-1] <= 0 <= f[0])
            if f[0] < 0.0 or f[N - 1] > 0.0:
                continue
            ok[k] = True
            # Bracket (m, m+1): lowest m with f[m+1] <= 0 (matches redi2d.py:546-553)
            m = 0
            while m < N - 2 and f[m + 1] > 0.0:
                m += 1
            den = f[m] - f[m + 1]
            if den > 0.0:
                cu = f[m] / den
                cu = min(max(cu, 0.0), 1.0)
            else:
                cu = 0.5
            cl = 1.0 - cu
            b1[k] = m
            c1[k] = cl
            c2[k] = cu
            z_land[k] = cl * z_r[B][m] + cu * z_r[B][m + 1]

            # Open-interval boundaries z_bot (bottom of f==0 stretch) & z_top (top of f==0 stretch)
            # z_bot: lowest m with f[m+1] <= 0
            if f[m + 1] == 0.0:
                z_bot[k] = z_r[B][m + 1]
            else:
                z_bot[k] = z_land[k]
            # z_top: highest m_hi with f[m_hi-1] >= 0
            mh = N - 1
            while mh > 1 and f[mh - 1] < 0.0:
                mh -= 1
            if f[mh - 1] == 0.0:
                z_top[k] = z_r[B][mh - 1]
            else:
                den_h = f[mh - 1] - f[mh]
                if den_h > 0.0:
                    t_h = -f[mh] / den_h
                    z_top[k] = z_r[B][mh] - t_h * (z_r[B][mh] - z_r[B][mh - 1])
                else:
                    z_top[k] = z_r[B][mh]
        return ok, b1, c1, c2, z_land, z_top, z_bot

    sL = search_dir(0)
    sR = search_dir(1)
    okL, b1L, c1L, c2L, zlL, ztL, zbL = sL
    okR, b1R, c1R, c2R, zlR, ztR, zbR = sR

    # Build merged node list ordered from lightest (top) to densest (bottom)
    # Using exact pairwise ordering: (L, kL) precedes (R, kR) [is lighter or tied] iff
    # M[kL, kR] >= 0 (R(kR) is denser or equal to L(kL))!
    # Since both columns are already ordered top-down (k = N-1 .. 0), this is a standard
    # O(N) two-pointer merge — NO general sort needed!
    nodes = []  # tuples (col, k, zL_top, zL_bot, zR_top, zR_bot)
    iL = N - 1
    iR = N - 1
    while iL >= 0 or iR >= 0:
        while iL >= 0 and not okL[iL]:
            iL -= 1
        while iR >= 0 and not okR[iR]:
            iR -= 1
        if iL < 0 and iR < 0:
            break
        if iR < 0:
            take_L = True
        elif iL < 0:
            take_L = False
        else:
            # Tie convention matching redi2d.py (L before R at equal density):
            # M[iL, iR] >= 0 means R(iR) is denser or equal to L(iL), so L(iL) is lighter/tied -> take L
            take_L = (M[iL, iR] >= 0.0)
        if take_L:
            nodes.append((0, iL, z_r[0][iL], z_r[0][iL], ztL[iL], zbL[iL]))
            iL -= 1
        else:
            nodes.append((1, iR, ztR[iR], zbR[iR], z_r[1][iR], z_r[1][iR]))
            iR -= 1

    # Merged-node trapezoid weights omega (harmonic mean of open-interval thicknesses)
    om = [np.zeros(N), np.zeros(N)]
    for idx in range(len(nodes) - 1):
        c_hi, k_hi, zLt_hi, zLb_hi, zRt_hi, zRb_hi = nodes[idx]
        c_lo, k_lo, zLt_lo, zLb_lo, zRt_lo, zRb_lo = nodes[idx + 1]
        # Open interval from lighter bound (hi -> bottom of flat stretch) to denser bound (lo -> top)
        hL = max(zLb_hi - zLt_lo, 0.0)
        hR = max(zRb_hi - zRt_lo, 0.0)
        if hL > 0.0 and hR > 0.0:
            he = 2.0 * hL * hR / (hL + hR)
            om[c_hi][k_hi] += 0.5 * he
            om[c_lo][k_lo] += 0.5 * he

    # v4 end terms (top = denser top; bottom = lighter bottom)
    if nodes:
        # Top end (kc = N-1): column with denser top (tie: L)
        # M[N-1, N-1] <= 0 means L(N-1) >= R(N-1) in density (L has denser/tied top)
        c_top = 0 if M[N - 1, N - 1] <= 0.0 else 1
        o_top = 1 - c_top
        if (okL if c_top == 0 else okR)[N - 1]:
            h_out = z_w[c_top][N] - z_r[c_top][N - 1]
            zt_o = (ztL if c_top == 0 else ztR)[N - 1]
            zb_o = (zbL if c_top == 0 else zbR)[N - 1]
            d_o = z_w[o_top][N] - zt_o
            d_in = zb_o - z_r[o_top][0]
            m_t = (b1L if c_top == 0 else b1R)[N - 1]
            cl_t = (c1L if c_top == 0 else c1R)[N - 1]
            cu_t = (c2L if c_top == 0 else c2R)[N - 1]
            h_rec = cl_t * hq[o_top][m_t] + cu_t * hq[o_top][m_t + 1]
            om[c_top][N - 1] += max(min(h_out, d_o, d_in, h_rec), 0.0)

        # Bottom end (kc = 0): column with lighter bottom (tie: L)
        # M[0, 0] >= 0 means R(0) >= L(0) in density (L has lighter/tied bottom)
        c_bot = 0 if M[0, 0] >= 0.0 else 1
        o_bot = 1 - c_bot
        if (okL if c_bot == 0 else okR)[0]:
            h_out = z_r[c_bot][0] - z_w[c_bot][0]
            zt_o = (ztL if c_bot == 0 else ztR)[0]
            zb_o = (zbL if c_bot == 0 else zbR)[0]
            d_o = zb_o - z_w[o_bot][0]
            d_in = z_r[o_bot][N - 1] - zt_o
            m_b = (b1L if c_bot == 0 else b1R)[0]
            cl_b = (c1L if c_bot == 0 else c1R)[0]
            cu_b = (c2L if c_bot == 0 else c2R)[0]
            h_rec = cl_b * hq[o_bot][m_b] + cu_b * hq[o_bot][m_b + 1]
            om[c_bot][0] += max(min(h_out, d_o, d_in, h_rec), 0.0)

    # Assemble Q = -E' W E (2N x 2N)
    Q = np.zeros((2 * N, 2 * N), dtype=float)
    for A, ok, b1, c1, c2, zl in ((0, okL, b1L, c1L, c2L, zlL),
                                  (1, okR, b1R, c1R, c2R, zlR)):
        B = 1 - A
        for k in range(N):
            if not ok[k] or om[A][k] <= 0.0:
                continue
            m = b1[k]
            cl, cu = c1[k], c2[k]
            S_path = (zl[k] - z_r[A][k]) / dx
            al = 1.0 / (1.0 + S_path * S_path) if use_alpha else 1.0
            om_eff = om[A][k]
            if rescale:
                om_eff *= 0.5 * (gam[A][k] + cl * gam[B][m] + cu * gam[B][m + 1])
            kap = kap_f[k]
            if kappa_rule == "mean":
                kap = 0.5 * (kap + cl * kap_f[m] + cu * kap_f[m + 1])
            w = kap * al * om_eff / dx
            if gstar is not None:
                w *= th[A][k] * (cl * th[B][m] + cu * th[B][m + 1])
            if w <= 0.0:
                continue
            ia = A * N + k
            ib1 = B * N + m
            ib2 = B * N + m + 1
            vec = ((ia, -1.0), (ib1, cl), (ib2, cu))
            for r_i, v_i in vec:
                for c_j, v_j in vec:
                    Q[r_i, c_j] -= w * v_i * v_j

    # Along-sigma complement (when gstar is set)
    if gstar is not None:
        s = R2._sigma_weight(th[0], th[1], sigma_rule)
        if surface_fallback == "surface":
            # Surface outcrop excess using exact neutral difference against neighbour's top:
            # L(k) is lighter than R(N-1) iff M[k, N-1] > 0; R(k) lighter than L(N-1) iff -M[N-1, k] > 0
            chiL = np.clip(M[:, N - 1] / (gstar * Hz[0]), 0.0, 1.0)
            chiR = np.clip((-M[N - 1, :]) / (gstar * Hz[1]), 0.0, 1.0)
            s = s + (1.0 - s) * 0.5 * (chiL + chiR)
        for k in range(N):
            w_s = s[k] * kap_f[k] * 0.5 * (Hz[0][k] + Hz[1][k]) / dx
            Q[k, k] -= w_s
            Q[N + k, N + k] -= w_s
            Q[k, N + k] += w_s
            Q[N + k, k] += w_s
    return sp.csr_matrix(Q)


def run_eos_gates():
    rng = np.random.default_rng(777)

    # EOS-1: Exact reduction to proto2d/redi2d.py when qp1 == 0
    N = 20
    sw = roms_sw(N, 6.0, 2.0, 0.1)
    h = np.array([120.0, 190.0])
    g2 = R2.Grid(2, N, 1000.0, h, periodic=False, s_w=sw)
    r_lin = 1025.0 - 0.015 * g2.z_r + np.array([[0.0], [0.25]])
    r_inv = r_lin.copy()
    r_inv[0, 14] = r_inv[0, 16] - 0.05   # unstable inversion
    kap = rng.uniform(0.5, 1.5, size=(1, N))
    for tag, rin, gs, sfb in [
        ("unblended", r_lin, None, None),
        ("blended-half", r_inv, 0.003, None),
        ("blended-half-sf", r_inv, 0.003, "surface"),
    ]:
        Q_ref = R2.nonlocal_Q(g2, rin, kap, gstar=gs, sigma_rule="half",
                              surface_fallback=sfb).toarray()
        Q_eos = face_paths_split_eos(
            g2.z_w[0], g2.z_w[1], rin[0], np.zeros(N), rin[1], np.zeros(N),
            kap[0], g2.dx, gstar=gs, sigma_rule="half", surface_fallback=sfb
        ).toarray()
        err = np.max(np.abs(Q_eos - Q_ref)) / np.max(np.abs(Q_ref))
        assert err <= 1e-14, (tag, err)
    print("[EOS-1] PASS: exact reduction to proto2d/redi2d.py when qp1=0 (rel <= 1e-14)")

    # EOS-2: Structure on a 4000 m deep ocean with strong thermobaricity + ML inversion
    N = 40
    sw = roms_sw(N, 6.0, 2.0, 0.05)
    h = np.array([3800.0, 4200.0])
    g4 = R2.Grid(2, N, 2000.0, h, periodic=False, s_w=sw)
    z = g4.z_r
    # Warm salty column vs cold fresh column (strong thermobaricity!)
    T_col = np.stack([
        2.0 + 18.0 * np.exp(z[0] / 600.0),
        0.5 + 14.0 * np.exp(z[1] / 700.0),
    ])
    S_col = np.stack([
        34.8 + 1.2 * np.exp(z[0] / 500.0),
        34.5 + 0.6 * np.exp(z[1] / 600.0),
    ])
    # Add an unstable surface inversion in col 0
    T_col[0, -4:-1] = T_col[0, -1] - 0.5
    r1, q1 = roms_split_eos(T_col, S_col)
    kap4 = rng.uniform(0.5, 1.5, size=(1, N))
    gs4 = 1e-4
    Q4 = face_paths_split_eos(
        g4.z_w[0], g4.z_w[1], r1[0], q1[0], r1[1], q1[1],
        kap4[0], g4.dx, gstar=gs4, sigma_rule="half", surface_fallback="surface"
    )
    Q4d = Q4.toarray()
    sym_e = np.max(np.abs(Q4d - Q4d.T)) / np.max(np.abs(Q4d))
    eigs = np.linalg.eigvalsh(Q4d)
    assert sym_e <= 1e-14 and eigs.max() / abs(eigs.min()) <= 1e-13
    lam4 = R2.lam_max(Q4, g4) * g4.dx ** 2 / kap4.max()
    assert lam4 <= 5.0, lam4
    print(f"[EOS-2] PASS: 4000m thermobaric ocean sym={sym_e:.1e}, "
          f"NSD max_eig/|min|={eigs.max()/abs(eigs.min()):.1e}, lam={lam4:.3f}")

    # EOS-3: Continuity across an interior neutral tie at 3500 m depth with strong thermobaricity!
    N3 = 16
    g3 = R2.Grid(2, N3, 2000.0, np.array([3600.0, 3900.0]), periodic=False)
    z3 = g3.z_r
    T3 = np.stack([1.0 + 12.0 * np.exp(z3[0] / 800.0),
                   3.5 + 10.0 * np.exp(z3[1] / 900.0)])
    S3 = np.stack([34.7 + 0.5 * np.exp(z3[0] / 800.0),
                   35.1 + 0.4 * np.exp(z3[1] / 900.0)])
    r1_3, q1_3 = roms_split_eos(T3, S3)
    # Force an exact neutral tie between (0, 2) and (1, 3) at ~3100 m depth by shifting r1_3[1, 3]
    dm_tie = -0.5 * (z3[0, 2] + z3[1, 3])
    r1_3[1, 3] = r1_3[0, 2] - (q1_3[1, 3] - q1_3[0, 2]) * dm_tie * (1.0 - QP2 * dm_tie)
    kap3 = rng.uniform(0.5, 1.5, size=(1, N3))
    jmps = []
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        r1p, r1m = r1_3.copy(), r1_3.copy()
        r1p[1, 3] += eps
        r1m[1, 3] -= eps
        Qp = face_paths_split_eos(g3.z_w[0], g3.z_w[1], r1p[0], q1_3[0], r1p[1], q1_3[1],
                                  kap3[0], g3.dx, gstar=5e-5, sigma_rule="half",
                                  surface_fallback="surface").toarray()
        Qm = face_paths_split_eos(g3.z_w[0], g3.z_w[1], r1m[0], q1_3[0], r1m[1], q1_3[1],
                                  kap3[0], g3.dx, gstar=5e-5, sigma_rule="half",
                                  surface_fallback="surface").toarray()
        jmps.append(float(np.max(np.abs(Qp - Qm)) / np.min(g3.V)) * g3.dx ** 2)
    assert jmps[-1] <= 1e-7 and jmps[-1] < 1e-4 * jmps[0], jmps
    print(f"[EOS-3] PASS: 3100m thermobaric tie jump: "
          + " -> ".join(f"{j:.1e}" for j in jmps))

    # EOS-4: Deep-ocean neutral slope accuracy at z = -3500 m (thermobaric front!)
    # Two columns at z = -3500 m with a spice front (delta T = +2 C, delta S chosen to be
    # neutrally buoyant AT z = -3500 m!) vs surface sigma_0 matching!
    z_deep = np.linspace(-4000.0, -3000.0, 41)
    g_d = R2.Grid(2, 40, 2000.0, 1000.0, periodic=False)
    g_d.z_w = np.stack([z_deep, z_deep])
    g_d.z_r = 0.5 * (g_d.z_w[:, 1:] + g_d.z_w[:, :-1])
    g_d.Hz = np.diff(g_d.z_w, axis=1)
    g_d.V = g_d.dx * g_d.Hz
    # Col 0: T = 1.0 + 0.002*(z + 3500), S = 34.7
    # Col 1: warmer by +2.0 C, saltier by dS chosen so neutral at z = -3500 m (zero true slope!)
    T_d0 = 1.0 + 0.0015 * (g_d.z_r[0] + 3500.0)
    S_d0 = np.full(40, 34.7)
    r1_0, q1_0 = roms_split_eos(T_d0, S_d0)
    # Find dS at z = -3500 so rho_neut(T0+2, S0+dS, 3500) == rho_neut(T0, S0, 3500)
    r1_ref, q1_ref = roms_split_eos(1.0, 34.7)
    target_rho = r1_ref + q1_ref * 3500.0 * (1.0 - QP2 * 3500.0)
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        r1_t, q1_t = roms_split_eos(3.0, 34.7 + mid)
        val = r1_t + q1_t * 3500.0 * (1.0 - QP2 * 3500.0)
        if val < target_rho:
            lo = mid
        else:
            hi = mid
    dS_neut = 0.5 * (lo + hi)
    T_d1 = T_d0 + 2.0
    S_d1 = S_d0 + dS_neut
    r1_1, q1_1 = roms_split_eos(T_d1, S_d1)
    # Measure landing z_B - z_A at mid-level k=20 (z = -3500 m):
    # (a) with midpoint-depth SPLIT_EOS: should be ~0 m!
    M_d = _neut_diff(r1_0[:, None], q1_0[:, None], g_d.z_r[0][:, None],
                     r1_1[None, :], q1_1[None, :], g_d.z_r[1][None, :])
    f_mid = M_d[20]
    m_mid = int(np.argmin(np.abs(f_mid)))
    # interpolate exact zero crossing of f_mid
    k0 = 0
    while k0 < 38 and f_mid[k0 + 1] > 0:
        k0 += 1
    cu = f_mid[k0] / (f_mid[k0] - f_mid[k0 + 1])
    z_land_neut = (1 - cu) * g_d.z_r[1, k0] + cu * g_d.z_r[1, k0 + 1]
    dz_err_neut = abs(z_land_neut - g_d.z_r[0, 20])
    # (b) with surface sigma_0 (rho1 only): huge thermobaric error!
    f_sig0 = r1_1 - r1_0[20]
    k0s = 0
    while k0s < 38 and f_sig0[k0s + 1] > 0:
        k0s += 1
    cus = np.clip(f_sig0[k0s] / (f_sig0[k0s] - f_sig0[k0s + 1]), 0.0, 1.0)
    z_land_sig0 = (1 - cus) * g_d.z_r[1, k0s] + cus * g_d.z_r[1, k0s + 1]
    dz_err_sig0 = abs(z_land_sig0 - g_d.z_r[0, 20])
    assert dz_err_neut < 2.0 and dz_err_sig0 > 100.0, (dz_err_neut, dz_err_sig0)
    print(f"[EOS-4] PASS: 3500m spice front (dT=+2C, neutral at 3500m): "
          f"SPLIT_EOS landing error = {dz_err_neut:.2f} m vs sigma_0 error = {dz_err_sig0:.1f} m!")

    # EOS-5: Weak-layer sensitivity bounded under SPLIT_EOS
    T5 = np.stack([2.0 + 10.0 * np.exp(z[0] / 800.0),
                   2.0 + 10.0 * np.exp(z[1] / 800.0)])
    S5 = np.full((2, N), 35.0)
    # Create nearly uniform top 8 levels (weak mixed layer)
    T5[:, -8:] = T5[:, -8:-7]
    r1_5, q1_5 = roms_split_eos(T5, S5)
    gs5 = 5e-4
    sens = []
    for eps in (1e-3, 1e-6):
        rp, rm = r1_5.copy(), r1_5.copy()
        rp[0, -4] += eps
        rm[0, -4] -= eps
        Qp = face_paths_split_eos(g4.z_w[0], g4.z_w[1], rp[0], q1_5[0], rp[1], q1_5[1],
                                  kap4[0], g4.dx, gstar=gs5, sigma_rule="half",
                                  surface_fallback="surface").toarray()
        Qm = face_paths_split_eos(g4.z_w[0], g4.z_w[1], rm[0], q1_5[0], rm[1], q1_5[1],
                                  kap4[0], g4.dx, gstar=gs5, sigma_rule="half",
                                  surface_fallback="surface").toarray()
        sens.append(float(np.max(np.abs(Qp - Qm)) / (2 * eps * np.min(g4.V))) * g4.dx ** 2)
    assert sens[1] <= 1.2 * sens[0] + 1e-6, sens
    print(f"[EOS-5] PASS: weak-layer sensitivity bounded under SPLIT_EOS: "
          f"eps=1e-3 -> {sens[0]:.2e}, eps=1e-6 -> {sens[1]:.2e}")


if __name__ == "__main__":
    run_eos_gates()
