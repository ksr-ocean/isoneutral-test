"""Step A: 2D advection + nonlocal neutral biharmonic experiments.

Implements exact UCLA-ROMS horizontal tracer fluxes (centred 4th-order C4 and
3rd-order upstream UP3 from src/compute_horiz_tracer_fluxes.h) and LF-AM3
predictor-corrector time stepping (src/pre_step3d4S.F + src/step3d_t_ISO.F with
ntdf = nstp), with kappa = sqrt(|u| dx^3 / 12) (src/step3d_uv2.F:595).

Experiments (per Isoneutral_Redi.md Section 9.7 and confer_synthesis.md):
  A1  Frozen planar configurations: exact LF-AM3 mode amplification factors
      (including the 2*dx isopycnal null mode cos(pi*i - pi*k/r)) and explicit
      CFL stability limits across the three sigma rules.
  A2  Translating mixed-layer front over a tilted pycnocline on a ROMS-stretched
      grid: compare all three sigma weights ('bilinear', 'half', 'max') against
      UP3, undamped C4, and clipped local triads (alpha_max=2), for both
      passive tracers (clean & noisy) and self-advected density.
  A3  Zero-row / no-partner cells: stratified warm filament (translating and
      nearly stationary, impulse on zero rows, passive tracer step, and
      self-advected density) comparing zero flux vs half-budget surface-only
      fallback; plus sloping-bottom flat-isopycnal transport verification.
"""
import json
import os
import sys
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import redi2d as R
from test_gates import roms_grid, roms_sw


# =====================================================================
# 1. Exact UCLA-ROMS horizontal advection (C4 and UP3) + LF-AM3 stepper
# =====================================================================
def horiz_adv_tend(g, T, FlxU, scheme="c4"):
    """Compute -d(FX)/dx / V (tendency of T) for exact UCLA-ROMS C4 or UP3.
    FlxU has shape (g.nfaces, g.N): volume flux u * Hz_face per unit dy.
    For periodic grids face f connects (f, (f+1)%nx); for closed walls face f
    connects (f, f+1) and boundary wall fluxes are zero."""
    nx, N = g.nx, g.N
    if g.periodic:
        # d[f] = T[(f+1)%nx] - T[f], face f is between f and (f+1)%nx
        # Match ROMS indexing: face i+1/2 has left cell i, right cell i+1
        Tp = np.roll(T, -1, axis=0)          # T[i+1]
        Tm = np.roll(T, 1, axis=0)           # T[i-1]
        d = Tp - T                           # d[i] = T[i+1] - T[i] on face i+1/2
        if scheme == "c4":
            # grad at cell i = 0.5 * (d[i] + d[i-1])
            grad = 0.5 * (d + np.roll(d, 1, axis=0))
            grad_p = np.roll(grad, -1, axis=0)
            # FX on face i+1/2 between i and i+1
            FX = 0.5 * (T + Tp - (1.0 / 3.0) * (grad_p - grad)) * FlxU
        elif scheme == "up3":
            # curv at cell i = d[i] - d[i-1]
            curv = d - np.roll(d, 1, axis=0)
            curv_p = np.roll(curv, -1, axis=0)
            FX = (0.5 * (T + Tp) * FlxU
                  - (1.0 / 6.0) * (curv * np.maximum(FlxU, 0.0)
                                   + curv_p * np.minimum(FlxU, 0.0)))
        else:
            raise ValueError(scheme)
        div = FX - np.roll(FX, 1, axis=0)
        return -div / g.V
    else:
        # Closed walls at i=-1/2 and i=nx-1/2 (FlxU=0 at walls)
        # Interior faces f = 0..nx-2 sit between cell f and cell f+1
        d_int = T[1:] - T[:-1]               # shape (nx-1, N)
        # Extrapolate elementary differences at walls per compute_horiz_tracer_fluxes.h:74-83
        d_ext = np.empty((nx + 1, N))
        d_ext[1:-1] = d_int
        d_ext[0] = d_int[0]
        d_ext[-1] = d_int[-1]
        if scheme == "c4":
            grad = 0.5 * (d_ext[1:] + d_ext[:-1])    # shape (nx, N)
            FX = 0.5 * (T[:-1] + T[1:] - (1.0 / 3.0) * (grad[1:] - grad[:-1])) * FlxU
        elif scheme == "up3":
            curv = d_ext[1:] - d_ext[:-1]            # shape (nx, N)
            FX = (0.5 * (T[:-1] + T[1:]) * FlxU
                  - (1.0 / 6.0) * (curv[:-1] * np.maximum(FlxU, 0.0)
                                   + curv[1:] * np.minimum(FlxU, 0.0)))
        else:
            raise ValueError(scheme)
        div = np.zeros((nx, N))
        div[:-1] += FX
        div[1:] -= FX
        return -div / g.V


def kappa_from_u(g, u_face):
    """Exact UCLA-ROMS diff3u = sqrt(|u| dx^3 / 12) (step3d_uv2.F:595)."""
    return np.sqrt(np.abs(u_face) * (g.dx ** 3) / 12.0)


def apply_biharmonic(Q, g, T):
    """-L(L T) where L = V^{-1} Q."""
    if Q is None:
        return np.zeros_like(T)
    LT = R.apply(Q, g, T)
    return -R.apply(Q, g, LT)


def make_Q(g, rho, kap, mode, gstar=None, sigma_rule="bilinear",
           surface_fallback=None):
    """Construct integrated-tendency matrix Q for named dissipation mode."""
    if mode in ("up3", "c4"):
        return None
    if mode == "sigma":
        return R.sigma_Q(g, kap)
    if mode == "triad_clip":
        # Clipping legacy local triads; needs strictly monotone rho
        rho_m = np.array(rho, dtype=float)
        eps = 1e-10 * max(float(np.max(np.abs(rho_m))), 1.0)
        for k in range(g.N - 2, -1, -1):
            rho_m[:, k] = np.maximum(rho_m[:, k], rho_m[:, k + 1] + eps)
        return R.triad_Q(g, rho_m, kap, switching=True, alpha_max=2.0)
    if mode == "nonlocal":
        return R.nonlocal_Q(g, rho, kap, gstar=gstar, sigma_rule=sigma_rule,
                            surface_fallback=surface_fallback)
    raise ValueError(mode)


def step_lfam3(g, T_n, T_nm1, dt, FlxU, Q, adv_scheme, first_step=False,
               diff_substeps=1):
    """One UCLA-ROMS LF-AM3 predictor-corrector step (pre_step3d4S + step3d_t_ISO).
    For UP3: adv_scheme='up3', Q=None.
    For split schemes: adv_scheme='c4', Q = Laplacian matrix (biharmonic lagged at T_n).
    diff_substeps > 1 mimics STABILIZE for clipped triads so their physics can still
    be compared even where unstabilized explicit stepping blows up."""
    if first_step:
        dtau, cf_stp, cf_bak = 0.5 * dt, 1.0, 0.0
    else:
        dtau, cf_stp, cf_bak = (5.0 / 6.0) * dt, 2.0 / 3.0, 1.0 / 3.0
    T_half = (cf_stp * T_n + cf_bak * T_nm1
              + dtau * horiz_adv_tend(g, T_n, FlxU, scheme=adv_scheme))
    T_adv = T_n + dt * horiz_adv_tend(g, T_half, FlxU, scheme=adv_scheme)
    if Q is None:
        return T_adv
    if diff_substeps == 1:
        return T_adv + dt * apply_biharmonic(Q, g, T_n)
    # Operator-split substepped biharmonic on T_n (preserves exact mass & variance decay)
    Td = T_n.copy()
    dt_s = dt / diff_substeps
    for _ in range(diff_substeps):
        Td = Td + dt_s * apply_biharmonic(Q, g, Td)
    return T_adv + (Td - T_n)


def verify_harness():
    """Built-in sanity checks before any experiment runs."""
    rng = np.random.default_rng(1234)
    g = R.Grid(16, 10, 1000.0, 100.0, periodic=True)
    u0 = 0.7
    FlxU = u0 * 0.5 * (g.Hz + np.roll(g.Hz, -1, axis=0))
    kap = kappa_from_u(g, np.full((g.nfaces, g.N), u0))
    T = rng.standard_normal((g.nx, g.N))

    # 1. Exact algebraic identity: UP3 == C4 - L_sigma^2 on uniform u & flat grid
    a_up3 = horiz_adv_tend(g, T, FlxU, scheme="up3")
    a_c4 = horiz_adv_tend(g, T, FlxU, scheme="c4")
    Qs = R.sigma_Q(g, kap)
    d_sig = apply_biharmonic(Qs, g, T)
    err_id = np.max(np.abs(a_up3 - (a_c4 + d_sig))) / np.max(np.abs(a_up3))
    assert err_id <= 1e-13, f"UP3 != C4 - L_sigma^2: {err_id}"

    # 2. Exact conservation and constancy preservation (periodic & walled)
    for per in (True, False):
        h = np.linspace(80.0, 160.0, 12) if not per else 100.0
        g2 = roms_grid(12, 12, 1000.0, h, 6.0, 2.0, 0.1, periodic=per)
        # Constant volume flux per level -> divergence-free (w_sigma = 0)
        Flx2 = np.full((g2.nfaces, g2.N), 5.0)
        T2 = rng.standard_normal((12, 12))
        ones = np.ones((12, 12))
        for sch in ("c4", "up3"):
            tnd = horiz_adv_tend(g2, T2, Flx2, scheme=sch)
            cons = abs(np.sum(g2.V * tnd)) / np.sum(g2.V * np.abs(tnd))
            assert cons <= 1e-14, (per, sch, cons)
            if per:
                c_err = np.max(np.abs(horiz_adv_tend(g2, ones, Flx2, scheme=sch)))
                assert c_err <= 1e-14, (per, sch, c_err)

    print(f"[verify] PASS: UP3 == C4 - L_sigma^2 (rel {err_id:.1e}); "
          f"mass conservation & constancy <= 1e-14")


# =====================================================================
# 2. Experiment A1: Exact LF-AM3 mode amplification & CFL stability
# =====================================================================
def lfam3_companion(A_mat, D_mat, dt):
    """Exact linear companion matrix for (T^n, T^{n-1}) -> (T^{n+1}, T^n):
      T^{n+1/2} = (2/3) T^n + (1/3) T^{n-1} + (5/6) dt A T^n
      T^{n+1}   = T^n + dt A T^{n+1/2} + dt D T^n
    """
    n = A_mat.shape[0]
    I = np.eye(n)
    B1 = I + (2.0 / 3.0) * dt * A_mat + (5.0 / 6.0) * (dt ** 2) * (A_mat @ A_mat) + dt * D_mat
    B2 = (1.0 / 3.0) * dt * A_mat
    M = np.block([[B1, B2], [I, np.zeros((n, n))]])
    return M


def adv_matrix_1d_per(nx, dx, u0, scheme):
    """Exact 1D periodic advection matrix A (size nx x nx) for uniform u0."""
    g1 = R.Grid(nx, 2, dx, 2.0, periodic=True)
    FlxU = u0 * g1.Hz
    A = np.zeros((nx, nx))
    for j in range(nx):
        e = np.zeros((nx, 2))
        e[j, 0] = 1.0
        A[:, j] = horiz_adv_tend(g1, e, FlxU, scheme=scheme)[:, 0]
    return A


def run_A1():
    print("\n" + "=" * 72)
    print("EXPERIMENT A1: Frozen planar modes (exact LF-AM3 amplification) & CFL")
    print("=" * 72)
    nx, N, dx, u0 = 16, 16, 1000.0, 1.0
    g = R.Grid(nx, N, dx, float(N) * 10.0, periodic=True)  # dz = 10 m, dx/dz = 100
    dz = 10.0
    A_c4_1d = adv_matrix_1d_per(nx, dx, u0, "c4")
    A_up3_1d = adv_matrix_1d_per(nx, dx, u0, "up3")
    I_z = np.eye(N)
    A_c4 = np.kron(A_c4_1d, I_z)
    A_up3 = np.kron(A_up3_1d, I_z)
    kap = kappa_from_u(g, np.full((nx, N), u0))

    # Helper: measure effective per-step |mu| on a given initial mode via 20 LF-AM3 steps
    def mode_decay(T0, mode, rho, dt, nsteps=20):
        Q = make_Q(g, rho, kap, mode)
        adv = "up3" if mode == "up3" else "c4"
        FlxU = u0 * g.Hz
        Tn = T0.copy()
        Tnm1 = T0.copy()
        n0 = R.vnorm(g, T0)
        for s in range(nsteps):
            Tnp1 = step_lfam3(g, Tn, Tnm1, dt, FlxU, Q, adv, first_step=(s == 0))
            Tnm1, Tn = Tn, Tnp1
        return (R.vnorm(g, Tn) / n0) ** (1.0 / nsteps)

    # First check exact spectral radius on a periodic-in-x, finite-in-z grid (with planar isopycnals)
    cfl = 0.5
    dt = cfl * dx / u0
    out_A1 = {"cfl": cfl, "r_sweep": [], "blend_cfl": []}

    print(f"\n[A1a] Per-step amplitude factor |mu| at CFL={cfl} (dx/dz={dx/dz:.0f}, 20 steps)")
    print(f"{'r':>5s} {'scheme':>12s} | {'rho(M)':>7s} | {'null 2dx':>9s} {'baro 2dx':>9s} {'misal 2dx':>9s} {'smooth iso':>10s}")
    print("-" * 74)
    ii = np.arange(nx)[:, None]
    kk = np.arange(N)[None, :]
    # Uniform periodic planar isopycnals in a bounded z column: use a closed-x? No, periodic x
    # needs periodic rho in x!Wait: for planar isopycnals rho = -z + S*x, wrap-around face (nx-1 -> 0)
    # has a density jump unless we use closed walls in x for the planar slope OR evaluate
    # spectral radius on a walled domain with constant inflow? Better: use periodic x with
    # a 1-wavelength tilted domain? No: for a pure Fourier-in-x planar test, measure interior
    # columns on a walled domain OR periodic domain with rho = -z + S*x on interior faces only
    # (periodic in x AND z via wrapped shift). Even cleaner: closed walls in x=0..nx-1 for
    # the matrix check, or evaluate the exact spatial amplification on a 1D-z column with
    # periodic shift? Wait: let's check how `fig_null_mode` in make_figs.py built it!
    # In a walled domain of nx=32, N=24 with a Gaussian envelope in x (or walled domain with
    # pure cosine mode), there is no wrap-around jump in rho!
    # Better yet: on a periodic-in-x grid with uniform slope, the shift between col i and i+1
    # is identical on EVERY face (even face nx-1 -> 0 has the same slope S, i.e., rho_right = rho_left + S*dx)!
    # Let's test on a walled grid with nx=24, N=20 (exact periodic advection on the mode's interior
    # is tested via exact translation, AND exact companion matrix spectral radius on periodic grid
    # with periodic-in-x rho = -z + A*sin(2*pi*x/L) at max slope r!).
    # Wait: for the exact null mode cos(pi*i - pi*k/r) on planar isopycnals, let's build the
    # exact translation-invariant planar operator (face (nx-1, 0) also has shift +r levels) for
    # the exact Fourier / companion-matrix test! Let's check: on a uniform grid, every face
    # has the same rho_R(z) = rho_L(z) + S*dx -> we can assemble Q_planar directly by building
    # ONE 2-column face (0, 1) with rho[0] = -z, rho[1] = -z + S*dx, and tiling it identically
    # around the periodic ring! That is 100% exact and has zero seam!

    def planar_ring_Q(nx_, N_, dx_, dz_, r_val, mode):
        """Exact translation-invariant periodic ring of nx_ columns where every
        face (i -> i+1) sees identical planar slope S = r_val * dz / dx."""
        g2 = R.Grid(2, N_, dx_, N_ * dz_, periodic=False)
        S = r_val * dz_ / dx_
        rho2 = np.stack([-g2.z_r[0], -g2.z_r[1] + S * dx_])
        kap2 = np.full((1, N_), np.sqrt(u0 * dx_ ** 3 / 12.0))
        Q2 = make_Q(g2, rho2, kap2, mode)
        if Q2 is None:
            return None
        Q2d = Q2.toarray()
        Q00 = Q2d[:N_, :N_]
        Q01 = Q2d[:N_, N_:]
        Q10 = Q2d[N_:, :N_]
        Q11 = Q2d[N_:, N_:]
        # On a periodic ring, each column i is the left side of face i and right side of face i-1
        diag_blk = Q00 + Q11
        I_x = sp.eye(nx_, format="csr")
        P_p = sp.diags([np.ones(nx_ - 1), [1.0]], [1, -(nx_ - 1)], shape=(nx_, nx_), format="csr")
        P_m = P_p.T
        Q_ring = (sp.kron(I_x, sp.csr_matrix(diag_blk))
                  + sp.kron(P_p, sp.csr_matrix(Q01))
                  + sp.kron(P_m, sp.csr_matrix(Q10))).tocsr()
        return Q_ring

    for r_val in (0.5, 1.0, 1.5, 2.0, 2.5, 4.0, 10.5):
        # Use tall enough N so interior levels have neutral partners even at r=10.5
        N_use = 36 if r_val > 5.0 else N
        g_r = R.Grid(nx, N_use, dx, float(N_use) * dz, periodic=True)
        A_c4_r = np.kron(A_c4_1d, np.eye(N_use))
        A_up3_r = np.kron(A_up3_1d, np.eye(N_use))
        kk_r = np.arange(N_use)[None, :]
        T_null = np.cos(np.pi * ii - np.pi * kk_r / r_val)
        T_baro = np.cos(np.pi * ii) * np.ones((1, N_use))
        T_mis = np.cos(np.pi * ii - np.pi * kk_r / (2.0 * r_val))
        T_smooth = np.cos(2.0 * np.pi * ii / nx - 2.0 * np.pi * kk_r / (r_val * nx))
        row_r = {"r": r_val, "N": N_use, "schemes": {}}
        for mode in ("up3", "c4", "triad_clip", "nonlocal"):
            Q_ring = planar_ring_Q(nx, N_use, dx, dz, r_val, mode)
            if mode == "up3":
                A_use = A_up3_r
                D_use = np.zeros_like(A_up3_r)
            else:
                A_use = A_c4_r
                if Q_ring is None:
                    D_use = np.zeros_like(A_c4_r)
                else:
                    Vinv = 1.0 / g_r.V.ravel()
                    L_mat = Vinv[:, None] * Q_ring.toarray()
                    D_use = -(L_mat @ L_mat)
            M = lfam3_companion(A_use, D_use, dt)
            rho_M = float(np.max(np.abs(np.linalg.eigvals(M))))

            def decay_vec(T0):
                v_n = T0.ravel().copy()
                v_nm1 = T0.ravel().copy()
                adv_v = A_use @ v_n
                v_half = v_n + 0.5 * dt * adv_v
                v_np1 = v_n + dt * (A_use @ v_half) + dt * (D_use @ v_n)
                v_nm1, v_n = v_n, v_np1
                for _ in range(9):
                    v_half = (2.0 / 3.0) * v_n + (1.0 / 3.0) * v_nm1 + (5.0 / 6.0) * dt * (A_use @ v_n)
                    v_np1 = v_n + dt * (A_use @ v_half) + dt * (D_use @ v_n)
                    v_nm1, v_n = v_n, v_np1
                pad = min(int(np.ceil(r_val)) + 1, N_use // 2 - 2)
                a0 = T0[:, pad:N_use - pad]
                a1 = v_n.reshape(nx, N_use)[:, pad:N_use - pad]
                return float((np.linalg.norm(a1) / np.linalg.norm(a0)) ** 0.1)

            d_null = decay_vec(T_null)
            d_baro = decay_vec(T_baro)
            d_mis = decay_vec(T_mis)
            d_sm = decay_vec(T_smooth)
            print(f"{r_val:5.1f} {mode:>12s} | {rho_M:7.4f} | {d_null:9.5f} {d_baro:9.5f} {d_mis:9.5f} {d_sm:10.6f}")
            row_r["schemes"][mode] = {
                "rho_M": rho_M, "null_2dx": d_null, "baro_2dx": d_baro,
                "misal_2dx": d_mis, "smooth_iso": d_sm
            }
        out_A1["r_sweep"].append(row_r)
        print("-" * 74)

    # [A1b] Explicit LF-AM3 CFL stability limit across the three sigma rules
    # on smooth ROMS mixed-layer front & outcropping front (where built reached lam=4.83)
    print("\n[A1b] Explicit LF-AM3 CFL stability limit (max CFL with rho(M) <= 1.0001)")
    g_ml = roms_grid(12, 24, 1000.0, 200.0, 6.0, 2.0, 0.1, periodic=True)
    x_ml = np.arange(12) * 1000.0
    # Mixed layer varying depth 25 m .. 95 m over tilted pycnocline
    h_ml = 60.0 + 35.0 * np.sin(2.0 * np.pi * x_ml / (12.0 * 1000.0))
    z = g_ml.z_r
    rho_ml = np.empty_like(z)
    for i in range(12):
        below = np.maximum(-z[i] - h_ml[i], 0.0)
        rho_ml[i] = 1025.0 + 0.0001 * (-z[i]) + 0.012 * below + 0.08 * np.sin(2.0 * np.pi * x_ml[i] / 12000.0)
    gs_ml = 0.002  # ~16% of interior stratification
    A_c4_ml = np.kron(adv_matrix_1d_per(12, 1000.0, u0, "c4"), np.eye(24))
    kap_ml = kappa_from_u(g_ml, np.full((12, 24), u0))
    Vinv_ml = 1.0 / g_ml.V.ravel()
    print(f"{'sigma_rule':>12s} | {'lam*dx^2/kap':>12s} | {'CFL_max (LF-AM3)':>16s} | {'rho(M)@CFL=0.8':>14s} | {'rho(M)@CFL=1.0':>14s}")
    for rule in ("bilinear", "half", "max"):
        Q_ml = R.nonlocal_Q(g_ml, rho_ml, kap_ml, gstar=gs_ml, sigma_rule=rule)
        lam = float(R.lam_max(Q_ml, g_ml) * g_ml.dx ** 2 / kap_ml.max())
        L_ml = Vinv_ml[:, None] * Q_ml.toarray()
        D_ml = -(L_ml @ L_ml)
        # Binary search CFL_max where spectral radius <= 1 + 1e-4
        lo, hi = 0.1, 1.3
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            rm = float(np.max(np.abs(np.linalg.eigvals(lfam3_companion(A_c4_ml, D_ml, mid * 1000.0 / u0)))))
            if rm <= 1.0001:
                lo = mid
            else:
                hi = mid
        r08 = float(np.max(np.abs(np.linalg.eigvals(lfam3_companion(A_c4_ml, D_ml, 0.8 * 1000.0 / u0)))))
        r10 = float(np.max(np.abs(np.linalg.eigvals(lfam3_companion(A_c4_ml, D_ml, 1.0 * 1000.0 / u0)))))
        print(f"{rule:>12s} | {lam:12.3f} | {lo:16.3f} | {r08:14.4f} | {r10:14.4f}")
        out_A1["blend_cfl"].append({
            "sigma_rule": rule, "lam": lam, "cfl_max": lo, "rho_08": r08, "rho_10": r10
        })
    return out_A1


# =====================================================================
# 3. Experiment A2: Translating mixed-layer front (all 3 sigma rules)
# =====================================================================
def ml_front_profile(g, x_shift):
    """Smoothly varying mixed-layer depth over a tilted pycnocline on periodic ROMS grid."""
    Lx = g.nx * g.dx
    x = (np.arange(g.nx) * g.dx - x_shift) % Lx
    phi = 2.0 * np.pi * x / Lx
    # Sharp-ish transition in MLD from 25 m to 95 m (tanh front on periodic ring)
    s = np.cos(phi)
    h_ml = 60.0 + 35.0 * np.tanh(2.5 * s) / np.tanh(2.5)   # 25..95 m
    z = g.z_r                                              # -200..0 m
    depth = -z
    # Smooth transition of stratification at base of mixed layer (width 8 m)
    w_tr = 8.0
    below = 0.5 * ((depth - h_ml[:, None]) + np.sqrt((depth - h_ml[:, None]) ** 2 + w_tr ** 2))
    # Weak background stratification in ML (1e-4 kg/m^4), strong in pycnocline (0.015 kg/m^4)
    # Plus horizontal tilt of pycnocline isopycnals (r ~ 3-5)
    tilt_iso = 0.25 * np.sin(phi)[:, None]                 # ~17 m vertical shift -> slope ~ 0.002-0.006, r ~ 2-5
    rho = 1025.0 + 1e-4 * depth + 0.015 * below + tilt_iso
    return rho


def highpass_2dx(F):
    """Horizontal second-difference high-pass RMS: measures 2*dx grid-scale noise."""
    d2 = np.roll(F, -1, axis=0) - 2.0 * F + np.roll(F, 1, axis=0)
    return float(np.sqrt(np.mean((0.25 * d2) ** 2)))


def run_A2():
    print("\n" + "=" * 72)
    print("EXPERIMENT A2: Translating mixed-layer front (3 sigma rules vs UP3/C4/triads)")
    print("=" * 72)
    nx, N, dx, H = 48, 40, 1000.0, 200.0
    g = roms_grid(nx, N, dx, H, 6.0, 2.0, 0.1, periodic=True)
    u0 = 0.5
    cfl = 0.5
    dt = cfl * dx / u0
    n_transits = 2
    nsteps = int(round(n_transits * nx / cfl))   # 192 steps = 2 full domain transits
    FlxU = u0 * g.Hz
    kap = kappa_from_u(g, np.full((nx, N), u0))
    gs = 0.0025                                  # blend activates at ~17% of pycnocline d rho/dz

    rho0 = ml_front_profile(g, 0.0)
    _, th0 = R.stratification(g, rho0, gs)
    # Measure r distribution in stratified interior
    drx = np.abs(np.roll(rho0, -1, axis=0) - rho0)
    drz = np.maximum(rho0[:, :-1] - rho0[:, 1:], 1e-12)
    r_est = drx[:, :-1] / drz
    strat_interior = th0[:, :-1] == 1.0
    print(f"Grid: nx={nx}, N={N} (ROMS ts=6,tb=2), CFL={cfl}, steps={nsteps} ({n_transits} transits)")
    print(f"Stratified cells (theta=1): {int((th0==1).sum())}/{nx*N}, "
          f"mixed (theta<0.1): {int((th0<0.1).sum())}/{nx*N}, "
          f"max r in strat interior: {r_est[strat_interior].max():.2f}")

    # Perturbation: localized 2*dx checkerboard noise around the mixed-layer front
    rng = np.random.default_rng(2026)
    noise_mask = ((th0 > 0.05) & (th0 < 0.99)) | (
        (np.roll(th0, 1, axis=0) < 0.5) & (th0 > 0.5)
    ) | ((np.roll(th0, -1, axis=0) < 0.5) & (th0 > 0.5))
    # Broaden by 1 col so it straddles the stratified/mixed interface
    noise_mask = noise_mask | np.roll(noise_mask, 1, axis=0) | np.roll(noise_mask, -1, axis=0)
    # Mix of 2*dx checkerboard and random grid-scale perturbation
    ii = np.arange(nx)[:, None]
    pert = 0.05 * ((-1.0) ** ii * 0.7 + 0.3 * rng.standard_normal((nx, N))) * noise_mask
    hp0 = highpass_2dx(pert)

    configs = [
        ("up3",          "up3",        None,       None, 1),
        ("c4_undamped",  "c4",         None,       None, 1),
        ("triad_clip",   "triad_clip", None,       None, 1),
        ("triad_stab*",  "triad_clip", None,       None, 24),
        ("nl_bilinear",  "nonlocal",   "bilinear", None, 1),
        ("nl_half",      "nonlocal",   "half",     None, 1),
        ("nl_max",       "nonlocal",   "max",      None, 1),
    ]

    results = {"A2a_passive_clean": {}, "A2a_passive_noisy": {}, "A2b_self_adv_rho": {}}

    # ---- A2a: Analytically translated rho(x - u*t, z), passive tracer T ----
    print("\n[A2a] Passive tracer T advected with analytically translated rho(x - u*t, z)")
    print("      (*triad_stab uses 24 diffusion substeps to mimic STABILIZE)")
    print(f"{'scheme':>13s} | {'clean err(th=1)':>15s} {'clean err(all)':>14s} {'overshoot':>10s} | "
          f"{'noise hp/hp0':>12s} {'noise err(th=1)':>15s} | {'max lam':>7s}")
    print("-" * 102)
    rho_final_exact = ml_front_profile(g, u0 * nsteps * dt)
    _, th_fin = R.stratification(g, rho_final_exact, gs)
    strat_fin = th_fin == 1.0

    for label, mode, srule, sfb, nsub in configs:
        adv = "up3" if mode == "up3" else "c4"
        Tc, Tc_m1 = rho0.copy(), rho0.copy()
        Tn, Tn_m1 = (rho0 + pert).copy(), (rho0 + pert).copy()
        max_lam = 0.0
        blew_up = False
        for s in range(nsteps):
            rho_t = ml_front_profile(g, u0 * s * dt)
            Q = make_Q(g, rho_t, kap, mode, gstar=gs, sigma_rule=srule or "bilinear",
                       surface_fallback=sfb)
            if Q is not None and s % 24 == 0:
                max_lam = max(max_lam, float(R.lam_max(Q, g) * g.dx ** 2 / kap.max()))
            Tc_p1 = step_lfam3(g, Tc, Tc_m1, dt, FlxU, Q, adv, first_step=(s == 0),
                               diff_substeps=nsub)
            Tn_p1 = step_lfam3(g, Tn, Tn_m1, dt, FlxU, Q, adv, first_step=(s == 0),
                               diff_substeps=nsub)
            Tc_m1, Tc = Tc, Tc_p1
            Tn_m1, Tn = Tn, Tn_p1
            if (not np.all(np.isfinite(Tc))) or np.max(np.abs(Tc)) > 1e6:
                blew_up = True
                break

        if blew_up:
            print(f"{label:>13s} | {'BLOWUP':>15s} {'BLOWUP':>14s} {'BLOWUP':>10s} | "
                  f"{'BLOWUP':>12s} {'BLOWUP':>15s} | {max_lam:7.2f}")
            results["A2a_passive_clean"][label] = {"blowup": True, "max_lam": max_lam}
            results["A2a_passive_noisy"][label] = {"blowup": True}
            continue

        err_c = Tc - rho_final_exact
        err_c_strat = float(np.sqrt(np.sum(g.V[strat_fin] * err_c[strat_fin] ** 2)
                                    / np.sum(g.V[strat_fin])))
        err_c_all = float(R.vnorm(g, err_c) / np.sqrt(np.sum(g.V)))
        ovr = max(float(Tc.max() - rho0.max()), float(rho0.min() - Tc.min()), 0.0)

        diff_n = Tn - Tc   # exact evolution of the noise perturbation (linear in T!)
        hp_ratio = highpass_2dx(diff_n) / hp0
        err_n_strat = float(np.sqrt(np.sum(g.V[strat_fin] * (Tn - rho_final_exact)[strat_fin] ** 2)
                                    / np.sum(g.V[strat_fin])))
        print(f"{label:>13s} | {err_c_strat:15.5f} {err_c_all:14.5f} {ovr:10.5f} | "
              f"{hp_ratio:12.5f} {err_n_strat:15.5f} | {max_lam:7.2f}")
        results["A2a_passive_clean"][label] = {
            "err_strat": err_c_strat, "err_all": err_c_all, "overshoot": ovr, "max_lam": max_lam
        }
        results["A2a_passive_noisy"][label] = {
            "hp_ratio": hp_ratio, "err_strat": err_n_strat
        }

    # ---- A2b: Self-advected density rho (tests active-tracer / L rho = 0 premise!) ----
    print("\n[A2b] Self-advected density rho (same operator steps rho itself, 2 transits)")
    print(f"{'scheme':>13s} | {'err(th=1)':>10s} {'err(all)':>10s} | {'2dx hp(th=1)':>12s} {'2dx hp(all)':>12s} | {'overshoot':>10s} {'min dRz':>10s}")
    print("-" * 92)
    for label, mode, srule, sfb, nsub in configs:
        adv = "up3" if mode == "up3" else "c4"
        rn, rnm1 = rho0.copy(), rho0.copy()
        blew_up = False
        for s in range(nsteps):
            Q = make_Q(g, rn, kap, mode, gstar=gs, sigma_rule=srule or "bilinear",
                       surface_fallback=sfb)
            rnp1 = step_lfam3(g, rn, rnm1, dt, FlxU, Q, adv, first_step=(s == 0),
                              diff_substeps=nsub)
            rnm1, rn = rn, rnp1
            if (not np.all(np.isfinite(rn))) or np.max(np.abs(rn - rho0)) > 1e3:
                blew_up = True
                break
        if blew_up:
            print(f"{label:>13s} | {'BLOWUP':>10s} {'BLOWUP':>10s} | {'BLOWUP':>12s} {'BLOWUP':>12s} | {'BLOWUP':>10s} {'BLOWUP':>10s}")
            results["A2b_self_adv_rho"][label] = {"blowup": True}
            continue
        err_r = rn - rho_final_exact
        err_r_strat = float(np.sqrt(np.sum(g.V[strat_fin] * err_r[strat_fin] ** 2)
                                    / np.sum(g.V[strat_fin])))
        err_r_all = float(R.vnorm(g, err_r) / np.sqrt(np.sum(g.V)))
        d2_err = 0.25 * (np.roll(err_r, -1, axis=0) - 2.0 * err_r + np.roll(err_r, 1, axis=0))
        hp_err_strat = float(np.sqrt(np.mean(d2_err[strat_fin] ** 2)))
        hp_err_all = float(np.sqrt(np.mean(d2_err ** 2)))
        ovr = max(float(rn.max() - rho0.max()), float(rho0.min() - rn.min()), 0.0)
        min_drz = float(np.min(rn[:, :-1] - rn[:, 1:]))
        print(f"{label:>13s} | {err_r_strat:10.5f} {err_r_all:10.5f} | {hp_err_strat:12.6f} {hp_err_all:12.6f} | {ovr:10.5f} {min_drz:10.2e}")
        results["A2b_self_adv_rho"][label] = {
            "err_strat": err_r_strat, "err_all": err_r_all,
            "hp_err_strat": hp_err_strat, "hp_err_all": hp_err_all,
            "overshoot": ovr, "min_drz": min_drz
        }
    return results


# =====================================================================
# 4. Experiment A3: Zero-row cells (warm filament + sloping bottom)
# =====================================================================
def filament_rho(g, x_shift):
    """Gemini's warm filament, stratified to the surface (theta = 1 everywhere)."""
    Lx = g.nx * g.dx
    x = np.arange(g.nx) * g.dx
    # Periodic distance from filament core at x_c = (0.5*Lx + x_shift) mod Lx
    xc = (0.5 * Lx + x_shift) % Lx
    d = ((x - xc + 0.5 * Lx) % Lx) - 0.5 * Lx
    w = 2.0 * g.dx
    return -g.z_r - 0.12 * np.exp(-((d / w) ** 2))[:, None]


def run_A3():
    print("\n" + "=" * 72)
    print("EXPERIMENT A3: Zero-row cells (warm filament & sloping bottom)")
    print("=" * 72)
    nx, N, dx = 32, 40, 1.0
    g = roms_grid(nx, N, dx, 1.0, 6.0, 2.0, 0.1, periodic=True)
    gs = 0.05   # theta = 1 everywhere (d rho/dz = 1 >> 0.05)
    u0 = 1.0
    cfl = 0.5
    dt = cfl * dx / u0
    nsteps = int(round(2 * nx / cfl))  # 128 steps = 2 full transits
    FlxU = u0 * g.Hz
    kap = kappa_from_u(g, np.full((nx, N), u0))

    rho0 = filament_rho(g, 0.0)
    Q0 = R.nonlocal_Q(g, rho0, kap, gstar=gs, sigma_rule="half")
    zero_mask = (np.abs(Q0.diagonal()) < 1e-15).reshape(nx, N)
    print(f"[A3a] Warm filament (nx={nx}, N={N}, theta=1 everywhere): "
          f"{int(zero_mask.sum())} zero-row cells at core (col {np.where(zero_mask.any(axis=1))[0].tolist()})")

    # Build three sub-tests on the warm filament:
    # (1) Translating impulse placed strictly on the zero-row cells
    T_imp0 = zero_mask.astype(float)
    # (2) Passive sharp top-hat tracer blob advected across the filament
    #     (tests undershoot/overshoot in the zero-row core)
    x = np.arange(nx) * dx
    T_blob0 = np.where(np.abs(x - 0.5 * nx * dx) <= 4.0 * dx, 1.0, 0.0)[:, None] * np.ones((1, N))
    # (3) Stationary filament + weak oscillating / zero advection? Test pure stagnant (u=1 in kappa
    #     from background shear/wave, or small velocity u=0.05) vs translating (u=1.0)
    #     Actually: in a translating filament, if rho translates with u0, the zero-row cells
    #     MOVE WITH THE IMPULSE! That's the hardest case: the impulse rides inside the core!
    #     Let's also check a static filament with background u0 sweeping tracer THROUGH the core.

    configs = [
        ("up3",            "up3",      None,       None),
        ("c4_undamped",    "c4",       None,       None),
        ("nl_half_zf",     "nonlocal", "half",     None),
        ("nl_half_sf",     "nonlocal", "half",     "surface"),
        ("nl_bilin_zf",    "nonlocal", "bilinear", None),
        ("nl_bilin_sf",    "nonlocal", "bilinear", "surface"),
        ("nl_max_zf",      "nonlocal", "max",      None),
        ("nl_max_sf",      "nonlocal", "max",      "surface"),
    ]

    results = {"A3a_impulse_riding": {}, "A3a_blob_through": {},
               "A3a_self_adv_filament": {}, "A3b_sloping_bottom": {}}

    print("\n[A3a-1] Impulse riding inside translating filament core (2 transits)")
    print("[A3a-2] Sharp tracer step (0..1) advected through static filament (2 transits)")
    print("[A3a-3] Self-advected warm filament density rho (2 transits)")
    print(f"{'scheme':>14s} | {'imp norm':>9s} {'imp max':>9s} | {'blob under':>10s} {'blob hp':>9s} | "
          f"{'rho err':>9s} {'rho hp_err':>10s} {'rho over':>9s}")
    print("-" * 100)

    n_imp0 = R.vnorm(g, T_imp0)
    rho_fin_ex = filament_rho(g, u0 * nsteps * dt)
    for label, mode, srule, sfb in configs:
        adv = "up3" if mode == "up3" else "c4"
        # (1) Impulse riding with translating filament
        Ti, Tim1 = T_imp0.copy(), T_imp0.copy()
        for s in range(nsteps):
            rho_t = filament_rho(g, u0 * s * dt)
            Q = make_Q(g, rho_t, kap, mode, gstar=gs, sigma_rule=srule or "half",
                       surface_fallback=sfb)
            Tip1 = step_lfam3(g, Ti, Tim1, dt, FlxU, Q, adv, first_step=(s == 0))
            Tim1, Ti = Ti, Tip1
        imp_norm = float(R.vnorm(g, Ti) / n_imp0)
        imp_max = float(np.max(np.abs(Ti)))

        # (2) Passive sharp blob advected through static filament (core stays at col 16)
        Q_stat = make_Q(g, rho0, kap, mode, gstar=gs, sigma_rule=srule or "half",
                        surface_fallback=sfb)
        Tb, Tbm1 = T_blob0.copy(), T_blob0.copy()
        for s in range(nsteps):
            Tbp1 = step_lfam3(g, Tb, Tbm1, dt, FlxU, Q_stat, adv, first_step=(s == 0))
            Tbm1, Tb = Tb, Tbp1
        blob_under = float(max(0.0, -Tb.min()))
        blob_hp = highpass_2dx(Tb)

        # (3) Self-advected warm filament density rho
        rn, rnm1 = rho0.copy(), rho0.copy()
        for s in range(nsteps):
            Q = make_Q(g, rn, kap, mode, gstar=gs, sigma_rule=srule or "half",
                       surface_fallback=sfb)
            rnp1 = step_lfam3(g, rn, rnm1, dt, FlxU, Q, adv, first_step=(s == 0))
            rnm1, rn = rn, rnp1
        err_r = rn - rho_fin_ex
        rho_err = float(R.vnorm(g, err_r) / np.sqrt(np.sum(g.V)))
        rho_hp = highpass_2dx(err_r)
        rho_ovr = float(max(0.0, rn.max() - rho0.max(), rho0.min() - rn.min()))

        print(f"{label:>14s} | {imp_norm:9.4f} {imp_max:9.4f} | {blob_under:10.5f} {blob_hp:9.5f} | "
              f"{rho_err:9.6f} {rho_hp:10.6f} {rho_ovr:9.6f}")
        results["A3a_impulse_riding"][label] = {"norm_ratio": imp_norm, "max_abs": imp_max}
        results["A3a_blob_through"][label] = {"undershoot": blob_under, "hp": blob_hp}
        results["A3a_self_adv_filament"][label] = {
            "err": rho_err, "hp_err": rho_hp, "overshoot": rho_ovr
        }

    # ---- A3a-4: Stagnant & tidal-slosh warm-filament core (zero-flux vs surface fallback) ----
    print("\n[A3a-4] Zero-row impulse in stagnant core (pure biharmonic) and tidal slosh (+/-0.76 dx)")
    results["A3a_stagnant_slosh"] = {}
    omega = 2.0 * np.pi / 32.0
    print(f"{'scheme':>14s} | {'stagnant norm':>13s} {'stagnant max':>12s} | {'slosh norm':>10s} {'slosh max':>10s}")
    print("-" * 72)
    for label, mode, sfb in [
        ("up3",        "up3",      None),
        ("c4",         "c4",       None),
        ("nl_half_zf", "nonlocal", None),
        ("nl_half_sf", "nonlocal", "surface"),
    ]:
        # Stagnant core (40 steps, dt=0.5, unit-u kappa)
        if mode == "nonlocal":
            Q_st = R.nonlocal_Q(g, rho0, kap, gstar=gs, sigma_rule="half", surface_fallback=sfb)
            Tst = T_imp0.copy()
            for _ in range(40):
                Tst = Tst + 0.5 * apply_biharmonic(Q_st, g, Tst)
            st_n, st_m = float(R.vnorm(g, Tst) / n_imp0), float(np.max(np.abs(Tst)))
        else:
            st_n, st_m = float("nan"), float("nan")
        # Tidal slosh (128 steps = 4 periods, u = 0.3*sin(omega*s))
        adv = "up3" if mode == "up3" else "c4"
        Ts, Tsm1 = T_imp0.copy(), T_imp0.copy()
        for s in range(128):
            u_t = 0.3 * np.sin(omega * s)
            x_sh = (0.3 * dt / omega) * (1.0 - np.cos(omega * s))
            Flx_t = u_t * g.Hz
            kap_t = kappa_from_u(g, np.full((nx, N), abs(u_t)))
            rho_t = filament_rho(g, x_sh)
            Q_t = make_Q(g, rho_t, kap_t, mode, gstar=gs, sigma_rule="half", surface_fallback=sfb)
            Tsp1 = step_lfam3(g, Ts, Tsm1, dt, Flx_t, Q_t, adv, first_step=(s == 0))
            Tsm1, Ts = Ts, Tsp1
        sl_n, sl_m = float(R.vnorm(g, Ts) / n_imp0), float(np.max(np.abs(Ts)))
        st_str = f"{st_n:13.4f} {st_m:12.4f}" if np.isfinite(st_n) else f"{'n/a':>13s} {'n/a':>12s}"
        print(f"{label:>14s} | {st_str} | {sl_n:10.4f} {sl_m:10.4f}")
        results["A3a_stagnant_slosh"][label] = {
            "stagnant_norm": st_n if np.isfinite(st_n) else None,
            "stagnant_max": st_m if np.isfinite(st_m) else None,
            "slosh_norm": sl_n, "slosh_max": sl_m
        }

    # ---- A3b: Sloping bottom with flat isopycnals (verify bottom zero-flux untouched) ----
    print("\n[A3b] Sloping bottom with flat isopycnals (bottom no-partner cells, 1 transit)")
    nx_b, N_b, dx_b = 32, 30, 1000.0
    xb = np.arange(nx_b) * dx_b
    h_b = 150.0 - 75.0 * np.exp(-((xb - 0.5 * nx_b * dx_b) / (5.0 * dx_b)) ** 2)
    gb = roms_grid(nx_b, N_b, dx_b, h_b, 6.0, 2.0, 0.1, periodic=True)
    rho_b = -gb.z_r / 100.0   # flat isopycnals, d rho/dz = 0.01
    # Check grid r over the ridge
    drx_b = np.abs(np.roll(rho_b, -1, axis=0) - rho_b)
    drz_b = rho_b[:, :-1] - rho_b[:, 1:]
    print(f"Ridge depth {h_b.min():.0f}..{h_b.max():.0f} m, max grid r = {(drx_b[:, :-1]/drz_b).max():.2f}")
    # Divergence-free sigma-parallel flow: constant layer volume flux FlxU = const
    FlxU_b = np.full((nx_b, N_b), 0.5 * np.min(gb.Hz))
    Hz_f = 0.5 * (gb.Hz + np.roll(gb.Hz, -1, axis=0))
    u_face_b = FlxU_b / Hz_f
    kap_b = kappa_from_u(gb, u_face_b)
    dt_b = 0.4 * dx_b / np.max(u_face_b)
    nsteps_b = 80
    # Smooth nonlinear f(rho) tracer (exact neutral tendency = 0; sigma-parallel advection
    # moves water along sigma so we compare ONLY pure diffusion tendency AND advected f(rho)
    # Wait: if flow follows sigma over a ridge while isopycnals are flat, advection itself
    # crosses isopycnals! For pure diapycnal leakage check over a ridge, apply 80 diffusion steps
    # with the flow-sized kappa, measuring spurious drift of T = tanh((rho - rho_mid)/0.25)!)
    T0_b = np.tanh((rho_b - np.mean(rho_b)) / 0.25)
    gs_b = 0.001
    print(f"{'scheme':>14s} | {'spurious dT (all)':>17s} | {'spurious dT (bot half)':>22s}")
    print("-" * 60)
    for label, mode, srule, sfb in [
        ("sigma (UP3)",  "sigma",      None,   None),
        ("triad_clip",   "triad_clip", None,   None),
        ("nl_half_zf",   "nonlocal",   "half", None),
        ("nl_half_sf",   "nonlocal",   "half", "surface"),
    ]:
        Q_b = make_Q(gb, rho_b, kap_b, mode, gstar=gs_b, sigma_rule=srule or "half",
                     surface_fallback=sfb)
        T_b = T0_b.copy()
        for _ in range(nsteps_b):
            T_b = T_b + dt_b * apply_biharmonic(Q_b, gb, T_b)
        dT = T_b - T0_b
        err_all = float(R.vnorm(gb, dT) / np.sqrt(np.sum(gb.V)))
        bot = slice(0, N_b // 2)
        err_bot = float(np.sqrt(np.sum(gb.V[:, bot] * dT[:, bot] ** 2)
                                / np.sum(gb.V[:, bot])))
        print(f"{label:>14s} | {err_all:17.3e} | {err_bot:22.3e}")
        results["A3b_sloping_bottom"][label] = {"err_all": err_all, "err_bot": err_bot}
    return results


def main():
    verify_harness()
    out = {
        "A1": run_A1(),
        "A2": run_A2(),
        "A3": run_A3(),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "stepA_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
