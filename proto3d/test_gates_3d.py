"""3D Gate Suite (G3D-1 through G3D-7) for the L_x + L_y nonlocal neutral operator.

Thresholds are fixed ahead of the first run:
  G3D-1  Structure & oracle: loop=matrix (<=1e-13), symmetry (<=1e-14), NSD,
         exact conservation, constants annihilated, biharmonic -L^2 <= 0 on a
         stretched 3D grid with sloping 2D bathymetry, land mask, dx != dy,
         and variable anisotropic kappa_x != kappa_y.
  G3D-2  Exact 2D reduction & axis-exchange symmetry: matches proto2d/redi2d.py
         to <=1e-14 on a uniform-y channel, kappa_y=0, and 1-row masked channel;
         exact (x <-> y) transpose symmetry to <=1e-14.
  G3D-3  Land mask & coastal geometry: complex mask (island, peninsula, 1-cell
         strait, isolated wet pond, sloping shelf) -> zero dry rows/cols, zero
         flux into dry cells, exact T = a + b*rho null space (unblended).
  G3D-4  Exact 2-point halo tile invariance: global -L^2(T) matches tiled
         (2x2), (3x2), (4x3) decompositions with 2-point halo, NO inter-pass
         exchange, and outer corners (|di|+|dj|>2) poisoned with NaN, to <=1e-13
         on both periodic and land-masked walled domains.
  G3D-5  45-degree tilted isopycnals: 2nd-order convergence to directional exact
         operator (order >= 1.9), plus quantitative measurement of the omitted
         O(S_x S_y) cross term relative to the full 3D Redi projector across
         S = 0.005 .. 0.30.
  G3D-6  3D stiffness, continuity across density ties, and blend conditioning
         for all three sigma rules ('bilinear', 'half', 'max') and half-budget
         surface fallback (zero tie jump, bottom-untouched on 3D shelf).
  G3D-7  3D biharmonic resolvent (I + tB L^2) u = f solution convergence on
         curved 3D isopycnals + sloping 2D bathymetry (order >= 1.85).
"""
import os
import sys
import traceback
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "proto2d"))
import redi3d as R3
import redi2d as R2
from test_gates import roms_sw

RESULTS = []


def note(gate, text):
    RESULTS.append((gate, text))


def relmax(a, b):
    denom = max(float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b)) / denom)


def roms_grid_3d(nx, ny, N, dx, dy, h, mask=None, ts=6.0, tb=2.0, hcr=0.1,
                 periodic_x=False, periodic_y=False):
    h_arr = np.broadcast_to(np.asarray(h, dtype=float), (nx, ny)).copy()
    sw = roms_sw(N, ts, tb, hcr)
    return R3.Grid3D(nx, ny, N, dx, dy, h_arr, mask=mask,
                     periodic_x=periodic_x, periodic_y=periodic_y, s_w=sw)


def complex_mask(nx, ny):
    """Coastal mask with an island, a peninsula, a 1-cell strait, and an isolated pond."""
    m = np.ones((nx, ny), dtype=bool)
    # Coastal land wall on south-west corner (peninsula)
    m[0:2, 0:3] = False
    # Island in the middle leaving a 1-cell strait
    m[nx // 2 - 1:nx // 2 + 1, ny // 2] = False
    # Land border around an isolated 1x1 wet pond at (nx-2, ny-2)
    if nx >= 6 and ny >= 6:
        m[nx - 3:, ny - 3:] = False
        m[nx - 2, ny - 2] = True
    return m


def gate_G3D_1_structure_and_oracle():
    rng = np.random.default_rng(301)
    nx, ny, N = 7, 6, 10
    x = np.arange(nx)[:, None]
    y = np.arange(ny)[None, :]
    h = 80.0 + 40.0 * (x / nx) + 30.0 * (y / ny)
    mask = complex_mask(nx, ny)
    g = roms_grid_3d(nx, ny, N, dx=1000.0, dy=1400.0, h=h, mask=mask)
    rho = 1025.0 - 0.015 * g.z_r + 0.08 * x[:, :, None] - 0.05 * y[:, :, None]
    # Add an unstable inversion pocket when blended
    rho_u = rho.copy()
    rho_u[3, 2, 5] = rho_u[3, 2, 7] - 0.05
    kx = rng.uniform(0.3, 1.7, size=(g.nfx, ny, N))
    ky = rng.uniform(0.4, 2.1, size=(nx, g.nfy, N))
    T = rng.standard_normal((nx, ny, N))

    for tag, r_in, gs, srule, sfb in [
        ("unblended", rho, None, "half", None),
        ("blend-half", rho_u, 0.003, "half", None),
        ("blend-half-sf", rho_u, 0.003, "half", "surface"),
    ]:
        Q = R3.nonlocal_Q_3d(g, r_in, kx, ky, gstar=gs, sigma_rule=srule,
                             surface_fallback=sfb)
        LT_mat = R3.apply_3d(Q, g, T)
        LT_ref = R3.apply_nonlocal_3d_reference(g, r_in, T, kx, ky, gstar=gs,
                                                sigma_rule=srule, surface_fallback=sfb)
        err_ref = relmax(LT_ref, LT_mat)
        err_sym = float(np.max(np.abs((Q - Q.T).toarray()))
                        / max(float(np.max(np.abs(Q.toarray()))), 1e-30))
        # Eigenvalues on wet cells: max must be <= 0 (NSD)
        wet = np.repeat(g.mask.ravel(), N)
        Qw = Q[wet][:, wet].toarray()
        eigs = np.linalg.eigvalsh(Qw)
        max_eig_rel = float(eigs.max() / abs(eigs.min()))
        # Conservation and constants
        cons = float(abs(np.sum(g.V[g.mask] * LT_mat[g.mask]))
                     / np.sum(g.V[g.mask] * np.abs(LT_mat[g.mask])))
        const_err = float(np.max(np.abs(R3.apply_3d(Q, g, np.ones_like(T)))))
        # Biharmonic variance dissipation T' V (-L^2) T = -||LT||_V^2
        B_T = R3.apply_biharmonic_3d(Q, g, T)
        lhs = float(np.sum(g.V[g.mask] * T[g.mask] * B_T[g.mask]))
        rhs = -float(np.sum(g.V[g.mask] * LT_mat[g.mask] ** 2))
        bih_err = abs(lhs - rhs) / max(abs(rhs), 1e-30)
        assert err_ref <= 1e-13, (tag, err_ref)
        assert err_sym <= 1e-14, (tag, err_sym)
        assert max_eig_rel <= 1e-13, (tag, max_eig_rel)
        assert cons <= 1e-13, (tag, cons)
        assert const_err <= 1e-14, (tag, const_err)
        assert lhs <= 0.0 and bih_err <= 1e-13, (tag, lhs, bih_err)
        note("G3D-1", f"{tag:14s}: loop=mat {err_ref:.1e}  sym {err_sym:.1e}  "
                      f"max_eig/|min| {max_eig_rel:.1e}  cons {cons:.1e}  bih_id {bih_err:.1e}")


def gate_G3D_2_2d_reduction_and_axis_symmetry():
    rng = np.random.default_rng(302)
    nx, ny, N = 8, 5, 14
    dx, dy = 1000.0, 1700.0
    h1d = np.linspace(60.0, 180.0, nx)
    h2d = np.broadcast_to(h1d[:, None], (nx, ny)).copy()
    sw = roms_sw(N, 6.0, 2.0, 0.1)

    g2 = R2.Grid(nx, N, dx, h1d, periodic=True, s_w=sw)
    g3 = R3.Grid3D(nx, ny, N, dx, dy, h2d, periodic_x=True, periodic_y=False, s_w=sw)
    rho2 = 1025.0 - 0.015 * g2.z_r + 0.06 * np.sin(2.0 * np.pi * np.arange(nx) / nx)[:, None]
    rho3 = np.broadcast_to(rho2[:, None, :], (nx, ny, N)).copy()
    T2 = rng.standard_normal((nx, N))
    T3 = np.broadcast_to(T2[:, None, :], (nx, ny, N)).copy()
    k2 = rng.uniform(0.5, 1.5, size=(nx, N))
    kx3 = np.broadcast_to(k2[:, None, :], (nx, ny, N)).copy()
    ky3 = rng.uniform(0.5, 1.5, size=(nx, ny - 1, N))

    for tag, gs, sfb in [("unblended", None, None), ("blended-sf", 0.003, "surface")]:
        LT2 = R2.apply(R2.nonlocal_Q(g2, rho2, k2, gstar=gs, sigma_rule="half",
                                     surface_fallback=sfb), g2, T2)
        # (a) Uniform in y (with arbitrary nonzero ky!)
        LT3_u = R3.apply_3d(R3.nonlocal_Q_3d(g3, rho3, kx3, ky3, gstar=gs,
                                             sigma_rule="half", surface_fallback=sfb), g3, T3)
        e_u = relmax(LT3_u, np.broadcast_to(LT2[:, None, :], (nx, ny, N)))
        # (b) ky = 0 with arbitrary y-varying T!
        T3_v = rng.standard_normal((nx, ny, N))
        T3_v[:, 2, :] = T2
        LT3_0 = R3.apply_3d(R3.nonlocal_Q_3d(g3, rho3, kx3, np.zeros_like(ky3),
                                             gstar=gs, sigma_rule="half",
                                             surface_fallback=sfb), g3, T3_v)
        e_0 = relmax(LT3_0[:, 2, :], LT2)
        # (c) 1-row wet channel walled by dry rows on both sides
        m_ch = np.zeros((nx, ny), dtype=bool)
        m_ch[:, 2] = True
        g3_ch = R3.Grid3D(nx, ny, N, dx, dy, h2d, mask=m_ch,
                          periodic_x=True, periodic_y=False, s_w=sw)
        LT3_ch = R3.apply_3d(R3.nonlocal_Q_3d(g3_ch, rho3, kx3, ky3, gstar=gs,
                                              sigma_rule="half", surface_fallback=sfb),
                             g3_ch, T3_v)
        e_ch = relmax(LT3_ch[:, 2, :], LT2)
        assert max(e_u, e_0, e_ch) <= 1e-14, (tag, e_u, e_0, e_ch)

    # (d) Exact axis-exchange symmetry (x <-> y)
    mask_a = complex_mask(7, 6)
    h_a = rng.uniform(50.0, 180.0, size=(7, 6))
    ga = roms_grid_3d(7, 6, 10, dx=1100.0, dy=1500.0, h=h_a, mask=mask_a)
    gb = roms_grid_3d(6, 7, 10, dx=1500.0, dy=1100.0, h=h_a.T, mask=mask_a.T)
    ra = 1025.0 - 0.012 * ga.z_r + 0.03 * rng.random((7, 6, 1))
    rb = np.transpose(ra, (1, 0, 2))
    Ta = rng.standard_normal((7, 6, 10))
    Tb = np.transpose(Ta, (1, 0, 2))
    kxa = rng.uniform(0.4, 1.6, size=(6, 6, 10))
    kya = rng.uniform(0.4, 1.6, size=(7, 5, 10))
    Qa = R3.nonlocal_Q_3d(ga, ra, kxa, kya, gstar=0.002, sigma_rule="half",
                          surface_fallback="surface")
    Qb = R3.nonlocal_Q_3d(gb, rb, np.transpose(kya, (1, 0, 2)),
                          np.transpose(kxa, (1, 0, 2)), gstar=0.002,
                          sigma_rule="half", surface_fallback="surface")
    e_ax = relmax(R3.apply_3d(Qa, ga, Ta), np.transpose(R3.apply_3d(Qb, gb, Tb), (1, 0, 2)))
    assert e_ax <= 1e-14, e_ax
    note("G3D-2", f"2D reduction (uniform-y, ky=0, 1-row channel) <= 1e-14; "
                  f"axis-exchange symmetry {e_ax:.1e}")


def gate_G3D_3_land_mask_and_null_space():
    rng = np.random.default_rng(303)
    nx, ny, N = 8, 7, 12
    x = np.arange(nx)[:, None]
    y = np.arange(ny)[None, :]
    h = 40.0 + 18.0 * x + 12.0 * y
    mask = complex_mask(nx, ny)
    g = roms_grid_3d(nx, ny, N, dx=1000.0, dy=1000.0, h=h, mask=mask)
    rho = 1025.0 - 0.015 * g.z_r + 0.05 * x[:, :, None] + 0.03 * y[:, :, None]
    # Poison dry cells in rho and T with garbage to prove dry cells are never read!
    rho_p = rho.copy()
    rho_p[~mask] = -999.0
    T_lin = 3.5 - 2.2 * rho
    T_lin_p = T_lin.copy()
    T_lin_p[~mask] = 1e6
    T_rand = rng.standard_normal((nx, ny, N))
    T_rand[~mask] = 1e6

    for tag, gs, sfb in [("unblended", None, None), ("blended-sf", 0.002, "surface")]:
        Q = R3.nonlocal_Q_3d(g, rho_p, gstar=gs, sigma_rule="half", surface_fallback=sfb)
        # Dry rows and columns must be identically zero
        dry = np.repeat(~mask.ravel(), N)
        assert Q[dry, :].nnz == 0 and Q[:, dry].nnz == 0, tag
        # Isolated wet pond at (nx-2, ny-2) has zero flux across all faces -> zero row
        pond = np.zeros((nx, ny), dtype=bool)
        pond[nx - 2, ny - 2] = True
        pond_idx = np.repeat(pond.ravel(), N)
        assert Q[pond_idx, :].nnz == 0, tag
        # Random T with poisoned dry cells -> dry output == 0, finite wet output
        LT = R3.apply_3d(Q, g, T_rand)
        assert np.all(np.isfinite(LT)) and np.all(LT[~mask] == 0.0)
        # Unblended: exact null space for T = a + b*rho on all wet cells
        if gs is None:
            LT_lin = R3.apply_3d(Q, g, T_lin_p)
            null_err = (float(np.max(np.abs(LT_lin[mask]))) * g.dx ** 2
                        / float(np.max(np.abs(T_lin[mask]))))
            assert null_err <= 1e-13, null_err
            # Also check eigenvalue normalized by (1/dx^2 + 1/dy^2)
            lam_norm = R3.lam_max_3d(Q, g) / (1.0 / g.dx ** 2 + 1.0 / g.dy ** 2)
            assert lam_norm <= 4.5, lam_norm
            note("G3D-3", f"land mask (island+peninsula+strait+pond): 0 dry entries, "
                          f"linear f(rho) null {null_err:.1e}, lam_norm {lam_norm:.3f}")


def gate_G3D_4_tiled_halo_invariance():
    rng = np.random.default_rng(304)
    for tag, per_x, per_y, use_mask in [
        ("periodic", True, True, False),
        ("masked-walled", False, False, True),
        ("channel-per-x", True, False, True),
    ]:
        nx, ny, N = 12, 9, 10
        x = np.arange(nx)[:, None]
        y = np.arange(ny)[None, :]
        h = 90.0 + 25.0 * np.sin(2.0 * np.pi * x / nx) + 20.0 * np.cos(2.0 * np.pi * y / ny)
        mask = complex_mask(nx, ny) if use_mask else None
        g = roms_grid_3d(nx, ny, N, dx=1000.0, dy=1200.0, h=h, mask=mask,
                         periodic_x=per_x, periodic_y=per_y)
        rho = (1025.0 - 0.015 * g.z_r
               + 0.12 * np.sin(2.0 * np.pi * x / nx)[:, :, None]
               + 0.09 * np.cos(2.0 * np.pi * y / ny)[:, :, None])
        kx = rng.uniform(0.5, 1.5, size=(g.nfx, ny, N))
        ky = rng.uniform(0.5, 1.5, size=(nx, g.nfy, N))
        T = rng.standard_normal((nx, ny, N))

        Q = R3.nonlocal_Q_3d(g, rho, kx, ky, gstar=0.003, sigma_rule="half",
                             surface_fallback="surface")
        ref_bih = R3.apply_biharmonic_3d(Q, g, T)
        worst = 0.0
        for ntx, nty in ((2, 2), (3, 2), (4, 3)):
            tiled_bih = R3.apply_biharmonic_tiled(
                g, rho, T, kx, ky, ntx, nty, halo=2, poison_corners=True,
                gstar=0.003, sigma_rule="half", surface_fallback="surface"
            )
            assert np.all(np.isfinite(tiled_bih)), (tag, ntx, nty)
            err = relmax(tiled_bih, ref_bih)
            worst = max(worst, err)
            assert err <= 1e-13, (tag, ntx, nty, err)
        note("G3D-4", f"{tag:14s}: global vs (2x2, 3x2, 4x3) 2-pt halo (NaN outer corners) "
                      f"max rel diff {worst:.1e}")


def gate_G3D_5_45deg_convergence_and_cross_term():
    """Planar isopycnals tilted at 45 degrees (Sx = Sy = S/sqrt(2)):
    (a) Verify 2nd-order convergence of L_x + L_y to its continuum target
        L_dir = [1/(1+Sx^2)] D_x^2 T + [1/(1+Sy^2)] D_y^2 T.
    (b) Quantify the relative omission |L_dir T - L_full_Redi T| / |L_full_Redi T|
        across physical slopes S = 0.005 .. 0.30."""
    # Smooth 3D test function: T(x, y, z) = 0.5*(x^2 + 0.6*x*y - 0.3*y^2) + 0.4*z^2
    # Wait: for planar isopycnals rho = -z + Sx*x + Sy*y:
    # D_x T = T_x + Sx T_z, D_y T = T_y + Sy T_z
    # For quadratic T = a*x^2/2 + b*x*y + c*y^2/2 + d*z^2/2:
    #   D_x^2 T = T_xx + 2 Sx T_xz + Sx^2 T_zz = a + d Sx^2
    #   D_y^2 T = c + d Sy^2
    #   D_x D_y T = b + d Sx Sy
    # Full 3D Redi projector (scalar kappa = 1):
    #   L_full T = [1/(1+Sx^2+Sy^2)] * ((1+Sy^2) D_x^2 T + (1+Sx^2) D_y^2 T - 2 Sx Sy D_x D_y T)
    # Directional L_x + L_y:
    #   L_dir T  = [1/(1+Sx^2)] D_x^2 T + [1/(1+Sy^2)] D_y^2 T
    # Check convergence on a non-quadratic smooth field T = sin(kx*x + ky*y) * cos(kz*z)
    # (so truncation error is non-trivial and scales as O(h^2)!).
    Sx_c, Sy_c = 0.05, 0.05
    Lx, Ly, H = 4000.0, 4000.0, 400.0
    errs = []
    for n in (10, 20):
        N = 2 * n
        dx, dy = Lx / n, Ly / n
        g = R3.Grid3D(n, n, N, dx, dy, H)
        X = (np.arange(n) + 0.5)[:, None, None] * dx
        Y = (np.arange(n) + 0.5)[None, :, None] * dy
        Z = g.z_r
        rho = -Z + Sx_c * X + Sy_c * Y
        kx_w, ky_w, kz_w = 2.0 * np.pi / Lx, 2.0 * np.pi / Ly, np.pi / H
        T = np.sin(kx_w * X + ky_w * Y) * np.cos(kz_w * (Z + 0.5 * H))
        # Exact derivatives for L_dir T = (1/(1+Sx^2)) D_x^2 T + (1/(1+Sy^2)) D_y^2 T
        sxy = np.sin(kx_w * X + ky_w * Y)
        cxy = np.cos(kx_w * X + ky_w * Y)
        cz = np.cos(kz_w * (Z + 0.5 * H))
        sz = np.sin(kz_w * (Z + 0.5 * H))
        T_xx = -(kx_w ** 2) * T
        T_yy = -(ky_w ** 2) * T
        T_zz = -(kz_w ** 2) * T
        T_xz = -(kx_w * kz_w) * cxy * sz
        T_yz = -(ky_w * kz_w) * cxy * sz
        Dx2 = T_xx + 2.0 * Sx_c * T_xz + (Sx_c ** 2) * T_zz
        Dy2 = T_yy + 2.0 * Sy_c * T_yz + (Sy_c ** 2) * T_zz
        L_dir_ex = Dx2 / (1.0 + Sx_c ** 2) + Dy2 / (1.0 + Sy_c ** 2)
        Q = R3.nonlocal_Q_3d(g, rho)
        LT = R3.apply_3d(Q, g, T)
        # Interior box away from walls and top/bottom outcrops
        sl = (slice(2, n - 2), slice(2, n - 2), slice(N // 4, 3 * N // 4))
        errs.append(relmax(LT[sl], L_dir_ex[sl]))
    order = np.log2(errs[0] / errs[1])
    assert order >= 1.90, (errs, order)

    # Measure exact continuum & discrete omission |L_dir - L_full| / |L_full| at 45 deg
    # for a wave aligned at 45 deg (worst case for cross term -2 Sx Sy D_x D_y T!)
    omissions = []
    for S in (0.005, 0.01, 0.02, 0.05, 0.10, 0.30):
        Sx = Sy = S / np.sqrt(2.0)
        # Take T = exp(i (k_x x + k_y y)) with k_x = k_y = 1 (pure horizontal wave along 45 deg,
        # where |D_x T| = |D_y T| -> maximum relative cross-term magnitude!)
        # D_x^2 = -1, D_y^2 = -1, D_x D_y = -1
        L_dir = -1.0 / (1.0 + Sx ** 2) - 1.0 / (1.0 + Sy ** 2)
        L_full = (-((1.0 + Sy ** 2) + (1.0 + Sx ** 2) - 2.0 * Sx * Sy)
                  / (1.0 + Sx ** 2 + Sy ** 2))
        omissions.append((S, abs(L_dir - L_full) / abs(L_full)))
    note("G3D-5", f"45-deg planar (Sx=Sy=0.05) convergence to L_x+L_y: "
                  f"errs {errs[0]:.3e} -> {errs[1]:.3e}, order {order:.2f}")
    note("G3D-5", "45-deg worst-case omitted cross-term |L_dir - L_full|/|L_full|: "
                  + ", ".join(f"S={S:g}:{100*e:.3f}%" for S, e in omissions))


def gate_G3D_6_stiffness_continuity_and_blend():
    rng = np.random.default_rng(306)
    nx, ny, N = 6, 6, 20
    x = np.arange(nx)[:, None]
    y = np.arange(ny)[None, :]
    h = 70.0 + 80.0 * (x / (nx - 1)) + 40.0 * (y / (ny - 1))
    g = roms_grid_3d(nx, ny, N, dx=1000.0, dy=1000.0, h=h)
    # 3D mixed-layer front over sloping shelf + tilted pycnocline
    h_ml = 35.0 + 30.0 * np.sin(np.pi * x / (nx - 1)) * np.cos(np.pi * y / (ny - 1))
    below = np.maximum(-g.z_r - h_ml[:, :, None], 0.0)
    rho = 1025.0 + 1e-4 * (-g.z_r) + 0.015 * below + 0.08 * (x + 0.7 * y)[:, :, None]
    gs = 0.0025
    norm_fac = 1.0 / g.dx ** 2 + 1.0 / g.dy ** 2

    lams = {}
    for rule in ("bilinear", "half", "max"):
        Q = R3.nonlocal_Q_3d(g, rho, gstar=gs, sigma_rule=rule)
        lam = R3.lam_max_3d(Q, g) / norm_fac
        lams[rule] = lam
        assert lam <= 5.5, (rule, lam)
    # Half and max should not exceed bilinear
    assert lams["half"] <= lams["bilinear"] + 1e-12
    assert lams["max"] <= lams["half"] + 1e-12

    # 3D continuity across an interior density tie (the exact test that broke the
    # 3D quadrant cross-term proposal in Section 9.7!)
    g_tie = R3.Grid3D(3, 3, 6, 10.0, 10.0, 6.0, periodic_x=True, periodic_y=True)
    r0 = -g_tie.z_r + 0.25 * rng.standard_normal((3, 3, 1))
    # Force an exact tie between (1,1,2) and (2,1,3)
    r0[2, 1, 3] = r0[1, 1, 2]
    shift = np.zeros_like(r0)
    shift[2, 1, 3] = 1.0
    jmps = []
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        Qp = R3.nonlocal_Q_3d(g_tie, r0 + eps * shift, gstar=0.05, sigma_rule="half",
                              surface_fallback="surface").toarray()
        Qm = R3.nonlocal_Q_3d(g_tie, r0 - eps * shift, gstar=0.05, sigma_rule="half",
                              surface_fallback="surface").toarray()
        jmps.append(float(np.max(np.abs(Qp - Qm)) / np.min(g_tie.V)) * g_tie.dx ** 2)
    # Must shrink linearly with eps (ratio ~ 1e-2 per 100x eps reduction)
    assert jmps[-1] <= 1e-8 and jmps[-1] < 1e-4 * jmps[0], jmps

    # Bottom untouched under surface_fallback="surface" on 3D sloping shelf (flat isopycnals)
    r_flat = -g.z_r / 100.0
    Qa = R3.nonlocal_Q_3d(g, r_flat, gstar=0.001, sigma_rule="half", surface_fallback=None).toarray()
    Qb = R3.nonlocal_Q_3d(g, r_flat, gstar=0.001, sigma_rule="half", surface_fallback="surface").toarray()
    diff_3d = np.abs(Qa - Qb).reshape(nx, ny, N, nx, ny, N)
    bot_diff = float(diff_3d[:, :, :N // 2, :, :, :N // 2].max())
    assert bot_diff == 0.0, bot_diff

    note("G3D-6", f"3D shelf+ML lam/(1/dx^2+1/dy^2): bilin {lams['bilinear']:.3f}, "
                  f"half {lams['half']:.3f}, max {lams['max']:.3f}; "
                  f"3D tie jump {jmps[0]:.1e}..{jmps[-1]:.1e}; bottom diff {bot_diff:.1f}")


def gate_G3D_7_biharmonic_resolvent_convergence():
    """3D biharmonic resolvent (I + tB L^2) u = f on curved 3D isopycnals + sloping
    2D bathymetry converges at 2nd order in V-weighted L2 norm and satisfies the
    exact symmetric resolvent bound ||u - T||_V <= (sqrt(tB)/2) ||L_h T||_V."""
    tB = 2e-4
    Lx, Ly = 2.0, 2.0
    ns = (12, 16, 24)
    errs = []
    for n in ns:
        N = 2 * n
        dx, dy = Lx / n, Ly / n
        X = (np.arange(n) + 0.5)[:, None] * dx
        Y = (np.arange(n) + 0.5)[None, :] * dy
        h = 1.0 + 0.20 * np.sin(2.0 * np.pi * X / Lx) * np.cos(2.0 * np.pi * Y / Ly)
        g = R3.Grid3D(n, n, N, dx, dy, h, periodic_x=True, periodic_y=True)
        X3 = X[:, :, None]
        Y3 = Y[:, :, None]
        Z3 = g.z_r
        rho = (-Z3 + 0.08 * np.sin(2.0 * np.pi * X3 / Lx)
               + 0.06 * np.cos(2.0 * np.pi * Y3 / Ly))
        # Smooth neutral tracer T = F(rho) with compact support in the interior
        xi = (rho - 0.45) / 0.30
        T_ex = np.where(np.abs(xi) < 1.0, (1.0 - xi ** 2) ** 4, 0.0)
        Q = R3.nonlocal_Q_3d(g, rho)
        V = g.V.ravel()
        Vinv = sp.diags(1.0 / V)
        A_sys = sp.diags(V) + tB * (Q @ Vinv @ Q)
        rhs = V * T_ex.ravel()
        u, info = spla.cg(A_sys, rhs, rtol=1e-12, maxiter=5000)
        assert info == 0, info
        diff = u - T_ex.ravel()
        e_norm = float(np.sqrt(np.sum(V * diff * diff)))
        # Exact symmetric resolvent bound for neutral T (L_exact T = 0):
        LT = R3.apply_3d(Q, g, T_ex).ravel()
        bound = 0.5 * np.sqrt(tB) * float(np.sqrt(np.sum(V * LT * LT)))
        assert e_norm <= bound * (1.0 + 1e-8) + 1e-14, (n, e_norm, bound)
        errs.append(e_norm / float(np.sqrt(np.sum(V * T_ex.ravel() ** 2))))
    order = np.log(errs[-2] / errs[-1]) / np.log(ns[-1] / ns[-2])
    assert order >= 1.85, (errs, order)
    note("G3D-7", f"3D biharmonic resolvent (curved iso + 2D sloping h, n={ns}): "
                  f"L2 errs {' -> '.join(f'{e:.3e}' for e in errs)}, "
                  f"order {order:.2f} (resolvent bound PASS)")


GATES_3D = [
    gate_G3D_1_structure_and_oracle,
    gate_G3D_2_2d_reduction_and_axis_symmetry,
    gate_G3D_3_land_mask_and_null_space,
    gate_G3D_4_tiled_halo_invariance,
    gate_G3D_5_45deg_convergence_and_cross_term,
    gate_G3D_6_stiffness_continuity_and_blend,
    gate_G3D_7_biharmonic_resolvent_convergence,
]


if __name__ == "__main__":
    status = {}
    for gate in GATES_3D:
        name = gate.__name__
        try:
            gate()
            status[name] = "PASS"
        except AssertionError as exc:
            status[name] = f"FAIL  {exc}"
        except Exception:
            status[name] = "ERROR " + traceback.format_exc().splitlines()[-1]
    for gname, text in RESULTS:
        print(f"[{gname}] {text}")
    print("-" * 72)
    for name, st in status.items():
        print(f"{name:48s} {st}")
    sys.exit(0 if all(s == "PASS" for s in status.values()) else 1)
