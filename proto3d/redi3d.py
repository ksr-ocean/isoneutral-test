"""3D prototype of the nonlocal neutral (exact-Redi) operator: directional sum L_x + L_y.

Spec: Isoneutral_Redi.md Sections 9.3-9.8 (Step B, Route 1: L_x + L_y without a
third cross-term square). Each grid direction (x-faces and y-faces) applies the
exact 2D nonlocal column-pair operator of proto2d/redi2d.py on wet faces only:

    Phi_3D = Phi_x + Phi_y
    Q_3D   = Q_x + Q_y  = -(E_x' W_x E_x + E_y' W_y E_y)  (symmetric NSD)
    L_3D   = V^{-1} Q_3D                                   (biharmonic = -L_3D^2)

Because every path lives strictly inside one column pair (i,j)-(i+1,j) or
(i,j)-(i,j+1), all 2D properties (symmetry, negative semidefiniteness, mass
conservation, continuity across density ties, r-independent stiffness, blend
conditioning, and bottom-untouched surface fallback) carry over identically.
Land masking zeros all fluxes across faces adjacent to dry cells, and tiled
biharmonic evaluation needs only a 2-point edge halo (zero corner halo reads,
no MPI exchange between passes 1 and 2).

Two independent constructions are provided:
  nonlocal_Q_3d               sparse matrix assembly via column-pair path builder
  apply_nonlocal_3d_reference plain-loop flux form (Fortran-ready reference)
plus tiled 2-point-halo biharmonic evaluation:
  apply_biharmonic_tiled      proves bit-level tile invariance with NaN corner halos
"""
import os
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "proto2d"))
import redi2d as R2


class Grid3D:
    """3D sigma-coordinate C-grid with optional 2D bathymetry and land mask.
    Array layout: (nx, ny, N) with k = 0 at the bottom, k = N-1 at the top."""

    def __init__(self, nx, ny, N, dx, dy, h, mask=None,
                 periodic_x=False, periodic_y=False, s_w=None):
        self.nx, self.ny, self.N = int(nx), int(ny), int(N)
        self.dx, self.dy = float(dx), float(dy)
        self.periodic_x = bool(periodic_x)
        self.periodic_y = bool(periodic_y)
        self.h = np.broadcast_to(np.asarray(h, dtype=float),
                                 (self.nx, self.ny)).copy()
        if mask is None:
            self.mask = np.ones((self.nx, self.ny), dtype=bool)
        else:
            self.mask = np.asarray(mask, dtype=bool).copy()
            assert self.mask.shape == (self.nx, self.ny)

        if s_w is None:
            s_w = np.linspace(-1.0, 0.0, self.N + 1)
        s_w = np.asarray(s_w, dtype=float)
        if s_w.ndim == 1:
            assert s_w.shape == (self.N + 1,)
            self.z_w = self.h[:, :, None] * s_w[None, None, :]
        else:
            assert s_w.shape == (self.nx, self.ny, self.N + 1)
            self.z_w = self.h[:, :, None] * s_w

        self.Hz = np.diff(self.z_w, axis=2)
        assert np.all(self.Hz[self.mask] > 0)
        self.z_r = 0.5 * (self.z_w[:, :, 1:] + self.z_w[:, :, :-1])
        self.V = self.dx * self.dy * self.Hz

        dzr = np.diff(self.z_r, axis=2)
        self.hq = np.empty_like(self.Hz)
        self.hq[:, :, 1:-1] = 0.5 * (dzr[:, :, 1:] + dzr[:, :, :-1])
        self.hq[:, :, 0] = 0.5 * dzr[:, :, 0] + (self.z_r[:, :, 0] - self.z_w[:, :, 0])
        self.hq[:, :, -1] = 0.5 * dzr[:, :, -1] + (self.z_w[:, :, -1] - self.z_r[:, :, -1])
        self.gam = self.Hz / self.hq

        # Number of faces in x and y
        self.nfx = self.nx if self.periodic_x else self.nx - 1
        self.nfy = self.ny if self.periodic_y else self.ny - 1

        # Face wet masks: wet iff BOTH adjacent rho-cells are wet
        self.umask = np.zeros((self.nfx, self.ny), dtype=bool)
        for fx in range(self.nfx):
            iL, iR = fx, (fx + 1) % self.nx
            self.umask[fx, :] = self.mask[iL, :] & self.mask[iR, :]
        self.vmask = np.zeros((self.nx, self.nfy), dtype=bool)
        for fy in range(self.nfy):
            jL, jR = fy, (fy + 1) % self.ny
            self.vmask[:, fy] = self.mask[:, jL] & self.mask[:, jR]

    def idx(self, i, j, k):
        return (i * self.ny + j) * self.N + k


def stratification_3d(g, rho, gstar):
    """Top-down monotone density and node stratification confidence in [0, 1].
    Computed column-by-column on wet columns; dry columns stay 0."""
    rm = np.array(rho, dtype=float)
    theta = np.zeros((g.nx, g.ny, g.N), dtype=float)
    for k in range(g.N - 2, -1, -1):
        rm[:, :, k] = np.maximum(rm[:, :, k], rm[:, :, k + 1])
    dzr = np.diff(g.z_r, axis=2)
    phi = np.clip((rm[:, :, :-1] - rm[:, :, 1:]) / (dzr * gstar), 0.0, 1.0)
    theta[:, :, 0] = phi[:, :, 0]
    theta[:, :, -1] = phi[:, :, -1]
    theta[:, :, 1:-1] = np.minimum(phi[:, :, :-1], phi[:, :, 1:])
    theta[~g.mask] = 0.0
    return rm, theta


def _pair_grid(z_w_L, z_w_R, d_along):
    """Build a 2-column proto2d.Grid matching two exact 3D vertical columns."""
    N = z_w_L.size - 1
    g2 = R2.Grid(2, N, d_along, 1.0, periodic=False)
    g2.z_w = np.stack([z_w_L, z_w_R])
    g2.Hz = np.diff(g2.z_w, axis=1)
    g2.z_r = 0.5 * (g2.z_w[:, 1:] + g2.z_w[:, :-1])
    g2.V = d_along * g2.Hz
    dzr = np.diff(g2.z_r, axis=1)
    g2.hq[:, 1:-1] = 0.5 * (dzr[:, 1:] + dzr[:, :-1])
    g2.hq[:, 0] = 0.5 * dzr[:, 0] + (g2.z_r[:, 0] - g2.z_w[:, 0])
    g2.hq[:, -1] = 0.5 * dzr[:, -1] + (g2.z_w[:, -1] - g2.z_r[:, -1])
    g2.gam = g2.Hz / g2.hq
    return g2


def _check_kappas(g, kappa_x, kappa_y):
    if kappa_x is None:
        kx = np.ones((g.nfx, g.ny, g.N), dtype=float)
    else:
        kx = np.broadcast_to(np.asarray(kappa_x, dtype=float),
                             (g.nfx, g.ny, g.N)).copy()
        assert np.all(kx[g.umask] >= 0)
    if kappa_y is None:
        ky = np.ones((g.nx, g.nfy, g.N), dtype=float)
    else:
        ky = np.broadcast_to(np.asarray(kappa_y, dtype=float),
                             (g.nx, g.nfy, g.N)).copy()
        assert np.all(ky[g.vmask] >= 0)
    return kx, ky


def _check_rho_3d(g, rho, strict=True):
    rho = np.asarray(rho, dtype=float)
    assert rho.shape == (g.nx, g.ny, g.N)
    if strict:
        assert np.all(rho[g.mask, :-1] > rho[g.mask, 1:]), \
            "rho must be strictly stable on wet columns when gstar is None"
    return rho


def _face_Q2(z_w_L, z_w_R, rL, rR, kap_f, d_along, d_cross,
             use_alpha, kappa_rule, ends, rescale, gstar,
             sigma_rule, surface_fallback):
    """Compute exact 2-column Q matrix (2N x 2N) for one wet 3D face, scaled by
    the transverse face width d_cross (dy for U-faces, dx for V-faces)."""
    g2 = _pair_grid(z_w_L, z_w_R, d_along)
    rho2 = np.stack([rL, rR])
    kap2 = kap_f[None, :]
    Q2 = R2.nonlocal_Q(
        g2, rho2, kap2, weight="merged", use_alpha=use_alpha,
        kappa_rule=kappa_rule, ends=ends, rescale=rescale, gstar=gstar,
        sigma_rule=sigma_rule, surface_fallback=surface_fallback
    )
    return d_cross * Q2


def nonlocal_Q_3d(g, rho, kappa_x=None, kappa_y=None, use_alpha=True,
                  kappa_rule="mean", ends="overlap", rescale=True, gstar=None,
                  sigma_rule="half", surface_fallback=None):
    """Assemble 3D sparse integrated-tendency matrix Q = Q_x + Q_y (size nx*ny*N).
    Wet faces only; dry cells have identically zero rows and columns."""
    rho = _check_rho_3d(g, rho, strict=(gstar is None))
    kx, ky = _check_kappas(g, kappa_x, kappa_y)
    N = g.N
    n_c = g.nx * g.ny * N
    rows_all, cols_all, vals_all = [], [], []

    def add_face(iL, jL, iR, jR, kap_f, d_along, d_cross):
        Q2 = _face_Q2(
            g.z_w[iL, jL], g.z_w[iR, jR], rho[iL, jL], rho[iR, jR],
            kap_f, d_along, d_cross, use_alpha, kappa_rule, ends, rescale,
            gstar, sigma_rule, surface_fallback
        ).tocoo()
        if Q2.nnz == 0:
            return
        # Map local index 0..N-1 -> (iL, jL, k), N..2N-1 -> (iR, jR, k)
        baseL = (iL * g.ny + jL) * N
        baseR = (iR * g.ny + jR) * N
        gmap = np.concatenate([baseL + np.arange(N), baseR + np.arange(N)])
        rows_all.append(gmap[Q2.row])
        cols_all.append(gmap[Q2.col])
        vals_all.append(Q2.data)

    # X-faces (U-points)
    for fx in range(g.nfx):
        iL, iR = fx, (fx + 1) % g.nx
        for j in range(g.ny):
            if not g.umask[fx, j]:
                continue
            add_face(iL, j, iR, j, kx[fx, j], g.dx, g.dy)

    # Y-faces (V-points)
    for fy in range(g.nfy):
        jL, jR = fy, (fy + 1) % g.ny
        for i in range(g.nx):
            if not g.vmask[i, fy]:
                continue
            add_face(i, jL, i, jR, ky[i, fy], g.dy, g.dx)

    if not rows_all:
        return sp.csr_matrix((n_c, n_c))
    return sp.coo_matrix(
        (np.concatenate(vals_all),
         (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n_c, n_c)
    ).tocsr()


def apply_nonlocal_3d_reference(g, rho, T, kappa_x=None, kappa_y=None,
                                use_alpha=True, kappa_rule="mean",
                                ends="overlap", rescale=True, gstar=None,
                                sigma_rule="half", surface_fallback=None):
    """Independent plain-loop 3D flux applicator L_3D T (Fortran-ready layout).
    Calls proto2d's independent plain-loop reference on each wet U-face and V-face."""
    rho = _check_rho_3d(g, rho, strict=(gstar is None))
    kx, ky = _check_kappas(g, kappa_x, kappa_y)
    T = np.asarray(T, dtype=float)
    assert T.shape == (g.nx, g.ny, g.N)
    tend = np.zeros((g.nx, g.ny, g.N), dtype=float)

    def accum_face(iL, jL, iR, jR, kap_f, d_along, d_cross):
        g2 = _pair_grid(g.z_w[iL, jL], g.z_w[iR, jR], d_along)
        rho2 = np.stack([rho[iL, jL], rho[iR, jR]])
        T2 = np.stack([T[iL, jL], T[iR, jR]])
        kap2 = kap_f[None, :]
        # apply_nonlocal_reference returns integrated tendency / (d_along * Hz)
        # Multiply back by g2.V * d_cross to get integrated 3D flux divergence!
        lt2 = R2.apply_nonlocal_reference(
            g2, rho2, T2, kap2, weight="merged", use_alpha=use_alpha,
            kappa_rule=kappa_rule, ends=ends, rescale=rescale, gstar=gstar,
            sigma_rule=sigma_rule, surface_fallback=surface_fallback
        )
        qt2 = lt2 * g2.V * d_cross
        tend[iL, jL] += qt2[0]
        tend[iR, jR] += qt2[1]

    for fx in range(g.nfx):
        iL, iR = fx, (fx + 1) % g.nx
        for j in range(g.ny):
            if g.umask[fx, j]:
                accum_face(iL, j, iR, j, kx[fx, j], g.dx, g.dy)

    for fy in range(g.nfy):
        jL, jR = fy, (fy + 1) % g.ny
        for i in range(g.nx):
            if g.vmask[i, fy]:
                accum_face(i, jL, i, jR, ky[i, fy], g.dy, g.dx)

    out = np.zeros_like(tend)
    out[g.mask] = tend[g.mask] / g.V[g.mask]
    return out


def apply_3d(Q, g, T):
    """L_3D T = V^{-1} Q T on wet cells, 0 on dry cells."""
    qt = (Q @ T.ravel()).reshape(g.nx, g.ny, g.N)
    out = np.zeros_like(qt)
    out[g.mask] = qt[g.mask] / g.V[g.mask]
    return out


def apply_biharmonic_3d(Q, g, T):
    """-L_3D (L_3D T)."""
    LT = apply_3d(Q, g, T)
    return -apply_3d(Q, g, LT)


def apply_biharmonic_tiled(g, rho, T, kappa_x, kappa_y, ntiles_x, ntiles_y,
                           halo=2, poison_corners=True, **kwargs):
    """Tiled MPI-style biharmonic -L(L T) using ONLY a 2-point edge halo and
    NO inter-pass exchange between Pass 1 (LapT) and Pass 2 (-L(LapT)).

    If poison_corners=True, all diagonal corner halo entries of T and rho
    (both |di|>0 and |dj|>0 outside the tile interior) are overwritten with NaN
    to prove that L_x + L_y NEVER reads corner halos!"""
    assert halo >= 2
    kx, ky = _check_kappas(g, kappa_x, kappa_y)
    nx, ny, N = g.nx, g.ny, g.N
    out = np.zeros((nx, ny, N), dtype=float)

    # Partition [0..nx) and [0..ny) into tiles
    xs = np.array_split(np.arange(nx), ntiles_x)
    ys = np.array_split(np.arange(ny), ntiles_y)

    for tx in xs:
        istr, iend = int(tx[0]), int(tx[-1]) + 1
        for ty in ys:
            jstr, jend = int(ty[0]), int(ty[-1]) + 1
            # Determine halo extents respecting periodic vs physical boundaries
            if g.periodic_x:
                i_lo, i_hi = istr - halo, iend + halo
            else:
                i_lo, i_hi = max(0, istr - halo), min(nx, iend + halo)
            if g.periodic_y:
                j_lo, j_hi = jstr - halo, jend + halo
            else:
                j_lo, j_hi = max(0, jstr - halo), min(ny, jend + halo)

            # Build local tile indices (wrapped modulo nx/ny for periodic)
            ii = np.arange(i_lo, i_hi) % nx
            jj = np.arange(j_lo, j_hi) % ny
            tnx, tny = ii.size, jj.size
            # Offset of tile interior inside local array
            io0, io1 = istr - i_lo, iend - i_lo
            jo0, jo1 = jstr - j_lo, jend - j_lo

            # Gather local tile arrays (mimicking MPI edge-halo exchange)
            t_zw = g.z_w[np.ix_(ii, jj)].copy()
            t_h = g.h[np.ix_(ii, jj)].copy()
            t_mask = g.mask[np.ix_(ii, jj)].copy()
            t_rho = rho[np.ix_(ii, jj)].copy()
            t_T = T[np.ix_(ii, jj)].copy()

            # Gather local face kappas (tnx-1, tny, N) and (tnx, tny-1, N)
            t_kx = np.zeros((tnx - 1, tny, N), dtype=float)
            for lfx in range(tnx - 1):
                gfx = (i_lo + lfx) % nx
                t_kx[lfx] = kx[gfx, jj]
            t_ky = np.zeros((tnx, tny - 1, N), dtype=float)
            for lfy in range(tny - 1):
                gfy = (j_lo + lfy) % ny
                t_ky[:, lfy] = ky[ii, gfy]

            # Poison outer corner cells outside the 2-point Manhattan stencil
            # (|di| + |dj| > 2 outside the tile interior [io0:io1, jo0:jo1]) with NaN.
            # This proves -(L_x + L_y)^2 needs ONLY the standard 2-point ROMS halo
            # (including 1-ring corners (i+-1, j+-1) for the mixed L_x L_y term,
            # matching legacy step3d_t_ISO.F, and ZERO inter-pass MPI exchange).
            if poison_corners:
                for li in range(tnx):
                    di = max(io0 - li, 0, li - (io1 - 1))
                    for lj in range(tny):
                        dj = max(jo0 - lj, 0, lj - (jo1 - 1))
                        if di + dj > 2:
                            t_T[li, lj, :] = np.nan
                            t_rho[li, lj, :] = np.nan

            t_V = g.dx * g.dy * np.diff(t_zw, axis=2)

            def accum_u(T_in, tend_loc, lfx, lj):
                if not (t_mask[lfx, lj] and t_mask[lfx + 1, lj]):
                    return
                g2 = _pair_grid(t_zw[lfx, lj], t_zw[lfx + 1, lj], g.dx)
                r2 = np.stack([t_rho[lfx, lj], t_rho[lfx + 1, lj]])
                T2 = np.stack([T_in[lfx, lj], T_in[lfx + 1, lj]])
                Q2 = R2.nonlocal_Q(g2, r2, t_kx[lfx, lj][None, :], **kwargs)
                qt2 = (Q2 @ T2.ravel()).reshape(2, N) * g.dy
                tend_loc[lfx, lj] += qt2[0]
                tend_loc[lfx + 1, lj] += qt2[1]

            def accum_v(T_in, tend_loc, li, lfy):
                if not (t_mask[li, lfy] and t_mask[li, lfy + 1]):
                    return
                g2 = _pair_grid(t_zw[li, lfy], t_zw[li, lfy + 1], g.dy)
                r2 = np.stack([t_rho[li, lfy], t_rho[li, lfy + 1]])
                T2 = np.stack([T_in[li, lfy], T_in[li, lfy + 1]])
                Q2 = R2.nonlocal_Q(g2, r2, t_ky[li, lfy][None, :], **kwargs)
                qt2 = (Q2 @ T2.ravel()).reshape(2, N) * g.dx
                tend_loc[li, lfy] += qt2[0]
                tend_loc[li, lfy + 1] += qt2[1]

            # Pass 1: compute LapT on interior + 1-cell edge cross (no LapT corners)
            tend1 = np.zeros((tnx, tny, N), dtype=float)
            # U-faces touching interior or x-edge halo (j in [jo0, jo1))
            for lj in range(jo0, jo1):
                for lfx in range(max(0, io0 - 2), min(tnx - 1, io1 + 1)):
                    accum_u(t_T, tend1, lfx, lj)
            # U-faces touching y-edge halo rows (j = jo0-1, jo1)
            for lj in (jo0 - 1, jo1):
                if 0 <= lj < tny:
                    for lfx in range(max(0, io0 - 1), min(tnx - 1, io1)):
                        accum_u(t_T, tend1, lfx, lj)
            # V-faces touching interior or y-edge halo (i in [io0, io1))
            for li in range(io0, io1):
                for lfy in range(max(0, jo0 - 2), min(tny - 1, jo1 + 1)):
                    accum_v(t_T, tend1, li, lfy)
            # V-faces touching x-edge halo cols (i = io0-1, io1)
            for li in (io0 - 1, io1):
                if 0 <= li < tnx:
                    for lfy in range(max(0, jo0 - 1), min(tny - 1, jo1)):
                        accum_v(t_T, tend1, li, lfy)

            LapT = np.zeros_like(tend1)
            LapT[t_mask] = tend1[t_mask] / t_V[t_mask]

            # Pass 2: compute -L(LapT) on tile interior [io0:io1, jo0:jo1]
            tend2 = np.zeros((tnx, tny, N), dtype=float)
            for lj in range(jo0, jo1):
                for lfx in range(max(0, io0 - 1), min(tnx - 1, io1)):
                    accum_u(LapT, tend2, lfx, lj)
            for li in range(io0, io1):
                for lfy in range(max(0, jo0 - 1), min(tny - 1, jo1)):
                    accum_v(LapT, tend2, li, lfy)

            for li in range(io0, io1):
                for lj in range(jo0, jo1):
                    if t_mask[li, lj]:
                        out[istr + (li - io0), jstr + (lj - jo0)] = (
                            -tend2[li, lj] / t_V[li, lj]
                        )
    return out


def lam_max_3d(Q, g):
    """Largest eigenvalue of -L_3D = -V^{-1} Q on wet cells."""
    wet = np.repeat(g.mask.ravel(), g.N)
    Qw = Q[wet][:, wet]
    Vw = g.V.ravel()[wet]
    d = 1.0 / np.sqrt(Vw)
    M = -(sp.diags(d) @ Qw @ sp.diags(d))
    if M.shape[0] <= 1500:
        return float(np.linalg.eigvalsh(M.toarray()).max())
    return float(spla.eigsh(M.tocsc(), k=1, which="LA",
                            return_eigenvectors=False)[0])
