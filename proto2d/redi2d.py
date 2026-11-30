"""2D x-z prototype of the nonlocal neutral (exact-Redi) diffusion stencil.

Spec: Isoneutral_Redi.md Section 9.3 (decisions N1-N4). Linear EOS, so
"neutral" is simply rho. Indices: i = column, k = level, k = 0 at the bottom;
rho must decrease strictly with k (stable).

The operator is the gradient of one functional,

    Phi = 1/2 * sum_p w_p * e_p^2 ,   e_p = c1*T[b1] + c2*T[b2] - T[a]
    Q   = -dPhi/dT = -E' W E          (integrated tendency, symmetric NSD)
    L   = V^{-1} Q                    (rotated Laplacian; biharmonic = -L L)

One path p per (U-face, launch column, level): from launch cell a = (A,k) to
the depth in the adjacent column B where rho matches rho[A,k]; b1, b2 are the
bracketing levels there and c1, c2 the linear-in-rho interpolation weights.

    w_p = kappa[f,k] * alpha_p * omega_p / dx
    alpha_p = 1/(1+S_p^2),  S_p = (z_B - z_A)/dx      (geopotential slope)
    omega_p = the thickness the path stands for. Three choices are kept:
      weight='merged'   (default) trapezoid rule on the merged node list of
                        the column pair: sort the cell-centre densities of
                        both columns together; omega = half the thickness of
                        the two adjacent merged sublayers, each measured as
                        the harmonic mean of its thickness in the two columns;
                        plus an end term for the outer half-cell at the top
                        and bottom of the common density range (see `ends`).
                        Ties in density: left column first.
      weight='harmonic' 1/2 * harmonic mean of the launch cell's thickness and
                        the thickness its density class occupies in column B.
      weight='launch'   1/2 * launch cell thickness.
    'harmonic' and 'launch' fail gate G9 (pointwise O(1) truncation defects
    where a landing interval receives 0 or 2 launch points); kept for the
    record and for comparison.

N1: a path whose launch density lies outside [rho_B(top), rho_B(bottom)]
(cell-centre values) is dropped: zero flux.

kappa_rule (N3; changed after the 2026-11-15 review):
  'mean'    (default) 1/2 * (face kappa at the launch level + face kappa
            interpolated to the landing point). Two nodes of equal density
            then carry the same coefficient, so the operator is continuous
            when node densities cross.
  'launch'  N3 as first accepted: face kappa at the launch level. The
            operator jumps when two node densities cross (gate G13).

ends (end term of the merged weight; changed after the review):
  'overlap' (default) at each end of the common density range, the end node
            (top node of the column with the denser top; bottom node of the
            column with the lighter bottom) gets
            min(h_out, d_o, d_in, h_rec): its own outer half-cell; the
            other column's thickness beyond that density (to its surface
            or floor); the other column's thickness on the inner side of
            that density (to its last cell centre); and the quadrature
            thickness hq of the other column interpolated to the landing
            point. d_in makes the weight vanish continuously when the two
            columns stop overlapping. h_rec keeps a thick end half-cell
            from putting its whole weight on one thin receiving cell. All
            four depend on density only through the end node's own landing
            depth, which the blend factor controls.
            History: review round 3 found that an earlier third term (the
            total common thickness, summed over all sublayers) let a
            remote weak layer move the weight of a well-stratified end
            node; round 4 found that without it, and without h_rec, the
            eigenvalue reached 38.
  'half'    first version: every matched top/bottom node gets half of its
            outer half-cell. Jumps when an end node enters or leaves the
            other column's range (gate G13).
  'nocap'   'overlap' without h_rec (the round-4 defect: eigenvalue 38).
            Kept only to measure what h_rec costs (gate G14).

rescale (added after the review; merged weight only):
  True      (default) the path weight is multiplied by the mean of
            gam = Hz / hq at the launch cell and at the landing point
            (interpolated like T). hq is a cell's quadrature thickness: half
            the centre spacing on each side, the outer half-cell at the
            ends. The trapezoid rule stands on centre spacings while the
            tendency divides by the cell volume; without this factor
            identical flat columns give beta = hq/Hz times the level
            Laplacian (3-18% too strong in the top and bottom cells of a
            ROMS grid). With it they give the level Laplacian exactly, on
            any vertical grid. A launch-only factor was tried first and
            failed G13: it jumps at density ties.
  False     the plain trapezoid weight.

Rule that came out of G13: omega is the only factor that may belong to the
launch node alone. Every other factor of w_p (kappa, alpha, gam) must be a
symmetric function of the launch node and the landing point, or the operator
jumps when two node densities cross.

gstar (amendment N1a, accepted 2026-11-15; merged weight only):
  None      (default) no blend; rho must be strictly stable.
  number    critical |d rho/dz|. The profile is first made monotone from the
            top down (rho_m[k] = max(rho[k], rho_m[k+1])), so any profile is
            accepted. Each centre interval gets
                phi = clip( (rho_m[k]-rho_m[k+1]) / (dz_r*gstar), 0, 1 ),
            each node theta = min(phi) of its adjacent intervals, each path
            the factor theta[launch] * (c1*theta[b1] + c2*theta[b2]), and
            each face and level an along-sigma pair with weight
            (1 - theta[L,k]*theta[R,k]) * kappa[f,k]*Hz_face/dx.
            The factor is at most phi of the landing bracket and of the
            launch node's brackets, so a path's weight vanishes at least as
            fast as the density step that makes it ill-conditioned.
            Sublayer thicknesses are measured as the thickness of the OPEN
            density interval, so a neutral (flat) stretch of a profile has
            zero thickness in density space.

Three independent constructions live here on purpose:
  build_paths / nonlocal_Q      vectorised, matrix form of the functional
  apply_nonlocal_reference      plain loops, flux form (as Fortran would do it)
  triad_Q                       legacy-style local triads, for comparison
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Grid:
    """Sigma grid: z_w[i,k] = h[i]*s_w[k]; closed walls unless periodic."""

    def __init__(self, nx, N, dx, h, periodic=False, s_w=None):
        self.nx, self.N, self.dx, self.periodic = nx, N, float(dx), periodic
        self.h = np.broadcast_to(np.asarray(h, float), (nx,)).copy()
        if s_w is None:
            s_w = np.linspace(-1.0, 0.0, N + 1)
        s_w = np.asarray(s_w, float)
        assert s_w.shape == (N + 1,) and s_w[0] == -1.0 and s_w[-1] == 0.0
        assert np.all(np.diff(s_w) > 0)
        self.z_w = self.h[:, None] * s_w[None, :]
        self.Hz = np.diff(self.z_w, axis=1)
        self.z_r = 0.5 * (self.z_w[:, 1:] + self.z_w[:, :-1])
        self.V = self.dx * self.Hz
        self.nfaces = nx if periodic else nx - 1
        dzr = np.diff(self.z_r, axis=1)
        self.hq = np.empty((nx, N))                 # quadrature thickness
        self.hq[:, 1:-1] = 0.5 * (dzr[:, 1:] + dzr[:, :-1])
        self.hq[:, 0] = 0.5 * dzr[:, 0] + (self.z_r[:, 0] - self.z_w[:, 0])
        self.hq[:, -1] = 0.5 * dzr[:, -1] + (self.z_w[:, -1] - self.z_r[:, -1])
        self.gam = self.Hz / self.hq
        self.x = (np.arange(nx) + 0.5) * self.dx

    def face_cols(self, f):
        return f, (f + 1) % self.nx

    def idx(self, i, k):
        return i * self.N + k


def _check(g, rho, kappa, strict=True):
    assert rho.shape == (g.nx, g.N)
    if strict:
        assert np.all(rho[:, :-1] > rho[:, 1:]), "rho must be strictly stable"
    if kappa is None:
        kappa = np.ones((g.nfaces, g.N))
    assert kappa.shape == (g.nfaces, g.N) and np.all(kappa >= 0)
    return kappa


# =====================================================================
# 1. Vectorised path construction and the functional's matrix
# =====================================================================
def _ext_profile(z_w, z_r, rho):
    """Column profile extended linearly to the bottom and surface.
    Returns nodes (z ascending, rho descending), length N+2."""
    rb = rho[0] + (rho[0] - rho[1]) / (z_r[1] - z_r[0]) * (z_r[0] - z_w[0])
    rt = rho[-1] - (rho[-2] - rho[-1]) / (z_r[-1] - z_r[-2]) * (z_w[-1] - z_r[-1])
    zn = np.concatenate(([z_w[0]], z_r, [z_w[-1]]))
    rn = np.concatenate(([rb], rho, [rt]))
    return zn, rn


def stratification(g, rho, gstar):
    """Monotone profile rho_m and node confidence theta in [0, 1]."""
    rho = np.asarray(rho, dtype=float)
    rm = np.maximum.accumulate(rho[:, ::-1], axis=1)[:, ::-1]
    phi = np.clip((rm[:, :-1] - rm[:, 1:])
                  / (np.diff(g.z_r, axis=1) * gstar), 0.0, 1.0)
    theta = np.empty(rho.shape)
    theta[:, 0], theta[:, -1] = phi[:, 0], phi[:, -1]
    theta[:, 1:-1] = np.minimum(phi[:, :-1], phi[:, 1:])
    return rm, theta


def _z_at(r, z, d, side):
    """Depth in a column (r non-increasing with level, z centre depths)
    where the centre-to-centre linear profile has density d, clamped to the
    end nodes. Where the profile is flat at d: side='right' gives the bottom
    of the flat stretch, side='left' its top."""
    asc, zasc = r[::-1], z[::-1]
    raw = np.searchsorted(asc, d, side=side) - 1
    j = np.clip(raw, 0, r.size - 2)
    den = asc[j + 1] - asc[j]
    t = np.where(den > 0, (d - asc[j]) / np.where(den > 0, den, 1.0),
                 1.0 if side == "left" else 0.0)
    out = zasc[j] + np.clip(t, 0.0, 1.0) * (zasc[j + 1] - zasc[j])
    out = np.where(raw < 0, zasc[0], out)              # at or above the top
    return np.where(raw > r.size - 2, zasc[-1], out)   # at or below the bottom


def _merged_weights(g, rho, L, R_, ends="overlap"):
    """Trapezoid weights on the merged node list of the pair (L, R_).
    Returns omega for every level of L and of R_ (0 where no match)."""
    N = g.N
    rL, rR = rho[L], rho[R_]
    okL = (rL >= rR[-1]) & (rL <= rR[0])
    okR = (rR >= rL[-1]) & (rR <= rL[0])
    dens = np.concatenate((rL[okL], rR[okR]))
    tag = np.concatenate((np.zeros(okL.sum(), int), np.ones(okR.sum(), int)))
    lev = np.concatenate((np.nonzero(okL)[0], np.nonzero(okR)[0]))
    order = np.lexsort((-lev, tag, dens))      # ascending rho; ties: L first
    dens, tag, lev = dens[order], tag[order], lev[order]
    # thickness of the open density interval (dens[n], dens[n+1]) in each
    # column: from the bottom of any flat stretch at the lighter bound to
    # the top of any flat stretch at the denser bound
    hL = np.maximum(_z_at(rL, g.z_r[L], dens[:-1], "right")
                    - _z_at(rL, g.z_r[L], dens[1:], "left"), 0.0)
    hR = np.maximum(_z_at(rR, g.z_r[R_], dens[:-1], "right")
                    - _z_at(rR, g.z_r[R_], dens[1:], "left"), 0.0)
    he = np.zeros_like(hL)
    pos = (hL > 0) & (hR > 0)
    he[pos] = 2.0 * hL[pos] * hR[pos] / (hL[pos] + hR[pos])
    om = np.zeros(dens.size)
    om[:-1] += 0.5 * he
    om[1:] += 0.5 * he
    omL, omR = np.zeros(N), np.zeros(N)
    omL[lev[tag == 0]] = om[tag == 0]
    omR[lev[tag == 1]] = om[tag == 1]
    if ends == "half":
        for om_c, col, ok in ((omL, L, okL), (omR, R_, okR)):
            if ok[0]:
                om_c[0] += 0.5 * (g.z_r[col, 0] - g.z_w[col, 0])
            if ok[N - 1]:
                om_c[N - 1] += 0.5 * (g.z_w[col, N] - g.z_r[col, N - 1])
    elif ends in ("overlap", "nocap"):
        if dens.size:
            for kc in (N - 1, 0):
                if kc == N - 1:                # column with the denser top
                    c_is_L = rL[kc] >= rR[kc]
                else:                          # column with the lighter bottom
                    c_is_L = rL[kc] <= rR[kc]
                c, o, om_c, r_o = (L, R_, omL, rR) if c_is_L else (R_, L, omR, rL)
                zt = float(_z_at(r_o, g.z_r[o], rho[c, kc], "left"))
                zb = float(_z_at(r_o, g.z_r[o], rho[c, kc], "right"))
                if kc == N - 1:        # other column's water lighter than it,
                    h_out = g.z_w[c, N] - g.z_r[c, N - 1]
                    d_o = g.z_w[o, N] - zt
                    d_in = zb - g.z_r[o, 0]         # and denser, to its last node
                else:                  # ... denser than it, and lighter
                    h_out = g.z_r[c, 0] - g.z_w[c, 0]
                    d_o = zb - g.z_w[o, 0]
                    d_in = g.z_r[o, N - 1] - zt
                # thickness the landing point stands for in the other column
                h_rec = float(_z_at(r_o, g.hq[o], rho[c, kc], "right"))
                if ends == "nocap":
                    h_rec = np.inf
                om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)
    else:
        raise ValueError(ends)
    return omL, omR


def build_paths(g, rho, kappa=None, weight="merged", use_alpha=True,
                kappa_rule="mean", ends="overlap", rescale=True, gstar=None):
    """Return dict of flat arrays a, b1, b2, c1, c2, w, S (one entry per path)."""
    kappa = _check(g, rho, kappa, strict=gstar is None)
    theta = None
    if gstar is not None:
        if weight != "merged":
            raise ValueError("the blend needs weight='merged'")
        rho, theta = stratification(g, rho, gstar)
    if kappa_rule not in ("mean", "launch"):
        raise ValueError(kappa_rule)
    N = g.N
    kk = np.arange(N)
    acc = {key: [] for key in ("a", "b1", "b2", "c1", "c2", "w", "S")}
    for f in range(g.nfaces):
        L, R_ = g.face_cols(f)
        if weight == "merged":
            om_pair = dict(zip((L, R_),
                               _merged_weights(g, rho, L, R_, ends)))
        for A, B in ((L, R_), (R_, L)):
            rA, rB = rho[A], rho[B]
            ok = (rA >= rB[-1]) & (rA <= rB[0])                 # N1
            asc = rB[::-1]
            j = np.clip(np.searchsorted(asc, rA, side="right") - 1, 0, N - 2)
            khi = N - 1 - j                                     # lighter level
            klo = khi - 1                                       # denser level
            den = rB[klo] - rB[khi]
            c1 = np.where(den > 0, (rA - rB[khi])                # weight on klo
                          / np.where(den > 0, den, 1.0), 0.5)
            c2 = 1.0 - c1
            zB = c1 * g.z_r[B, klo] + c2 * g.z_r[B, khi]
            S = (zB - g.z_r[A]) / g.dx
            alpha = 1.0 / (1.0 + S * S) if use_alpha else np.ones(N)
            hA = g.Hz[A]
            if weight == "merged":
                om = om_pair[A]
                if rescale:
                    om = om * 0.5 * (g.gam[A] + c1 * g.gam[B, klo]
                                     + c2 * g.gam[B, khi])
            elif weight == "harmonic":
                znA, rnA = _ext_profile(g.z_w[A], g.z_r[A], rA)
                znB, rnB = _ext_profile(g.z_w[B], g.z_r[B], rB)
                rwA = np.interp(g.z_w[A], znA, rnA)             # class bounds
                zwB = np.interp(rwA, rnB[::-1], znB[::-1])      # clipped map
                hB = np.maximum(zwB[1:] - zwB[:-1], 0.0)
                om = hA * hB / (hA + hB)
            elif weight == "launch":
                om = 0.5 * hA
            else:
                raise ValueError(weight)
            kap = kappa[f]
            if kappa_rule == "mean":
                kap = 0.5 * (kap + c1 * kap[klo] + c2 * kap[khi])
            w = kap * alpha * om / g.dx
            if theta is not None:
                w = w * theta[A] * (c1 * theta[B, klo] + c2 * theta[B, khi])
            ok &= w > 0
            acc["a"].append(g.idx(A, kk)[ok])
            acc["b1"].append(g.idx(B, klo)[ok])
            acc["b2"].append(g.idx(B, khi)[ok])
            acc["c1"].append(c1[ok])
            acc["c2"].append(c2[ok])
            acc["w"].append(w[ok])
            acc["S"].append(S[ok])
    return {key: np.concatenate(val) for key, val in acc.items()}


def _sigma_weight(thL, thR, sigma_rule):
    """Calibrated along-sigma complement s(thL, thR) with s(t, t) = 1 - t^2."""
    if sigma_rule == "bilinear":
        return 1.0 - thL * thR
    if sigma_rule == "half":
        return 1.0 - 0.5 * (thL * thL + thR * thR)
    if sigma_rule == "max":
        m = np.maximum(thL, thR)
        return 1.0 - m * m
    raise ValueError(sigma_rule)


def _surface_outcrop_chi(g, rho_m, L, R_, gstar):
    """Half-budget surface-only outcrop weight in [0, 0.5] on face (L, R_).
    Nonzero only where a cell is lighter than the neighbour's top cell centre;
    at most one side is positive at any level k, so assigning half the face
    (that side's unused half-budget) avoids double-counting the neighbour's
    still-active neutral path. Bottom outcrops give 0."""
    chiL = np.clip((rho_m[R_, -1] - rho_m[L]) / (gstar * g.Hz[L]), 0.0, 1.0)
    chiR = np.clip((rho_m[L, -1] - rho_m[R_]) / (gstar * g.Hz[R_]), 0.0, 1.0)
    return 0.5 * (chiL + chiR)


def nonlocal_Q(g, rho, kappa=None, weight="merged", use_alpha=True,
               kappa_rule="mean", ends="overlap", rescale=True, gstar=None,
               sigma_rule="bilinear", surface_fallback=None):
    """Q = -E' W E as a sparse matrix (integrated tendency operator)."""
    p = build_paths(g, rho, kappa, weight, use_alpha, kappa_rule, ends,
                    rescale, gstar)
    n_p, n_c = p["a"].size, g.nx * g.N
    rows = np.tile(np.arange(n_p), 3)
    cols = np.concatenate((p["a"], p["b1"], p["b2"]))
    vals = np.concatenate((-np.ones(n_p), p["c1"], p["c2"]))
    E = sp.coo_matrix((vals, (rows, cols)), shape=(n_p, n_c)).tocsr()
    Q = -(E.T @ sp.diags(p["w"]) @ E).tocsr()
    if gstar is not None:                  # along-sigma complement
        if surface_fallback not in (None, "surface"):
            raise ValueError(surface_fallback)
        kap = np.ones((g.nfaces, g.N)) if kappa is None else kappa
        rho_m, theta = stratification(g, rho, gstar)
        fac = np.empty((g.nfaces, g.N))
        for f in range(g.nfaces):
            L, R_ = g.face_cols(f)
            s = _sigma_weight(theta[L], theta[R_], sigma_rule)
            if surface_fallback == "surface":
                chi = _surface_outcrop_chi(g, rho_m, L, R_, gstar)
                s = s + (1.0 - s) * chi
            fac[f] = s
        Q = Q + sigma_Q(g, kap * fac)
    elif surface_fallback is not None:
        raise ValueError("surface_fallback requires gstar")
    return Q


# =====================================================================
# 2. Independent flux-form reference (plain loops, own search routines)
# =====================================================================
def _rho_at_interface(g, rho, A, kw):
    """Density of column A at w-level kw (0..N), linear, extrapolated at ends."""
    N, zr, zw, r = g.N, g.z_r[A], g.z_w[A], rho[A]
    if kw == 0:
        return r[0] + (r[0] - r[1]) / (zr[1] - zr[0]) * (zr[0] - zw[0])
    if kw == N:
        return r[N - 1] - (r[N - 2] - r[N - 1]) / (zr[N - 1] - zr[N - 2]) \
            * (zw[N] - zr[N - 1])
    t = (zw[kw] - zr[kw - 1]) / (zr[kw] - zr[kw - 1])
    return (1.0 - t) * r[kw - 1] + t * r[kw]


def _z_of_rho(g, rho, B, val):
    """Depth in column B where the (end-extrapolated) density equals val;
    clipped to the sea floor / surface."""
    N, zr, zw, r = g.N, g.z_r[B], g.z_w[B], rho[B]
    rbot = _rho_at_interface(g, rho, B, 0)
    rtop = _rho_at_interface(g, rho, B, N)
    if val >= rbot:
        return zw[0]
    if val <= rtop:
        return zw[N]
    if val > r[0]:
        return zw[0] + (rbot - val) / (rbot - r[0]) * (zr[0] - zw[0])
    if val < r[N - 1]:
        return zr[N - 1] + (r[N - 1] - val) / (r[N - 1] - rtop) * (zw[N] - zr[N - 1])
    m = 0
    while m < N - 2 and r[m + 1] > val:
        m += 1
    return zr[m] + (r[m] - val) / (r[m] - r[m + 1]) * (zr[m + 1] - zr[m])


def _zc_of_rho(g, rho, col, val):
    """Depth in column col where the centre-to-centre linear density equals
    val (val must lie within the column's centre range)."""
    N, zr, r = g.N, g.z_r[col], rho[col]
    m = 0
    while m < N - 2 and r[m + 1] > val:
        m += 1
    return zr[m] + (r[m] - val) / (r[m] - r[m + 1]) * (zr[m + 1] - zr[m])


def _zbot_ref(g, rho, col, val):
    """Depth where column col's centre profile has density val; at a flat
    stretch the bottom of it; clamped to the end nodes."""
    N, zr, r = g.N, g.z_r[col], rho[col]
    if val >= r[0]:
        return zr[0]
    if val < r[N - 1]:
        return zr[N - 1]
    m = 0                                  # lowest m with r[m+1] <= val
    while r[m + 1] > val:
        m += 1
    if r[m + 1] == val:
        return zr[m + 1]
    return zr[m] + (r[m] - val) / (r[m] - r[m + 1]) * (zr[m + 1] - zr[m])


def _ztop_ref(g, rho, col, val):
    """As _zbot_ref, but the top of a flat stretch."""
    N, zr, r = g.N, g.z_r[col], rho[col]
    if val > r[0]:
        return zr[0]
    if val <= r[N - 1]:
        return zr[N - 1]
    m = N - 1                              # highest m with r[m-1] >= val
    while r[m - 1] < val:
        m -= 1
    if r[m - 1] == val:
        return zr[m - 1]
    return zr[m] - (val - r[m]) / (r[m - 1] - r[m]) * (zr[m] - zr[m - 1])


def _layer_ref(g, rho, col, d_light, d_dense):
    """Thickness in column col of the open density interval."""
    return max(_zbot_ref(g, rho, col, d_light)
               - _ztop_ref(g, rho, col, d_dense), 0.0)


def _merged_omega_ref(g, rho, A, k, B, a_is_left):
    """Trapezoid weight of node (A,k) on the merged node list of (A,B), by
    brute-force search for the nearest merged node on either side."""
    N, ra, om = g.N, rho[A, k], 0.0
    for side in (+1, -1):                      # +1 denser, -1 lighter
        best = None
        if side > 0 and k >= 1 and rho[A, k - 1] <= rho[B, 0]:
            best = rho[A, k - 1]
        if side < 0 and k <= N - 2 and rho[A, k + 1] >= rho[B, N - 1]:
            best = rho[A, k + 1]
        for m in range(N):
            rb = rho[B, m]
            if rb > rho[A, 0] or rb < rho[A, N - 1]:
                continue                       # not a merged node
            if side > 0:
                hit = rb > ra or (rb == ra and a_is_left)
                if hit and (best is None or rb < best):
                    best = rb
            else:
                hit = rb < ra or (rb == ra and not a_is_left)
                if hit and (best is None or rb > best):
                    best = rb
        if best is not None:
            lo, hi = (ra, best) if side > 0 else (best, ra)
            hA = _layer_ref(g, rho, A, lo, hi)
            hB = _layer_ref(g, rho, B, lo, hi)
            if hA > 0.0 and hB > 0.0:
                om += 0.5 * 2.0 * hA * hB / (hA + hB)
    return om


def _end_omega_ref(g, rho, A, k, B, a_is_left, ends, m, cl, cu):
    """End term of the merged weight for node (A,k); zero unless k is the
    top or bottom level. The caller has already checked that (A,k) lies in
    column B's density range and found its landing bracket (m, m+1) with
    interpolation weights cl, cu."""
    N, ra = g.N, rho[A, k]
    if k not in (0, N - 1):
        return 0.0
    if k == N - 1:
        h_out = g.z_w[A, N] - g.z_r[A, N - 1]
    else:
        h_out = g.z_r[A, 0] - g.z_w[A, 0]
    if ends == "half":
        return 0.5 * h_out
    if ends not in ("overlap", "nocap"):
        raise ValueError(ends)
    rb = rho[B, k]
    if k == N - 1:      # A must be the column with the denser top (tie: left)
        if not (ra > rb or (ra == rb and a_is_left)):
            return 0.0
        d_o = g.z_w[B, N] - _ztop_ref(g, rho, B, ra)
        d_in = _zbot_ref(g, rho, B, ra) - g.z_r[B, 0]
    else:               # A must be the column with the lighter bottom
        if not (ra < rb or (ra == rb and a_is_left)):
            return 0.0
        d_o = _zbot_ref(g, rho, B, ra) - g.z_w[B, 0]
        d_in = g.z_r[B, N - 1] - _ztop_ref(g, rho, B, ra)
    h_rec = (cl * _quad_thickness_ref(g, B, m)
             + cu * _quad_thickness_ref(g, B, m + 1))
    if ends == "nocap":
        h_rec = float("inf")
    return max(min(h_out, d_o, d_in, h_rec), 0.0)


def _quad_thickness_ref(g, A, k):
    """Quadrature thickness of node (A,k): half the centre spacing on each
    side, or the outer half-cell where there is no neighbour."""
    N, zr, zw = g.N, g.z_r[A], g.z_w[A]
    lower = 0.5 * (zr[k] - zr[k - 1]) if k > 0 else zr[0] - zw[0]
    upper = 0.5 * (zr[k + 1] - zr[k]) if k < N - 1 else zw[N] - zr[N - 1]
    return lower + upper


def _stratification_ref(g, rho, gstar):
    """Monotone profile and node confidence, by loops."""
    N = g.N
    rm = np.array(rho, dtype=float)
    theta = np.ones((g.nx, N))
    for i in range(g.nx):
        for k in range(N - 2, -1, -1):
            if rm[i, k] < rm[i, k + 1]:
                rm[i, k] = rm[i, k + 1]
        phi = [min(max((rm[i, k] - rm[i, k + 1])
                       / ((g.z_r[i, k + 1] - g.z_r[i, k]) * gstar), 0.0), 1.0)
               for k in range(N - 1)]
        for k in range(N):
            theta[i, k] = min(phi[max(k - 1, 0)], phi[min(k, N - 2)])
    return rm, theta


def apply_nonlocal_reference(g, rho, T, kappa=None, weight="merged",
                             use_alpha=True, kappa_rule="mean",
                             ends="overlap", rescale=True, gstar=None,
                             sigma_rule="bilinear", surface_fallback=None):
    """L T by explicit loops: one flux per path, scattered to three cells."""
    kappa = _check(g, rho, kappa, strict=gstar is None)
    theta = None
    if gstar is not None:
        if weight != "merged":
            raise ValueError("the blend needs weight='merged'")
        if surface_fallback not in (None, "surface"):
            raise ValueError(surface_fallback)
        rho, theta = _stratification_ref(g, rho, gstar)
    elif surface_fallback is not None:
        raise ValueError("surface_fallback requires gstar")
    if weight not in ("merged", "harmonic", "launch"):
        raise ValueError(weight)
    if kappa_rule not in ("mean", "launch"):
        raise ValueError(kappa_rule)
    N, dx = g.N, g.dx
    tend = np.zeros((g.nx, N))
    for f in range(g.nfaces):
        L, R_ = g.face_cols(f)
        for A, B in ((L, R_), (R_, L)):
            for k in range(N):
                ra = rho[A, k]
                if ra > rho[B, 0] or ra < rho[B, N - 1]:
                    continue                                    # N1: no match
                m = 0
                while m < N - 2 and rho[B, m + 1] > ra:
                    m += 1
                if rho[B, m] > rho[B, m + 1]:
                    cu = (rho[B, m] - ra) / (rho[B, m] - rho[B, m + 1])
                else:
                    cu = 0.5                        # flat bracket: weight 0
                cl = 1.0 - cu
                zb = cl * g.z_r[B, m] + cu * g.z_r[B, m + 1]
                slope = (zb - g.z_r[A, k]) / dx
                alpha = 1.0 / (1.0 + slope * slope) if use_alpha else 1.0
                hA = g.Hz[A, k]
                if weight == "merged":
                    om = (_merged_omega_ref(g, rho, A, k, B, A == L)
                          + _end_omega_ref(g, rho, A, k, B, A == L, ends,
                                           m, cl, cu))
                    if rescale:
                        om *= 0.5 * (
                            hA / _quad_thickness_ref(g, A, k)
                            + cl * g.Hz[B, m] / _quad_thickness_ref(g, B, m)
                            + cu * g.Hz[B, m + 1]
                            / _quad_thickness_ref(g, B, m + 1))
                elif weight == "harmonic":
                    hB = (_z_of_rho(g, rho, B, _rho_at_interface(g, rho, A, k + 1))
                          - _z_of_rho(g, rho, B, _rho_at_interface(g, rho, A, k)))
                    if hB <= 0.0:
                        continue
                    om = hA * hB / (hA + hB)
                else:
                    om = 0.5 * hA
                if om <= 0.0:
                    continue
                kap = kappa[f, k]
                if kappa_rule == "mean":
                    kap = 0.5 * (kap + cl * kappa[f, m] + cu * kappa[f, m + 1])
                w = kap * alpha * om / dx
                if theta is not None:
                    w *= theta[A, k] * (cl * theta[B, m] + cu * theta[B, m + 1])
                flux = w * (cl * T[B, m] + cu * T[B, m + 1] - T[A, k])
                tend[A, k] += flux
                tend[B, m] -= cl * flux
                tend[B, m + 1] -= cu * flux
    if theta is not None:                  # along-sigma complement
        for f in range(g.nfaces):
            L, R_ = g.face_cols(f)
            for k in range(N):
                thL, thR = theta[L, k], theta[R_, k]
                if sigma_rule == "bilinear":
                    s = 1.0 - thL * thR
                elif sigma_rule == "half":
                    s = 1.0 - 0.5 * (thL * thL + thR * thR)
                elif sigma_rule == "max":
                    m = thL if thL >= thR else thR
                    s = 1.0 - m * m
                else:
                    raise ValueError(sigma_rule)
                if surface_fallback == "surface":
                    cL = min(max((rho[R_, N - 1] - rho[L, k])
                                 / (gstar * g.Hz[L, k]), 0.0), 1.0)
                    cR = min(max((rho[L, N - 1] - rho[R_, k])
                                 / (gstar * g.Hz[R_, k]), 0.0), 1.0)
                    s = s + (1.0 - s) * 0.5 * (cL + cR)
                w = (s * kappa[f, k]
                     * 0.5 * (g.Hz[L, k] + g.Hz[R_, k]) / dx)
                flux = w * (T[R_, k] - T[L, k])
                tend[L, k] += flux
                tend[R_, k] -= flux
    return tend / g.V


# =====================================================================
# 3. Comparison operators: legacy-style local triads, along-sigma
# =====================================================================
def triad_Q(g, rho, kappa=None, switching=True, alpha_max=None):
    """Local triads in symmetric functional form (one face volume per triad,
    boundary triads use the nearest interior W-point: the two fixes of
    slides/redi_reassessment.pdf Part II). Residual per triad

        e = dTdx - dRdx * dTdz(w),   dRdx = -(rho_R - rho_L)/dx,
        dTdz(w) = idRz(w) * (T[c,m+1] - T[c,m])

    alpha_max=None: idRz = 1/dRz (unlimited). Otherwise the legacy limiter
    idRz = alpha_max / max(alpha_max*dRz, dRx_max)  (step3d_uv2.F:735, without
    the boundary-layer taper and the f^2 floor)."""
    kappa = _check(g, rho, kappa)
    N, dx = g.N, g.dx
    dRz = rho[:, :-1] - rho[:, 1:]                       # (nx, N-1), > 0
    idRz = 1.0 / dRz
    if alpha_max is not None:
        drx = np.zeros((g.nfaces, N))
        for f in range(g.nfaces):
            L, R_ = g.face_cols(f)
            drx[f] = np.abs(rho[R_] - rho[L])
        dmax = np.zeros((g.nx, N - 1))
        for f in range(g.nfaces):
            both = np.maximum(drx[f, :-1], drx[f, 1:])   # levels m and m+1
            for c in g.face_cols(f):
                dmax[c] = np.maximum(dmax[c], both)
        idRz = alpha_max / np.maximum(alpha_max * dRz, np.maximum(dmax, 1e-300))
    rows, cols, vals, wts = [], [], [], []
    n_t = 0
    for f in range(g.nfaces):
        L, R_ = g.face_cols(f)
        for k in range(N):
            dR = -(rho[R_, k] - rho[L, k]) / dx
            up, lo = min(k, N - 2), max(k - 1, 0)
            if switching:
                sel = ((L, lo), (R_, up)) if dR < 0 else ((L, up), (R_, lo))
                om = 0.5
            else:
                sel = ((L, lo), (L, up), (R_, lo), (R_, up))
                om = 0.25
            Mf = dx * 0.5 * (g.Hz[L, k] + g.Hz[R_, k])
            for c, m in sel:
                rows += [n_t] * 4
                cols += [g.idx(R_, k), g.idx(L, k), g.idx(c, m + 1), g.idx(c, m)]
                vals += [1.0 / dx, -1.0 / dx, -dR * idRz[c, m], dR * idRz[c, m]]
                wts.append(om * kappa[f, k] * Mf)
                n_t += 1
    E = sp.coo_matrix((vals, (rows, cols)), shape=(n_t, g.nx * N)).tocsr()
    return -(E.T @ sp.diags(np.array(wts)) @ E).tocsr()


def sigma_Q(g, kappa=None):
    """Unrotated (along-sigma) Laplacian with the same coefficient."""
    if kappa is None:
        kappa = np.ones((g.nfaces, g.N))
    rows, cols, vals, wts = [], [], [], []
    n_t = 0
    for f in range(g.nfaces):
        L, R_ = g.face_cols(f)
        for k in range(g.N):
            rows += [n_t] * 2
            cols += [g.idx(R_, k), g.idx(L, k)]
            vals += [1.0 / g.dx, -1.0 / g.dx]
            wts.append(kappa[f, k] * g.dx * 0.5 * (g.Hz[L, k] + g.Hz[R_, k]))
            n_t += 1
    E = sp.coo_matrix((vals, (rows, cols)), shape=(n_t, g.nx * g.N)).tocsr()
    return -(E.T @ sp.diags(np.array(wts)) @ E).tocsr()


# =====================================================================
# 4. Helpers
# =====================================================================
def apply(Q, g, T):
    """L T = V^{-1} Q T, shaped (nx, N)."""
    return (Q @ T.ravel()).reshape(g.nx, g.N) / g.V


def vnorm(g, X):
    return np.sqrt(np.sum(g.V * X * X))


def lam_max(Q, g):
    """Largest eigenvalue of -L = -V^{-1} Q (units kappa/length^2)."""
    d = 1.0 / np.sqrt(g.V.ravel())
    M = -(sp.diags(d) @ Q @ sp.diags(d))
    if M.shape[0] <= 1500:
        return np.linalg.eigvalsh(M.toarray()).max()
    return spla.eigsh(M.tocsc(), k=1, which="LA",
                      return_eigenvectors=False)[0]
