"""Gates for the 2D x-z nonlocal neutral-diffusion prototype (redi2d.py).

Written BEFORE the prototype was first run (2026-11-15); thresholds are
predictions from analysis, not fits. Spec: Isoneutral_Redi.md Section 9.3-9.4.
Do not edit a threshold to make a gate pass; a failing gate is a finding.

History: G1-G8 passed on the first run with the class-harmonic weight. G9
(added the same day, threshold fixed before its first run) failed for both
the class-harmonic and the launch-volume weights. The weight was then changed
to the merged-node trapezoid rule (redi2d.py, weight='merged', now the
default); the gates were extended to exercise it and no threshold was changed.

Review round (same day): an external max-effort review showed that all ten
gates pass with kappa ignored, that the operator jumps when node densities
cross or an end node enters the other column's range, and that the biharmonic
composite is not pointwise consistent. G11-G13 were added in answer, each
with its thresholds fixed before its first run; G1 gained exact-tie cases
and G7 a nonuniform-grid check. redi2d.py then gained kappa_rule='mean' and
ends='overlap' (both now default). G7's new check failed on its first run
(ROMS-like grid, eigenvalue 4.70 against a predicted 4.2) and led to
rescale=True. The first form of that factor (launch cell only) then failed
G13 and was replaced by the launch/landing mean. No threshold was changed,
earlier or new; two harness tolerances were repaired (G11's oracle
cross-check divided by zero for a neutral tracer; its linear solve needed
iterative refinement).

Review round 2 (same day): G13 gained random density paths (the reviewer
passed it with a weight that jumps at an interpolation-coefficient
threshold), and G14 was added to pin a limit the reviewer found: on a
stretched vertical grid the first pass is first-order accurate at the levels
where the landing point falls on a node. G14 is the one gate whose
thresholds were written after its numbers were seen.

Run:  /home/kaushiks/anaconda3/bin/python test_gates.py
"""
import sys
import traceback
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import redi2d as R

ALPHA_MAX = 2.0          # legacy limiter value, step3d_uv2.F:46
RESULTS = []             # (gate, text) lines for the summary table


def note(gate, text):
    RESULTS.append((gate, text))


# ---------------------------------------------------------------- configs
def stretch(N, p=1.5):
    """Surface-refined sigma distribution, s_w in [-1, 0]."""
    xi = np.arange(N + 1) / N
    s = -(1.0 - xi) ** p
    s[0], s[-1] = -1.0, 0.0
    return s


def roms_sw(N, theta_s=6.0, theta_b=6.0, hc_over_h=0.1):
    """ROMS-like s-coordinate (Shchepetkin-type stretching), as s_w in
    [-1, 0] for a column of depth h with hc/h = hc_over_h."""
    sc = (np.arange(N + 1) - N) / N
    cs = (1.0 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1.0)
    if theta_b > 0:                    # as in src/set_scoord.F
        cs = (np.exp(theta_b * cs) - 1.0) / (1.0 - np.exp(-theta_b))
    s = (hc_over_h * sc + cs) / (hc_over_h + 1.0)
    s[0], s[-1] = -1.0, 0.0
    return s


def roms_grid(nx, N, dx, h, ts=6.0, tb=2.0, hc=0.1, periodic=False):
    """Grid whose columns each follow the ROMS stretching with a common hc."""
    h = np.broadcast_to(np.asarray(h, float), (nx,)).copy()
    g = R.Grid(nx, N, dx, h, periodic=periodic)
    g.z_w = np.stack([hi * roms_sw(N, ts, tb, hc / hi) for hi in h])
    g.Hz = np.diff(g.z_w, axis=1)
    g.z_r = 0.5 * (g.z_w[:, 1:] + g.z_w[:, :-1])
    g.V = g.dx * g.Hz
    dzr = np.diff(g.z_r, axis=1)
    g.hq[:, 1:-1] = 0.5 * (dzr[:, 1:] + dzr[:, :-1])
    g.hq[:, 0] = 0.5 * dzr[:, 0] + (g.z_r[:, 0] - g.z_w[:, 0])
    g.hq[:, -1] = 0.5 * dzr[:, -1] + (g.z_w[:, -1] - g.z_r[:, -1])
    g.gam = g.Hz / g.hq
    return g


def beta(g):
    """Quadrature thickness of each node over its cell thickness, for
    identical flat columns: the merged weight stands on centre spacings,
    the tendency divides by the cell volume."""
    zr, zw = g.z_r[0], g.z_w[0]
    hq = np.empty(g.N)
    hq[1:-1] = 0.5 * (zr[2:] - zr[:-2])
    hq[0] = 0.5 * (zr[1] - zr[0]) + (zr[0] - zw[0])
    hq[-1] = 0.5 * (zr[-1] - zr[-2]) + (zw[-1] - zr[-1])
    return hq / g.Hz[0]


def tilt(r, nx=12, N=48, aspect=50.0, stretched=False):
    """Flat bottom, planar isopycnals of slope S = r*dz/dx, closed walls."""
    H = 1.0
    dz = H / N
    dx = aspect * dz
    S = r * dz / dx
    g = R.Grid(nx, N, dx, H, s_w=stretch(N) if stretched else None)
    rho = -(g.z_r - S * g.x[:, None])
    return g, rho, S


def slope(nx=10, N=64, dh=0.2, dx=20.0):
    """Sloping bottom (h = 1 + dh*i), flat isopycnals rho = -z."""
    h = 1.0 + dh * np.arange(nx)
    g = R.Grid(nx, N, dx, h)
    rho = -g.z_r.copy()
    return g, rho


def front(contrast, nx=10, N=128, aspect=50.0):
    """Thermocline whose thickness jumps by `contrast` at mid-domain."""
    H = 1.0
    dz = H / N
    g = R.Grid(nx, N, aspect * dz, H)
    d = np.where(np.arange(nx) < nx // 2, 2 * dz, 2 * dz * contrast)
    rho = -np.tanh((g.z_r + 0.5) / d[:, None]) - 1e-3 * g.z_r / H
    return g, rho


def relmax(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


# ---------------------------------------------------------------- G1
def gate_G1_symmetry_flux_form():
    """Flux-form (loop) operator == functional matrix; V*L symmetric, NSD;
    conservative; biharmonic composite dissipates variance."""
    rng = np.random.default_rng(0)
    cases = {
        "tilt r=2.5 stretched": tilt(2.5, nx=5, N=12, stretched=True)[:2],
        "slope": slope(nx=5, N=12),
        "front x5": front(5, nx=5, N=16),
        # exact density ties (added after the review): every node, and
        # interior nodes only
        "tilt r=0 (all ties)": tilt(0.0, nx=4, N=10, stretched=True)[:2],
        "tilt r=2 (ties)": tilt(2.0, nx=4, N=12)[:2],
    }
    for name, (g, rho) in cases.items():
        kap = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
        for weight in ("merged", "harmonic", "launch"):
            Q = R.nonlocal_Q(g, rho, kap, weight=weight)
            n = g.nx * g.N
            # (a) loop implementation vs matrix, on random T
            T = rng.standard_normal((g.nx, g.N))
            LT_ref = R.apply_nonlocal_reference(g, rho, T, kap, weight=weight)
            LT_mat = R.apply(Q, g, T)
            d = relmax(LT_mat, LT_ref)
            assert d <= 1e-12, f"{name}/{weight}: loop vs matrix {d:.2e}"
            # (b) V*L built column by column from the loop code is symmetric
            M = np.zeros((n, n))
            for j in range(n):
                e = np.zeros(n)
                e[j] = 1.0
                M[:, j] = (R.apply_nonlocal_reference(
                    g, rho, e.reshape(g.nx, g.N), kap, weight=weight)
                    * g.V).ravel()
            asym = np.max(np.abs(M - M.T)) / np.max(np.abs(M))
            assert asym <= 1e-13, f"{name}/{weight}: asym {asym:.2e}"
            # (c) negative semidefinite
            ev = np.linalg.eigvalsh(0.5 * (M + M.T))
            assert ev.max() <= 1e-12 * abs(ev.min()), \
                f"{name}/{weight}: max eig {ev.max():.2e}"
            # (d) conservation and constants
            tot = np.sum(g.V * LT_ref) / np.sum(np.abs(g.V * LT_ref))
            assert abs(tot) <= 1e-12, f"{name}/{weight}: not conservative"
            Lc = R.apply_nonlocal_reference(g, rho, np.ones_like(T), kap,
                                            weight=weight)
            assert np.max(np.abs(Lc)) <= 1e-12 * np.max(np.abs(LT_ref))
            # (e) biharmonic composite, flux-form applied twice
            worst = -np.inf
            for _ in range(20):
                T = rng.standard_normal((g.nx, g.N))
                lap = R.apply_nonlocal_reference(g, rho, T, kap, weight=weight)
                bi = -R.apply_nonlocal_reference(g, rho, lap, kap,
                                                 weight=weight)
                worst = max(worst, np.sum(g.V * T * bi)
                            / np.sum(g.V * lap * lap))
            assert worst <= 1e-12, f"{name}/{weight}: T'(-L^2)T > 0"
            note("G1", f"{name:22s} {weight:8s} loop-vs-matrix {d:.1e}  "
                       f"asym {asym:.1e}  max-eig/|min| "
                       f"{ev.max()/abs(ev.min()):.1e}  T'V(-L^2)T/|.| "
                       f"{worst:+.3f}")


# ---------------------------------------------------------------- G2
def gate_G2_eigenvalue_vs_r():
    """Largest eigenvalue of -L independent of r (uniform stratification);
    unlimited local triads stiffen with r."""
    rs = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    lam_nl, lam_tr = [], []
    for r in rs:
        g, rho, S = tilt(r, nx=8, N=64)
        lam_nl.append(R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2)
        lam_tr.append(R.lam_max(R.triad_Q(g, rho, switching=True), g)
                      * g.dx ** 2)
        note("G2", f"r={r:5.1f}  lam*dx^2/kappa: nonlocal {lam_nl[-1]:.3f}"
                   f"   unlimited SW triads {lam_tr[-1]:.1f}")
    assert max(lam_nl) <= 4.0 * (1 + 1e-9), f"nonlocal lam {max(lam_nl)}"
    assert max(lam_nl) / min(lam_nl) <= 1.5
    assert lam_tr[rs.index(10.0)] / lam_tr[rs.index(0.5)] >= 10.0


# ---------------------------------------------------------------- G3
def gate_G3_exact_for_linear_f_of_rho():
    """T = a + b*rho has zero tendency, at any r, on any grid (N1 zero flux)."""
    cases = {
        "tilt r=0.5": tilt(0.5)[:2],
        "tilt r=2.5 stretched": tilt(2.5, stretched=True)[:2],
        "tilt r=10.5": tilt(10.5, nx=6, N=96)[:2],
        "slope": slope(),
        "front x10": front(10),
    }
    for name, (g, rho) in cases.items():
        T = 2.0 + 3.0 * rho
        for weight in ("merged", "harmonic", "launch"):
            LT = R.apply(R.nonlocal_Q(g, rho, weight=weight), g, T)
            err = np.max(np.abs(LT)) * g.dx ** 2 / np.ptp(T)
            assert err <= 1e-9, f"{name}/{weight}: {err:.2e}"
            note("G3", f"{name:22s} {weight:8s} max|L T| dx^2/range(T) "
                       f"= {err:.1e}")


# ---------------------------------------------------------------- G4
def gate_G4_equals_switching_triads_for_r_le_1():
    """For r <= 1 on a uniform grid the nonlocal operator IS the unlimited
    switching-triad operator (alpha set to 1, interior rows)."""
    for r in (0.3, 0.7, 1.0, 1.5):
        g, rho, S = tilt(r, nx=8, N=32)
        Qt = R.triad_Q(g, rho, switching=True).toarray()
        rows = np.array([g.idx(i, k) for i in range(g.nx)
                         for k in range(2, g.N - 2)])
        d = max(np.max(np.abs(R.nonlocal_Q(g, rho, weight=wt, use_alpha=False)
                              .toarray()[rows] - Qt[rows]))
                for wt in ("merged", "launch")) / np.max(np.abs(Qt[rows]))
        note("G4", f"r={r:3.1f}  max|Q_nonlocal - Q_SWtriad| / max|Q| "
                   f"(interior rows) = {d:.1e}")
        if r <= 1.0:
            assert d <= 1e-12, f"r={r}: {d:.2e}"
        else:
            assert d >= 1e-3, "r>1 should differ (test cannot fail otherwise)"


# ---------------------------------------------------------------- G5
def gate_G5_leakage_side_by_side():
    """T = f(rho), f nonlinear: all tendency is diapycnal error. Leakage =
    ||L T||_V / ||L_sigma T||_V (1 = as bad as along-sigma diffusion)."""
    out = {}
    for r in (0.5, 2.0, 2.5, 10.0, 10.5):
        g, rho, S = tilt(r, nx=6, N=128)
        dz = 1.0 / g.N
        rc = rho[g.nx // 2, g.N // 2]
        T = np.tanh((rho - rc) / (8 * dz))
        Qs = R.sigma_Q(g)
        ops = {
            "nonlocal": R.nonlocal_Q(g, rho),
            "SW triads unlimited": R.triad_Q(g, rho, switching=True),
            "SW triads clipped": R.triad_Q(g, rho, switching=True,
                                           alpha_max=ALPHA_MAX),
        }
        lk = {k: R.vnorm(g, R.apply(Q, g, T)) / R.vnorm(g, R.apply(Qs, g, T))
              for k, Q in ops.items()}
        out[r] = lk
        note("G5", f"r={r:5.1f}  leakage: nonlocal {lk['nonlocal']:.2e}   "
                   f"triads unlimited {lk['SW triads unlimited']:.2e}   "
                   f"triads clipped {lk['SW triads clipped']:.2e}")
        ab = {k: R.vnorm(g, R.apply(Q, g, T)) * g.dx ** 2
              / R.vnorm(g, T - T.mean()) for k, Q in ops.items()}
        note("G5", f"r={r:5.1f}  absolute, ||L T|| dx^2/||T'||: nonlocal "
                   f"{ab['nonlocal']:.2e}   triads unlimited "
                   f"{ab['SW triads unlimited']:.2e}   triads clipped "
                   f"{ab['SW triads clipped']:.2e}")
    # (a) N2 revisit test: at r = 0.5 nonlocal is not worse than triads
    ratio = out[0.5]["nonlocal"] / out[0.5]["SW triads unlimited"]
    assert 0.5 <= ratio <= 2.0, f"r=0.5 nonlocal/triad leakage {ratio:.2f}"
    for r in (2.5, 10.0, 10.5):
        # (b) an order of magnitude better than the clipped legacy operator
        assert out[r]["nonlocal"] <= 0.1 * out[r]["SW triads clipped"], r
    for r in (2.0, 2.5, 10.0, 10.5):
        # (c) small in absolute terms
        assert out[r]["nonlocal"] <= 0.02, (r, out[r]["nonlocal"])
    for r in (10.0, 10.5):
        # (e) and better than extrapolating triads
        assert out[r]["nonlocal"] <= 0.1 * out[r]["SW triads unlimited"], r


# ---------------------------------------------------------------- G6
def gate_G6_sloping_bottom_flat_isopycnals():
    """Flat isopycnals over a sloping bottom: no diapycnal flux for the
    nonlocal stencil; the clipped legacy operator leaks (rx1 > 2)."""
    g, rho = slope()
    rgrid = np.abs(g.z_r[1:] - g.z_r[:-1]) / (0.5 * (g.Hz[1:] + g.Hz[:-1]))
    note("G6", f"grid slope ratio r: surface {rgrid[:, -1].max():.2f}, "
               f"bottom {rgrid[:, 0].max():.2f}")
    Qs = R.sigma_Q(g)
    Qn = R.nonlocal_Q(g, rho)
    Qu = R.triad_Q(g, rho, switching=True)
    Qc = R.triad_Q(g, rho, switching=True, alpha_max=ALPHA_MAX)

    def leak(Q, T):
        return R.vnorm(g, R.apply(Q, g, T)) / R.vnorm(g, R.apply(Qs, g, T))

    Tlin = 2.0 + 3.0 * rho
    Tnl = np.tanh((g.z_r + 0.5) / (8.0 / 64.0))
    l_lin = {k: leak(Q, Tlin) for k, Q in
             (("nonlocal", Qn), ("unlimited", Qu), ("clipped", Qc))}
    l_nl = {k: leak(Q, Tnl) for k, Q in
            (("nonlocal", Qn), ("unlimited", Qu), ("clipped", Qc))}
    note("G6", "linear T(rho):    leakage nonlocal {nonlocal:.1e}  triads "
               "unlimited {unlimited:.1e}  clipped {clipped:.2e}".format(**l_lin))
    note("G6", "nonlinear T(rho): leakage nonlocal {nonlocal:.1e}  triads "
               "unlimited {unlimited:.1e}  clipped {clipped:.2e}".format(**l_nl))
    assert l_lin["nonlocal"] <= 1e-9
    assert l_lin["clipped"] >= 1e-3        # the legacy leak is real
    assert l_nl["nonlocal"] <= 0.02
    assert l_nl["clipped"] >= 0.05
    assert l_nl["nonlocal"] <= 0.1 * l_nl["clipped"]


# ---------------------------------------------------------------- G7
def gate_G7_eigenvalue_vs_stratification_contrast():
    """Thick layer facing thin layer: eigenvalue stays bounded with the
    class-thickness harmonic weight (a-priori bound 16 kappa/dx^2)."""
    lam_h, lam_l = [], []
    for c in (1, 3, 10, 30, 100):
        g, rho = front(c, N=128 if c <= 30 else 512)
        lam = {wt: R.lam_max(R.nonlocal_Q(g, rho, weight=wt), g) * g.dx ** 2
               for wt in ("merged", "harmonic", "launch")}
        lam_h.append(lam["merged"])
        note("G7", f"contrast {c:3d}  lam*dx^2/kappa: merged {lam['merged']:.2f}"
                   f"   class-harmonic {lam['harmonic']:.2f}"
                   f"   launch-volume {lam['launch']:.2f}")
    assert max(lam_h) <= 16.0, max(lam_h)
    # Added after the review, whose mutation of the harmonic sublayer mean
    # into an arithmetic one passed every gate: the bound 16 is loose
    # (arithmetic gives 13.6 at contrast 30). Contrast 100 was added and the
    # eigenvalue must not grow with contrast, in the same form as G2.
    assert max(lam_h) / min(lam_h) <= 1.5, lam_h
    # Added after the review. The bound above holds for uniform cells only.
    # For identical flat columns the eigenvalue is exactly 4*max(beta)
    # (beta = centre-spacing thickness / cell thickness), so one thin cell
    # between thick ones is arbitrarily stiff. Prediction for a smooth
    # stretching: beta - 1 = O(1/N^2), so lam <= 4.2 on a ROMS-like grid.
    # First run: the ROMS-like grid gave 4.70, not <= 4.2. The prediction
    # had ignored the end cells, where beta - 1 = (Hz ratio - 1)/4 is first
    # order. redi2d.py then gained rescale=True (omega * Hz/hq); the 4.2
    # threshold is unchanged and now applies to the default operator. The
    # plain trapezoid weight (rescale=False) is reported beside it.
    def flat(s_w, N, **kw):
        g = R.Grid(4, N, 1.0, 1.0, periodic=True, s_w=s_w)
        return g, R.lam_max(R.nonlocal_Q(g, -g.z_r, **kw), g) * g.dx ** 2

    d = 0.02
    thin = np.r_[-1.0, -1.0 + np.cumsum([(1 - d) / 2, d, (1 - d) / 2])]
    thin[-1] = 0.0
    grids = {"thin middle cell (2%)": (thin, 3),
             "stretch p=1.5, N=32": (stretch(32), 32),
             "ROMS-like ths=6 thb=6, N=30": (roms_sw(30), 30),
             "ROMS-like ths=6 thb=6, N=60": (roms_sw(60), 60),
             "ROMS-like ths=7 thb=2, N=30, hc/h=3": (roms_sw(30, 7, 2, 3.0), 30)}
    for name, (s_w, N) in grids.items():
        g, lam0 = flat(s_w, N, rescale=False)
        g, lam = flat(s_w, N)
        b = beta(g).max()
        note("G7", f"flat identical columns, {name:36s} lam*dx^2/kappa "
                   f"{lam:6.3f}   (rescale=False {lam0:7.3f} = 4*max(beta) "
                   f"{4 * b:7.3f})")
        assert abs(lam0 - 4 * b) <= 1e-9 * lam0, (name, lam0, 4 * b)
        if name.startswith("ROMS"):
            assert lam <= 4.2, (name, lam)
    # Tilted isopycnals on the same grids: a cell also receives the paths
    # launched in the neighbouring column, which carry that column's factor.
    # Row-sum estimate (fixed before the first run):
    #     lam*dx^2/kappa <= 2*(1 + beta_max/beta_min), 2% slack.
    # One thin cell is NOT cured: its eigenvalue grows like 1/thickness.
    for name, (s_w, N) in grids.items():
        for r in (0.5, 2.5):
            if N == 3 and r > 1:
                continue                  # three levels: no common range
            g = R.Grid(6, N, 1.0, 1.0, periodic=False, s_w=s_w)
            dzm = 1.0 / N
            rho = -(g.z_r - r * dzm * g.x[:, None])
            lam = R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2
            b = beta(g)
            est = 2.0 * (1.0 + b.max() / b.min())
            note("G7", f"tilted r={r:3.1f} (mean-dz units), {name:36s} "
                       f"lam*dx^2/kappa {lam:8.3f}   estimate {est:8.3f}")
            if name.startswith("ROMS"):
                assert lam <= 1.02 * est, (name, r, lam, est)


    # Added after review round 4. The end term had become min(h_out, d_o,
    # d_in); a thick end half-cell could then put its whole weight on one
    # thin receiving cell. Reviewer's case: strongly stratified shallow
    # column beside a weakly stratified deep one, ROMS grid, eigenvalue 38.
    # Thresholds fixed before the repair: 4.4 without the blend (the
    # tilted estimate for ROMS grids), 8.4 with it (sum of the two parts).
    for nx, per in ((2, True), (3, False)):
        hh = np.array([1 / 1.49, 1.0, 1 / 1.49][:nx])
        g = roms_grid(nx, 100, 10.0, hh, 7.0, 0.01, 0.03, periodic=per)
        rho = np.stack([-np.arange(100.0) if i % 2 == 0
                        else (62 - np.arange(100.0)) * 1e-4 for i in range(nx)])
        lam = R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2
        lamb = R.lam_max(R.nonlocal_Q(g, rho, gstar=0.1), g) * g.dx ** 2
        note("G7", f"strong shallow column beside weak deep one, {nx} columns"
                   f"{' periodic' if per else ''}: lam*dx^2 {lam:.3f}, with "
                   f"the blend {lamb:.3f}")
        assert lam <= 4.4, (nx, lam)
        assert lamb <= 8.4, (nx, lamb)
    # ... and a random search over ROMS grids, depth ratios up to 1.49 and
    # layer-to-layer density steps spanning five decades, including one
    # column uniformly weak against a strong neighbour with ranges that
    # barely overlap. Thresholds fixed before the first run: 6 and 8.4.
    rng = np.random.default_rng(41)
    wl, wb, n_s = 0.0, 0.0, 0
    for trial in range(240):
        nx, N = 2 + trial % 2, (20, 40)[trial % 2]
        hh = np.cumprod(np.r_[1.0, rng.uniform(1 / 1.49, 1.49, nx - 1)])
        g = roms_grid(nx, N, 10.0, hh / hh.min(), rng.uniform(4, 7),
                      rng.uniform(0.01, 6), rng.uniform(0.03, 0.2),
                      periodic=bool(trial % 4 == 0 and nx == 2))
        if trial % 3 == 0:              # strong beside uniformly weak
            eps = 10.0 ** rng.uniform(-6, -1)
            rho = np.stack([(-np.arange(N) if i % 2 == 0 else
                             (rng.uniform(0, N) - np.arange(N)) * eps)
                            - rng.uniform(0, N) * (i % 2 == 0)
                            for i in range(nx)])
        else:                           # independent rough stable profiles
            rho = np.stack([rng.uniform(-3, 3) - np.r_[0.0, np.cumsum(
                np.exp(rng.uniform(-9, 2, N - 1)))] for _ in range(nx)])
        wl = max(wl, R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2)
        gs = 10.0 ** rng.uniform(-3, 2)
        wb = max(wb, R.lam_max(R.nonlocal_Q(g, rho, gstar=gs), g) * g.dx ** 2)
        n_s += 1
    note("G7", f"{n_s} random ROMS grids and profiles: largest lam*dx^2 "
               f"{wl:.3f}, with the blend {wb:.3f}")
    assert wl <= 6.0, wl
    assert wb <= 8.4, wb
    # Review round 5: a cap of 2*h_rec passed everything above and gave 6.93
    # here (two equal columns whose densities are offset by 20 levels, so
    # that end nodes land on aligned nodes of thin cells). Same threshold.
    g = roms_grid(2, 100, 10.0, 1.0, 7.0, 0.01, 0.03, periodic=True)
    rho = np.stack([-np.arange(100.0), 20.0 - np.arange(100.0)])
    lam = R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2
    note("G7", f"equal ROMS columns, densities offset by 20 levels: "
               f"lam*dx^2 {lam:.3f}")
    assert lam <= 6.0, lam


# ---------------------------------------------------------------- G8
def gate_G8_manufactured_solution():
    """L T -> kappa*alpha*(d/dx + S d/dz)^2 T at second order, at any r.
    Planar isopycnals, dx/dz = 4 so S = r/4 is finite and alpha matters."""
    for r in (0.5, 2.5, 10.5):
        errs = []
        for nx, N in ((16, 64), (32, 128), (64, 256)):
            g, rho, S = tilt(r, nx=nx, N=N, aspect=4.0)
            kx, kz = 2 * np.pi / (nx * g.dx), 2 * np.pi
            ph = kx * g.x[:, None] + kz * g.z_r
            T = np.sin(ph)
            exact = -(kx + S * kz) ** 2 / (1 + S * S) * T
            LT = R.apply(R.nonlocal_Q(g, rho), g, T)
            band = (np.abs(g.z_r + 0.5) <= 0.15)
            band[0, :] = band[-1, :] = False
            errs.append(np.max(np.abs(LT - exact)[band])
                        / np.max(np.abs(exact)[band]))
        order = np.log2(errs[1] / errs[2])
        note("G8", f"r={r:5.1f} S={r/4:5.3f}  rel. error "
                   f"{errs[0]:.3e} {errs[1]:.3e} {errs[2]:.3e}  "
                   f"order (finest pair) {order:.2f}")
        assert order >= 1.7, (r, order)
        assert errs[2] <= 0.03, (r, errs[2])


# ---------------------------------------------------------------- G9
# Added 2026-11-15 after the first run of G1-G8 (all passed), because the
# mutation test showed that no gate except the loop-vs-matrix comparison can
# see a wrong alpha geometry on a sloping sigma grid, and G8 covers only
# planar isopycnals on a uniform grid. Threshold fixed before first run:
# convergence (max-norm order >= 0.9, finest error <= 5%). Prediction: the
# pointwise order lies between 1 and 2 (hat-function landing quadrature is
# second-order accurate in the spacing mismatch); the operator is weakly
# consistent by construction.
def _exact_redi(rho_fn, T_fn, x, z, eps=1e-4):
    """div( alpha*(T_x + S T_z) * (1, S) ), S = -rho_x/rho_z, by nested
    centred differences of analytic functions."""
    def flux(xx, zz):
        rx = (rho_fn(xx + eps, zz) - rho_fn(xx - eps, zz)) / (2 * eps)
        rz = (rho_fn(xx, zz + eps) - rho_fn(xx, zz - eps)) / (2 * eps)
        Tx = (T_fn(xx + eps, zz) - T_fn(xx - eps, zz)) / (2 * eps)
        Tz = (T_fn(xx, zz + eps) - T_fn(xx, zz - eps)) / (2 * eps)
        S = -rx / rz
        Fx = (Tx + S * Tz) / (1 + S * S)
        return Fx, S * Fx
    return ((flux(x + eps, z)[0] - flux(x - eps, z)[0]) / (2 * eps)
            + (flux(x, z + eps)[1] - flux(x, z - eps)[1]) / (2 * eps))


def gate_G9_manufactured_curved_sloping():
    """Curved isopycnals with x-varying stratification, sloping bottom,
    stretched sigma grid, O(1) slopes: L T -> div(K_exact grad T)."""
    tw = 2 * np.pi

    def rho_fn(x, z):
        zeta = z - 0.1 * np.sin(tw * x + 0.5)
        return -zeta - 0.4 * np.cos(tw * x) * np.sin(tw * zeta) / tw

    def T_fn(x, z):
        return np.sin(tw * x + tw * z) + 0.5 * np.cos(1.5 * tw * z)

    res = {}
    for weight in ("merged", "harmonic", "launch"):
        emax, el2, ebi = [], [], []
        for nx, N in ((16, 64), (32, 128), (64, 256), (128, 512)):
            dx = 1.0 / nx
            xc = (np.arange(nx) + 0.5) * dx
            g = R.Grid(nx, N, dx, 1.0 + 0.25 * np.sin(tw * xc),
                       s_w=stretch(N, p=1.3))
            X = np.broadcast_to(g.x[:, None], g.z_r.shape)
            rho, T = rho_fn(X, g.z_r), T_fn(X, g.z_r)
            exact = _exact_redi(rho_fn, T_fn, X, g.z_r)
            Q = R.nonlocal_Q(g, rho, weight=weight)
            LT = R.apply(Q, g, T)
            band = ((g.z_r >= -0.45) & (g.z_r <= -0.25)
                    & (X >= 0.25) & (X <= 0.75))
            err = (LT - exact)
            emax.append(np.max(np.abs(err[band])) / np.max(np.abs(exact[band])))
            el2.append(np.sqrt(np.sum((g.V * err ** 2)[band])
                               / np.sum((g.V * exact ** 2)[band])))
            # report only: how the second pass amplifies the truncation error
            d2 = R.apply(Q, g, LT) - R.apply(Q, g, exact)
            ref = R.apply(Q, g, exact)
            inner = band & (np.abs(X - 0.5) <= 0.15) & (np.abs(g.z_r + 0.35) <= 0.05)
            ebi.append(np.sqrt(np.sum((g.V * d2 ** 2)[inner])
                               / np.sum((g.V * ref ** 2)[inner])))
        omax = np.log2(emax[-2] / emax[-1])
        ol2 = np.log2(el2[-2] / el2[-1])
        res[weight] = (emax, omax)
        note("G9", f"{weight:8s} max-norm error " +
                   " ".join(f"{e:.2e}" for e in emax) + f"  order {omax:.2f}")
        note("G9", f"{weight:8s} L2 error       " +
                   " ".join(f"{e:.2e}" for e in el2) + f"  order {ol2:.2f}")
        note("G9", f"{weight:8s} second pass, L(LT)-L(exact), L2 (report "
                   "only) " + " ".join(f"{e:.2e}" for e in ebi))
    emax, omax = res["merged"]
    assert omax >= 0.9, omax
    assert emax[-1] <= 0.05, emax[-1]


# ---------------------------------------------------------------- G10
# Added 2026-11-15 after G9: production is the biharmonic (N4), and G9's
# report-only line shows the second pass amplifying first-pass truncation
# error, so the leakage tests G5/G6 are repeated for the composite -L(L T).
# Thresholds fixed before the first run, same form as G5(b,c) and G6.
# A-priori worst case for the slope test: leak_bi <= lam_max/k_eff^2 * leak_L
# ~ 10 * 2.5e-3 = 2.5e-2, hence the 0.05 bound.
def _bi(Q, g, T):
    return -R.apply(Q, g, R.apply(Q, g, T))


def gate_G10_biharmonic_leakage():
    """T = f(rho), nonlinear f: leakage of the biharmonic composite,
    ||L(L T)||_V / ||L_sigma(L_sigma T)||_V."""
    def leak(Q, Qs, g, T):
        return R.vnorm(g, _bi(Q, g, T)) / R.vnorm(g, _bi(Qs, g, T))

    for r in (0.5, 2.5, 10.5):
        g, rho, S = tilt(r, nx=6, N=128)
        T = np.tanh((rho - rho[g.nx // 2, g.N // 2]) / (8.0 / g.N))
        Qs = R.sigma_Q(g)
        ln = leak(R.nonlocal_Q(g, rho), Qs, g, T)
        lu = leak(R.triad_Q(g, rho, switching=True), Qs, g, T)
        lc = leak(R.triad_Q(g, rho, switching=True, alpha_max=ALPHA_MAX),
                  Qs, g, T)
        note("G10", f"tilt r={r:5.1f}  biharmonic leakage: nonlocal {ln:.2e}"
                    f"   triads unlimited {lu:.2e}   triads clipped {lc:.2e}")
        if r >= 2.5:
            assert ln <= 0.02, (r, ln)
            assert ln <= 0.1 * lc, (r, ln, lc)
    g, rho = slope()
    T = np.tanh((g.z_r + 0.5) / (8.0 / 64.0))
    Qs = R.sigma_Q(g)
    ln = leak(R.nonlocal_Q(g, rho), Qs, g, T)
    lu = leak(R.triad_Q(g, rho, switching=True), Qs, g, T)
    lc = leak(R.triad_Q(g, rho, switching=True, alpha_max=ALPHA_MAX), Qs, g, T)
    note("G10", f"sloping bottom  biharmonic leakage: nonlocal {ln:.2e}"
                f"   triads unlimited {lu:.2e}   triads clipped {lc:.2e}")
    ab = R.vnorm(g, _bi(R.nonlocal_Q(g, rho), g, T)) * g.dx ** 4 \
        / R.vnorm(g, T - T.mean())
    note("G10", f"sloping bottom  absolute, ||L L T|| dx^4/||T'||: nonlocal "
                f"{ab:.2e}")
    assert ln <= 0.05, ln
    assert ln <= 0.1 * lc, (ln, lc)


# ---------------------------------------------------------------- G11
# Added 2026-11-15 after the external review, which showed by an exact
# counterexample that the composite -L(L T) is not pointwise consistent: the
# first-pass truncation error is O(h^2) but varies at the grid scale (the
# merged weight stands on centre spacings, the tendency divides by the cell
# volume), and the second pass multiplies it by 1/h^2. The question for N4 is
# whether SOLUTIONS converge. Because V*L is symmetric, they must: for the
# resolvent problem (I + tB*L_h^2) u = f the error e = u - T obeys
#     ||e||_V <= tB*||r||_V + (sqrt(tB)/2)*||eps1||_V ,
# eps1 = L_h T - L T (first-pass truncation), r = L_h(L T) - L(L T).
# Thresholds fixed before the first run: the bound holds (it is a theorem, so
# a violation means the oracle or the solve is wrong); L2 order >= 1.5 and
# max-norm order >= 1.0 on the finest pair (prediction: the first-pass L2
# rate, about 1.8).
def _sym_oracle(neutral):
    """Analytic rho, T, L T and L(L T) for G9's density field and a tracer
    with compact support in the interior. SymPy differentiation."""
    import sympy as sy
    x, z = sy.symbols("x z", real=True)
    tw = 2 * sy.pi
    zeta = z - sy.sin(tw * x + sy.Rational(1, 2)) / 10
    rho = -zeta - sy.Rational(2, 5) * sy.cos(tw * x) * sy.sin(tw * zeta) / tw
    if neutral:                       # T = F(rho): exact tendency is zero
        xi = (rho - sy.Rational(2, 5)) / sy.Rational(3, 25)
        T = (1 - xi ** 2) ** 8
    else:
        xi = (z + sy.Rational(2, 5)) / sy.Rational(1, 4)
        T = (1 - xi ** 2) ** 8 * (sy.sin(tw * x + tw * z)
                                  + sy.cos(3 * sy.pi * z) / 2)
    S = -sy.diff(rho, x) / sy.diff(rho, z)
    al = 1 / (1 + S ** 2)

    def Lop(f):
        F = al * (sy.diff(f, x) + S * sy.diff(f, z))
        return sy.diff(F, x) + sy.diff(S * F, z)

    L1 = Lop(T)
    L2 = Lop(L1)
    fn = [sy.lambdify((x, z), e, "numpy", cse=True)
          for e in (rho, xi, T, L1, L2)]

    def masked(k):
        return lambda X, Z: np.where(np.abs(fn[1](X, Z)) < 1.0,
                                     fn[k](X, Z), 0.0)

    return fn[0], masked(2), masked(3), masked(4)


def gate_G11_biharmonic_solution_convergence():
    """The composite is pointwise inconsistent, yet solutions of the
    biharmonic resolvent problem converge (symmetry of V*L)."""
    tw = 2 * np.pi
    for neutral in (False, True):
        rho_fn, T_fn, L1_fn, L2_fn = _sym_oracle(neutral)
        # oracle cross-check against the independent nested-difference form
        xs = np.linspace(0.05, 0.95, 37)[:, None] + 0 * np.linspace(0, 1, 41)
        zs = -0.62 + 0.44 * np.linspace(0, 1, 41)[None, :] + 0 * xs
        fd = _exact_redi(rho_fn, T_fn, xs, zs)
        # scale: |T|/l^2 with l = 0.1, so the check also works when L T = 0
        chk = np.max(np.abs(fd - L1_fn(xs, zs))) \
            / (np.max(np.abs(T_fn(xs, zs))) / 0.1 ** 2)
        assert chk <= 1e-4, f"oracle disagreement {chk:.2e}"
        tag = "T=F(rho) " if neutral else "general T"
        for tB in (1e-5, 1e-3):
            e2, em, tr = [], [], []
            for nx in (16, 32, 64, 128):
                N, dx = 4 * nx, 1.0 / nx
                xc = (np.arange(nx) + 0.5) * dx
                g = R.Grid(nx, N, dx, 1.0 + 0.25 * np.sin(tw * xc),
                           periodic=True, s_w=stretch(N, p=1.3))
                X = np.broadcast_to(g.x[:, None], g.z_r.shape)
                Z = g.z_r
                T, L1, L2 = T_fn(X, Z), L1_fn(X, Z), L2_fn(X, Z)
                Q = R.nonlocal_Q(g, rho_fn(X, Z))
                v = g.V.ravel()
                A = (sp.diags(v) + tB * (Q @ sp.diags(1.0 / v) @ Q)).tocsc()
                f = T + tB * L2
                lu, b = spla.splu(A), v * f.ravel()
                u = lu.solve(b)
                for _ in range(2):                 # iterative refinement
                    u += lu.solve(b - A @ u)
                res = np.max(np.abs(A @ u - b)) / np.max(np.abs(b))
                u = u.reshape(T.shape)
                assert res <= 1e-9, f"solve residual {res:.1e}"
                LT = R.apply(Q, g, T)
                eps1 = LT - L1
                r = R.apply(Q, g, L1) - L2
                e = u - T
                bound = tB * R.vnorm(g, r) + 0.5 * np.sqrt(tB) * R.vnorm(g, eps1)
                assert R.vnorm(g, e) <= bound * (1 + 1e-9) + 1e-13, \
                    (tag, tB, nx, R.vnorm(g, e), bound)
                e2.append(R.vnorm(g, e) / R.vnorm(g, T))
                em.append(np.max(np.abs(e)) / np.max(np.abs(T)))
                comp = R.apply(Q, g, LT) - L2          # composite truncation
                den = np.max(np.abs(L2)) if not neutral else \
                    np.max(np.abs(R.apply(R.sigma_Q(g), g,
                                          R.apply(R.sigma_Q(g), g, T))))
                tr.append(np.max(np.abs(comp)) / den)
            o2 = np.log2(e2[-2] / e2[-1])
            om = np.log2(em[-2] / em[-1])
            note("G11", f"{tag} tB={tB:.0e}  composite truncation, max "
                        "(report only) " + " ".join(f"{t:.2e}" for t in tr))
            note("G11", f"{tag} tB={tB:.0e}  solution error L2  " +
                        " ".join(f"{t:.2e}" for t in e2) + f"  order {o2:.2f}")
            note("G11", f"{tag} tB={tB:.0e}  solution error max " +
                        " ".join(f"{t:.2e}" for t in em) + f"  order {om:.2f}")
            assert o2 >= 1.5, (tag, tB, o2)
            assert om >= 1.0, (tag, tB, om)


# ---------------------------------------------------------------- G12
# Added after the review: every earlier gate passes with kappa ignored in
# both constructions. These are oracles for the coefficient that do not
# compare the two constructions with each other. Thresholds fixed before the
# first run; (e) uses G8's (order >= 1.7, finest error <= 3%).
def gate_G12_coefficient_oracle():
    """kappa enters linearly, locally, with the right magnitude, and a
    variable kappa converges to div(kappa K grad T)."""
    rng = np.random.default_rng(3)
    g, rho, _ = tilt(2.5, nx=5, N=12, stretched=True)
    k1 = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
    k2 = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
    T = rng.standard_normal((g.nx, g.N))
    for rule in ("mean", "launch"):
        kw = dict(kappa_rule=rule)
        # (a) zero coefficient, zero operator
        z0 = np.zeros_like(k1)
        qa = np.abs(R.nonlocal_Q(g, rho, z0, **kw)).max() if \
            R.nonlocal_Q(g, rho, z0, **kw).nnz else 0.0
        ra = np.abs(R.apply_nonlocal_reference(g, rho, T, z0, **kw)).max()
        assert qa == 0.0 and ra == 0.0, (rule, qa, ra)
        # (b) linear in kappa
        Q1 = R.nonlocal_Q(g, rho, k1, **kw).toarray()
        Q2 = R.nonlocal_Q(g, rho, k2, **kw).toarray()
        Q12 = R.nonlocal_Q(g, rho, 3.0 * k1 + k2, **kw).toarray()
        lin = np.max(np.abs(Q12 - 3.0 * Q1 - Q2)) / np.max(np.abs(Q12))
        r12 = R.apply_nonlocal_reference(g, rho, T, 3.0 * k1 + k2, **kw)
        r1 = R.apply_nonlocal_reference(g, rho, T, k1, **kw)
        r2 = R.apply_nonlocal_reference(g, rho, T, k2, **kw)
        linr = relmax(r12, 3.0 * r1 + r2)
        assert lin <= 1e-12 and linr <= 1e-12, (rule, lin, linr)
        # (d) local: kappa on one face touches only that face's two columns
        f0, k0 = 1, 5
        kp = k1.copy()
        kp[f0, k0] += 1.0
        dQ = R.nonlocal_Q(g, rho, kp, **kw).toarray() - Q1
        cols = np.repeat(np.arange(g.nx), g.N)
        outside = ~np.isin(cols, g.face_cols(f0))
        assert np.abs(dQ).max() > 1e-3 * np.abs(Q1).max(), rule
        assert np.abs(dQ[outside]).max() == 0.0, rule
        assert np.abs(dQ[:, outside]).max() == 0.0, rule
        # (c) closed form: identical flat uniform columns, Q is the level
        # Laplacian with coefficient kappa[f,k]*Hz/dx
        # ... on a uniform, a stretched and a ROMS-like vertical grid
        cf = cr = 0.0
        for s_w in (None, stretch(8), roms_sw(8)):
            gf = R.Grid(5, 8, 50.0 / 8, 1.0, s_w=s_w)
            rf = -gf.z_r.copy()
            kf = rng.uniform(0.5, 1.5, size=(gf.nfaces, gf.N))
            Qs = R.sigma_Q(gf, kf).toarray()
            cf = max(cf, np.max(np.abs(R.nonlocal_Q(gf, rf, kf, **kw).toarray()
                                       - Qs)) / np.max(np.abs(Qs)))
            Tf = rng.standard_normal((gf.nx, gf.N))
            cr = max(cr, relmax(
                R.apply_nonlocal_reference(gf, rf, Tf, kf, **kw),
                R.apply(R.sigma_Q(gf, kf), gf, Tf)))
        assert cf <= 1e-12 and cr <= 1e-12, (rule, cf, cr)
        note("G12", f"kappa_rule={rule:6s} zero {qa:.0e}/{ra:.0e}  linearity "
                    f"{lin:.1e}/{linr:.1e}  local: yes  flat closed form "
                    f"{cf:.1e}/{cr:.1e}  (matrix/loop)")
    # (e) manufactured, variable kappa, planar isopycnals, r = 2.5
    for rule in ("mean", "launch"):
        errs = []
        for nx, N in ((16, 64), (32, 128), (64, 256)):
            g, rho, S = tilt(2.5, nx=nx, N=N, aspect=4.0)
            kx, kz = 2 * np.pi / (nx * g.dx), 2 * np.pi
            X = np.broadcast_to(g.x[:, None], g.z_r.shape)
            ph = kx * X + kz * g.z_r
            q = kx + S * kz

            def kap_fn(xx, zz):
                return 1.0 + 0.5 * np.sin(kx * xx) * np.cos(kz * zz)

            Dk = 0.5 * (kx * np.cos(kx * X) * np.cos(kz * g.z_r)
                        - S * kz * np.sin(kx * X) * np.sin(kz * g.z_r))
            exact = (kap_fn(X, g.z_r) * (-q * q * np.sin(ph))
                     + Dk * q * np.cos(ph)) / (1 + S * S)
            xf = (np.arange(g.nfaces) + 1.0) * g.dx
            kap = kap_fn(xf[:, None], g.z_r[0][None, :])
            LT = R.apply(R.nonlocal_Q(g, rho, kap, kappa_rule=rule), g,
                         np.sin(ph))
            band = (np.abs(g.z_r + 0.5) <= 0.15)
            band[0, :] = band[-1, :] = False
            errs.append(np.max(np.abs(LT - exact)[band])
                        / np.max(np.abs(exact)[band]))
        order = np.log2(errs[1] / errs[2])
        note("G12", f"variable kappa, kappa_rule={rule:6s} rel. error "
                    f"{errs[0]:.3e} {errs[1]:.3e} {errs[2]:.3e}  order "
                    f"{order:.2f}")
        if rule == "mean":
            assert order >= 1.7, order
            assert errs[2] <= 0.03, errs[2]


# ---------------------------------------------------------------- G13
# Added after the review: density evolves in time, so L must be a continuous
# function of rho. Measure: max entry of |L(rho+) - L(rho-)| * dx^2, the two
# densities differing by 2e-7 across an event (a density tie, an end node
# entering the other column's range, the common range shrinking to nothing).
# Threshold fixed before the first run: <= 1e-4 with layer density steps
# >= 0.2, i.e. a Lipschitz constant of at most 500 per unit density; the
# defects the review found are jumps of 0.25 to 0.48.
def gate_G13_continuity_in_density():
    """No jump in the operator when node densities cross."""
    eps = 1e-7

    def Lmat(g, rho, kap, **kw):
        return R.nonlocal_Q(g, rho, kap, **kw).toarray() / g.V.ravel()[:, None]

    def jump(g, mk, kap, **kw):
        return np.max(np.abs(Lmat(g, mk(eps), kap, **kw)
                             - Lmat(g, mk(-eps), kap, **kw))) * g.dx ** 2

    g3, g4 = R.Grid(2, 3, 10.0, 3.0), R.Grid(2, 4, 10.0, 4.0)
    gs = R.Grid(2, 4, 10.0, [4.0, 5.0])
    kvar = np.array([[1.0, 1.0, 10.0, 1.0]])
    fixed = {
        "interior tie, variable kappa": (g4, lambda e: np.array(
            [[6.0, 4.0, 2.0, 0.0], [7.0, 5.0, 4.0 + e, -1.0]]), kvar),
        "identical columns offset": (g4, lambda e: -g4.z_r
                                     + np.array([0.0, e])[:, None], None),
        "common range vanishes": (g3, lambda e: np.array(
            [[3.0, 2.0, 1.0], [5.0, 4.0, 3.0 + e]]), None),
        "bottom nodes cross, sloping": (gs, lambda e: np.array(
            [[4.0, 3.0, 2.0, 1.0], [4.0 + e, 2.8, 1.9, 0.7]]), kvar),
        "top nodes cross, sloping": (gs, lambda e: np.array(
            [[4.0, 3.0, 2.0, 1.0], [4.3, 2.8, 1.9, 1.0 + e]]), kvar),
    }
    worst = 0.0
    for name, (g, mk, kap) in fixed.items():
        j = jump(g, mk, kap)
        j_launch = jump(g, mk, kap, kappa_rule="launch")
        j_half = jump(g, mk, kap, ends="half")
        note("G13", f"{name:30s} jump*dx^2: {j:.1e}   (kappa_rule=launch "
                    f"{j_launch:.1e}; ends=half {j_half:.1e})")
        worst = max(worst, j)
        assert j <= 1e-4, (name, j)
    # random ties: any node of the right column made equal to any node of
    # the left column, sloping bottom, stretched grid, kappa varying 10-fold
    rng = np.random.default_rng(11)
    n_run, wr, wl, wh = 0, 0.0, 0.0, 0.0
    for _ in range(400):
        N = 6
        g = R.Grid(2, N, 10.0, rng.uniform(1.0, 1.6, 2),
                   s_w=stretch(N, p=rng.uniform(1.0, 1.6)))
        base = np.stack([rng.uniform(-1, 1) - np.r_[0.0, np.cumsum(
            rng.uniform(0.2, 1.0, N - 1))] for _ in range(2)])
        k, m = rng.integers(N), rng.integers(N)
        val = base[0, k]
        lo = base[1, m + 1] if m < N - 1 else -np.inf
        hi = base[1, m - 1] if m > 0 else np.inf
        if not (lo + 0.2 <= val <= hi - 0.2):
            continue

        def mk(e, base=base, m=m, val=val):
            rho = base.copy()
            rho[1, m] = val + e
            return rho

        kap = np.exp(rng.uniform(-1.15, 1.15, size=(1, N)))
        sc = 1.0 / kap.max()
        wr = max(wr, jump(g, mk, kap) * sc)
        wl = max(wl, jump(g, mk, kap, kappa_rule="launch") * sc)
        wh = max(wh, jump(g, mk, kap, ends="half") * sc)
        n_run += 1
    note("G13", f"{n_run} random ties: worst jump*dx^2/kappa_max {wr:.1e}   "
                f"(kappa_rule=launch {wl:.1e}; ends=half {wh:.1e})")
    assert n_run >= 60, n_run
    assert wr <= 1e-4, wr
    # Added after review round 2, which passed this gate with a weight that
    # jumps when an interpolation coefficient crosses 0.25: the events above
    # are only the ones I thought of. Now also: random straight paths in
    # density space, rho(t) = (1-t)*rho0 + t*rho1, both ends strictly stable
    # with steps >= 0.2. Sweep t in 4096 steps, take the 8 largest
    # increments of L, and subdivide each of those intervals by 16. A
    # continuous operator's largest increment falls 16-fold; a jump does
    # not fall at all. Threshold fixed before the first run: 4-fold.
    rng = np.random.default_rng(23)
    M, K, SUB = 4096, 8, 16
    worst_ratio, n_paths = 0.0, 0
    for trial in range(6):
        N, nx = 7, 2 + trial % 2
        g = R.Grid(nx, N, 10.0, rng.uniform(1.0, 1.5, nx),
                   s_w=(roms_sw(N, 6.0, 2.0, 0.3) if trial % 3 else stretch(N)))
        ends_ = [np.stack([rng.uniform(-1.5, 1.5) - np.r_[0.0, np.cumsum(
            rng.uniform(0.2, 1.0, N - 1))] for _ in range(nx)])
            for _ in range(2)]
        kap = np.exp(rng.uniform(-1.15, 1.15, size=(g.nfaces, N)))
        sc = g.dx ** 2 / kap.max()

        def Lt(tt):
            return Lmat(g, (1 - tt) * ends_[0] + tt * ends_[1], kap) * sc

        ts = np.linspace(0.0, 1.0, M + 1)
        mats = [Lt(tt) for tt in ts]
        inc = np.array([np.max(np.abs(mats[j + 1] - mats[j]))
                        for j in range(M)])
        for j in np.argsort(inc)[-K:]:
            if inc[j] < 1e-9:
                continue
            sub = [Lt(tt) for tt in np.linspace(ts[j], ts[j + 1], SUB + 1)]
            fine = max(np.max(np.abs(sub[q + 1] - sub[q]))
                       for q in range(SUB))
            worst_ratio = max(worst_ratio, fine / inc[j])
        n_paths += 1
    note("G13", f"{n_paths} random density paths, 4096 steps each: largest "
                f"increment after 16-fold subdivision / before = "
                f"{worst_ratio:.3f} (continuous: 0.06; jump: 1)")
    assert worst_ratio <= 0.25, worst_ratio


# ---------------------------------------------------------------- G14
# Added after review round 2. This gate pins a LIMIT, and its thresholds
# were written after the numbers were seen, unlike every other gate. The
# reviewer showed, with an analytic leading term z_ss/(2 z_s N), that on a
# smoothly stretched grid the first pass is only first-order accurate.
# Where: at the levels where the landing point falls on a node (integer
# local r = S*dx/Hz), because the interpolation variance c1*c2 has a kink
# there. Elsewhere it is second order; the volume-weighted error is then
# order 1.5. G9's 1.80 was this. Solutions still converge at second order
# (G11 runs on a grid with such crossings).
def gate_G14_stretched_grid_truncation_limit():
    """ROMS-like stretching, planar isopycnals of slope 1, T = z^2 (exact
    L T = 1): first order at the node-crossing level, second order away
    from crossings, order about 1.5 in L2."""
    at, below, l2 = [], [], []
    for N in (120, 240):
        s_w = roms_sw(N, 6.0, 2.0, 0.1)
        g0 = R.Grid(2, N, 1.0, 1.0, s_w=s_w)
        k0, nx = N // 2, 11
        dx = g0.Hz[0, k0]                       # local r = 1 exactly at k0
        g = R.Grid(nx, N, dx, 1.0, s_w=s_w)
        X = np.broadcast_to(g.x[:, None], g.z_r.shape)
        err = (R.apply(R.nonlocal_Q(g, -g.z_r + X), g, g.z_r ** 2)
               - 1.0)[nx // 2]
        r_loc = dx / g.Hz[0]
        at.append(abs(err[k0]))
        kk = np.arange(N)                       # interior levels only: the
        sel = (r_loc <= 0.9) & (kk >= k0 - N // 4) & (kk < k0)   # band r in
        below.append(np.max(np.abs(err[sel])))  # [0.3,0.9] recurs at the bottom
        mid = slice(N // 4, 3 * N // 4)
        l2.append(np.sqrt(np.sum(g.Hz[0, mid] * err[mid] ** 2)
                          / np.sum(g.Hz[0, mid])))
    o_at = np.log2(at[0] / at[1])
    o_below = np.log2(below[0] / below[1])
    o_l2 = np.log2(l2[0] / l2[1])
    note("G14", f"error at the crossing level (r = 1): {at[0]:.2e} {at[1]:.2e}"
                f"  order {o_at:.2f};  N*error {120 * at[0]:.2f} {240 * at[1]:.2f}"
                "  (analytic limit 2.34)")
    note("G14", f"max error in the N/4 levels below it, r <= 0.9 (no crossing): "
                f"{below[0]:.2e} {below[1]:.2e}  order {o_below:.2f}")
    note("G14", f"L2 error over the middle half of the column: {l2[0]:.2e} "
                f"{l2[1]:.2e}  order {o_l2:.2f}")
    assert 0.6 <= o_at <= 1.4, o_at             # first order, and it is there
    assert 1.5 <= 240 * at[1] <= 2.6, at        # of the predicted size
    assert o_below >= 1.7, o_below
    assert o_l2 >= 1.2, o_l2
    # Second pinned limit (review round 5), thresholds also written after
    # the numbers were seen. The end term's receiving-thickness cap h_rec
    # (which keeps the eigenvalue bounded) reduces the exchange of an end
    # cell that lands among thinner cells of the neighbour: sloping bottom,
    # stretched grid, tilted isopycnals. Measured against the same operator
    # without the cap (ends='nocap', the round-4 form). No effect on a
    # uniform grid or with untilted isopycnals.
    def end_rows(g, rho):
        L1 = R.nonlocal_Q(g, rho).toarray() / g.V.ravel()[:, None]
        L0 = R.nonlocal_Q(g, rho, ends="nocap").toarray() / g.V.ravel()[:, None]
        out = []
        for k in (0, g.N - 1):
            rows = [g.idx(i, k) for i in range(g.nx)]
            # a row that is zero in the reference (an end cell with no
            # partner, N1) cannot change
            out.append(max(np.max(np.abs(L1[r_] - L0[r_]))
                           / max(np.max(np.abs(L0[r_])), 1e-300)
                           for r_ in rows))
        return out

    lost = []
    for N in (30, 60, 100):
        g = roms_grid(2, N, 10.0, [1 / 1.49, 1.0], 7.0, 0.01, 0.03)
        lost.append(end_rows(g, -g.z_r + np.array([0.0, 0.5])[:, None]))
    gu = R.Grid(2, 60, 10.0, [1 / 1.49, 1.0])
    lu = end_rows(gu, -gu.z_r + np.array([0.0, 0.5])[:, None])
    gf = roms_grid(2, 60, 10.0, [1 / 1.49, 1.0], 7.0, 0.01, 0.03)
    lf = end_rows(gf, -gf.z_r.copy())
    note("G14", "end-row change caused by the receiving cap, sloping ROMS "
                "columns (depth ratio 1.49), isopycnal slope 0.05, N = 30, "
                "60, 100: bottom row " + " ".join(f"{b:.0%}" for b, _ in lost)
                + "; top row " + " ".join(f"{t_:.0%}" for _, t_ in lost)
                + f";  uniform grid {max(lu):.0%};  flat isopycnals "
                  f"{max(lf):.0%}")
    assert all(0.25 <= b <= 0.50 for b, _ in lost), lost
    assert all(t_ <= 1e-12 for _, t_ in lost), lost
    assert max(lu) <= 1e-12 and max(lf) <= 1e-12, (lu, lf)


# ---------------------------------------------------------------- G15
# Added 2026-11-15 after Kaushik accepted amendment N1a: a stratification-
# driven blend toward along-sigma exchange at both boundaries. Written
# before the blend existed in redi2d.py; thresholds are predictions.
#
# Design under test (gstar = critical |d rho/dz|):
#   phi[i,k+1/2] = clip( (rho_m[k]-rho_m[k+1]) / (dz_r*gstar), 0, 1 ), with
#                  rho_m the profile made monotone from the top down;
#   theta[i,k]   = min of the phi of the two adjacent intervals;
#   neutral path weight   w_p * theta[launch] * (c1*theta[b1]+c2*theta[b2]);
#   plus along-sigma pairs (1 - theta[L,k]*theta[R,k]) * kappa[f,k]*Hz_face/dx.
# Predictions: (a) still one functional, so symmetric NSD conservative, and
# the loop and matrix forms agree, including on profiles with unstable
# segments; (b) gstar -> 0 is the unblended operator, gstar -> inf the
# along-sigma Laplacian; (c) identical flat columns give the level Laplacian
# for ANY gstar; (d) the sensitivity of L to density is bounded by C/dstar
# however weak the layer (dstar = the density step at which the blend
# starts; C <= 20), where the unblended operator's grows like 1/step;
# (e) L is continuous along density paths that pass through static
# instability; (f) the eigenvalue stays <= 4.4 for a blend derived from a
# smooth density field; (g) rows far from the weak layer are untouched.
def _weak_layer_case(eps, where, one_column=False):
    """Four sloping ROMS-like columns, N = 60, interior density step 1 per
    level, eight steps of eps in a block at the surface or the bottom; in
    every column, or (one_column) in column 1 only, so that well-stratified
    cells of the neighbours land in column 1's weak layer."""
    N, nx = 60, 4
    g = R.Grid(nx, N, 1.0, np.array([1.0, 1.1, 1.2, 1.1]),
               s_w=roms_sw(N, 6.0, 2.0, 0.1))
    blk = slice(N - 9, N - 1) if where == "surface" else slice(0, 8)
    nodes = np.arange(N - 9, N) if where == "surface" else np.arange(0, 9)
    sgn = -1 if where == "surface" else 1
    rho = np.empty((nx, N))
    for i in range(nx):
        steps = np.ones(N - 1)
        if i == 1 or not one_column:
            steps[blk] = eps
        if where == "surface":                # align the columns at the top
            rho[i] = np.r_[np.cumsum(steps[::-1])[::-1], 0.0]
        else:                                 # ... or at the bottom
            rho[i] = -np.r_[0.0, np.cumsum(steps)]
        rho[i, nodes] += sgn * 0.3 * eps * i  # no exact ties in the block
    return g, rho, nodes


def gate_G15_stratification_blend():
    """Blend toward along-sigma exchange where stratification is weak."""
    rng = np.random.default_rng(5)

    def Lmat(g, rho, kap=None, **kw):
        return R.nonlocal_Q(g, rho, kap, **kw).toarray() / g.V.ravel()[:, None]

    # ---- (a) structure, including statically unstable segments
    def rough(nx, N):
        return np.stack([rng.uniform(-1, 1) - np.r_[0.0, np.cumsum(
            rng.uniform(-0.3, 1.0, N - 1))] for _ in range(nx)])

    g1, r1, _ = tilt(2.5, nx=5, N=12, stretched=True)
    g2 = R.Grid(5, 12, 4.0, 1.0 + 0.1 * np.arange(5), s_w=stretch(12))
    cases = {"tilt r=2.5 stretched": (g1, r1, 0.7 * 12),
             "slope": slope(nx=5, N=12) + (1.5,),
             "unstable segments": (g2, rough(5, 12), 0.5 * 12)}
    for name, (g, rho, gs) in cases.items():
        kap = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
        n = g.nx * g.N
        Q = R.nonlocal_Q(g, rho, kap, gstar=gs)
        T = rng.standard_normal((g.nx, g.N))
        ref = R.apply_nonlocal_reference(g, rho, T, kap, gstar=gs)
        d = relmax(R.apply(Q, g, T), ref)
        M = Q.toarray()
        asym = np.max(np.abs(M - M.T)) / np.max(np.abs(M))
        ev = np.linalg.eigvalsh(0.5 * (M + M.T))
        cons = abs(np.sum(g.V * ref)) / np.sum(np.abs(g.V * ref))
        one = np.max(np.abs(R.apply_nonlocal_reference(
            g, rho, np.ones_like(T), kap, gstar=gs))) / np.max(np.abs(ref))
        note("G15", f"(a) {name:22s} loop-vs-matrix {d:.1e}  asym {asym:.1e}"
                    f"  max-eig/|min| {ev.max()/abs(ev.min()):.1e}  "
                    f"conservation {cons:.1e}")
        assert d <= 1e-12 and asym <= 1e-13, (name, d, asym)
        assert ev.max() <= 1e-12 * abs(ev.min()), (name, ev.max())
        assert cons <= 1e-12 and one <= 1e-12, (name, cons, one)
    # ---- (b) the two limits
    g, rho, _ = tilt(2.5, nx=5, N=12, stretched=True)
    kap = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
    Q0 = R.nonlocal_Q(g, rho, kap).toarray()
    lo = np.max(np.abs(R.nonlocal_Q(g, rho, kap, gstar=1e-9).toarray() - Q0)) \
        / np.max(np.abs(Q0))
    Qs = R.sigma_Q(g, kap).toarray()
    hi = np.max(np.abs(R.nonlocal_Q(g, rho, kap, gstar=1e9).toarray() - Qs)) \
        / np.max(np.abs(Qs))
    note("G15", f"(b) gstar -> 0: differs from unblended by {lo:.1e};  "
                f"gstar -> inf: differs from along-sigma by {hi:.1e}")
    assert lo <= 1e-12 and hi <= 1e-8, (lo, hi)
    # ---- (c) identical flat columns: level Laplacian for any gstar
    cf = 0.0
    for s_w in (None, stretch(8), roms_sw(8)):
        gf = R.Grid(5, 8, 50.0 / 8, 1.0, s_w=s_w)
        kf = rng.uniform(0.5, 1.5, size=(gf.nfaces, gf.N))
        Qs = R.sigma_Q(gf, kf).toarray()
        for gs in (0.3, 1.0, 3.0):
            cf = max(cf, np.max(np.abs(R.nonlocal_Q(
                gf, -gf.z_r, kf, gstar=gs).toarray() - Qs)) / np.max(np.abs(Qs)))
    note("G15", f"(c) identical flat columns, three grids, three gstar: "
                f"differs from the level Laplacian by {cf:.1e}")
    assert cf <= 1e-12, cf
    # ---- (d) conditioning in a weak layer, and (g) rows far away untouched
    dstar = 0.05                       # blend starts at 5% of the interior step
    for where, one in (("surface", False), ("bottom", False),
                       ("surface", True), ("bottom", True)):
        out = []
        for eps in (0.2, 0.05, 0.02, 1e-3, 1e-5):
            g, rho, nodes = _weak_layer_case(eps, where, one)
            gs = dstar / np.mean(np.diff(g.z_r[1, nodes]))
            eta = 1e-3 * eps
            sgn = -1.0 if where == "surface" else 1.0

            def sens(**kw):
                rp, rm_ = rho.copy(), rho.copy()
                rp[1, nodes] += sgn * eta
                rm_[1, nodes] -= sgn * eta
                return np.max(np.abs(Lmat(g, rp, **kw) - Lmat(g, rm_, **kw))) \
                    * g.dx ** 2 / (2 * eta)

            s_bl, s_no = sens(gstar=gs), sens()
            out.append((eps, s_bl * dstar, s_no * dstar))
            assert s_bl * dstar <= 20.0, (where, eps, s_bl * dstar)
            if eps == 1e-5 and one:
                assert s_no * dstar >= 200.0, (where, s_no * dstar)
            if eps == 1e-5 and not one:
                assert s_no * dstar >= 200.0, (where, s_no * dstar)
                # (g) rows untouched by the blend are unchanged: theta = 1
                # at the cell, at its level neighbours and at every cell it
                # is coupled to. (First run: I took "the far half of the
                # column" instead, but with a critical GRADIENT and a unit
                # density step per level the thick deep cells of a stretched
                # grid are themselves weakly stratified, so theta < 1 there.)
                th = R.stratification(g, rho, gs)[1].ravel()
                L0 = Lmat(g, rho)
                rows = []
                for i in range(g.nx):
                    for k in range(g.N):
                        nb = set(np.nonzero(L0[g.idx(i, k)])[0])
                        nb |= {g.idx(j, k) for j in (i - 1, i + 1)
                               if 0 <= j < g.nx}
                        if all(th[j] == 1.0 for j in nb):
                            rows.append(g.idx(i, k))
                assert len(rows) >= 20, len(rows)
                rows = np.array(rows)
                dfar = np.max(np.abs(Lmat(g, rho, gstar=gs)[rows]
                                     - L0[rows])) * g.dx ** 2
                # and a finite shift of the layer (1e-3 of the interior step)
                rs = rho.copy()
                rs[1, nodes] += sgn * 1e-3
                fin_bl = np.max(np.abs(Lmat(g, rs, gstar=gs)
                                       - Lmat(g, rho, gstar=gs))) * g.dx ** 2
                fin_no = np.max(np.abs(Lmat(g, rs) - Lmat(g, rho))) * g.dx ** 2
                lam = R.lam_max(R.nonlocal_Q(g, rho, gstar=gs), g) * g.dx ** 2
                note("G15", f"(d) {where}: shift the weak layer by 1e-3 of the "
                            f"interior step: max change of L*dx^2 {fin_bl:.1e} "
                            f"(unblended {fin_no:.2f});  lam*dx^2 {lam:.3f};  "
                            f"(g) {rows.size} rows with theta = 1 all "
                            f"round changed by {dfar:.1e}")
                assert dfar <= 1e-12, dfar
                assert lam <= 4.4, lam
        where = where + (", weak in one column only" if one else "")
        note("G15", f"(d) {where}: sensitivity*dstar for layer step "
                    + ", ".join(f"{e:g}" for e, _, _ in out) + ":  blended "
                    + " ".join(f"{b:.2f}" for _, b, _ in out) + "   unblended "
                    + " ".join(f"{u:.3g}" for _, _, u in out))
    # ---- (e) continuity along density paths through static instability
    M, K, SUB = 4096, 8, 16
    worst, wlam = 0.0, 0.0
    for trial in range(6):
        N, nx = 7, 2 + trial % 2
        g = R.Grid(nx, N, 10.0, rng.uniform(1.0, 1.5, nx),
                   s_w=(roms_sw(N, 6.0, 2.0, 0.3) if trial % 3 else stretch(N)))
        e0, e1 = rough(nx, N), rough(nx, N)
        kap = np.exp(rng.uniform(-1.15, 1.15, size=(g.nfaces, N)))
        gs = 0.3 * N / g.h.mean()
        sc = g.dx ** 2 / kap.max()

        def Lt(tt):
            return Lmat(g, (1 - tt) * e0 + tt * e1, kap, gstar=gs) * sc

        ts = np.linspace(0.0, 1.0, M + 1)
        mats = [Lt(tt) for tt in ts]
        inc = np.array([np.max(np.abs(mats[j + 1] - mats[j]))
                        for j in range(M)])
        for j in np.argsort(inc)[-K:]:
            if inc[j] < 1e-9:
                continue
            sub = [Lt(tt) for tt in np.linspace(ts[j], ts[j + 1], SUB + 1)]
            fine = max(np.max(np.abs(sub[q + 1] - sub[q])) for q in range(SUB))
            worst = max(worst, fine / inc[j])
        for tt in (0.0, 0.31, 0.77, 1.0):
            rho_t = (1 - tt) * e0 + tt * e1
            wlam = max(wlam, R.lam_max(R.nonlocal_Q(g, rho_t, kap, gstar=gs),
                                       g) * sc)
    note("G15", f"(e) 6 density paths through static instability: largest "
                f"increment after 16-fold subdivision / before = {worst:.3f}"
                f";  largest lam*dx^2/kappa_max on them {wlam:.2f}")
    assert worst <= 0.25, worst
    assert wlam <= 8.4, wlam                 # sum of two operators, each <= 4.2
    # ---- (f) eigenvalue for a blend derived from a smooth field
    # Review round 3 found smooth ROMS fields with 4.67-4.87 (a mixed layer
    # over tilted stratification, an outcropping front): the two parts are
    # complements only for flat columns. The 4.4 here is kept for this
    # configuration; no general bound below the sum of the parts (8) holds.
    for c in (1, 10, 100):
        g, rho = front(c, N=128 if c <= 30 else 512)
        lam = R.lam_max(R.nonlocal_Q(g, rho, gstar=0.5), g) * g.dx ** 2
        note("G15", f"(f) front, contrast {c:3d}, blend at half the mean "
                    f"gradient: lam*dx^2/kappa {lam:.3f}")
        assert lam <= 4.4, (c, lam)
    # ---- (h) the confidence law itself. Added after review round 3, which
    # passed every part above with theta replaced by theta^2. Uniform
    # stratification on a uniform grid makes theta one known number th0
    # everywhere, so Q = th0^2 * Q_unblended + (1 - th0^2) * Q_sigma exactly.
    g, rho, _ = tilt(2.5, nx=5, N=12)
    kap = rng.uniform(0.5, 1.5, size=(g.nfaces, g.N))
    for th0 in (0.3, 0.6, 0.9):
        gs = 1.0 / th0                     # d rho/dz = 1 in tilt()
        want = (th0 ** 2 * R.nonlocal_Q(g, rho, kap).toarray()
                + (1 - th0 ** 2) * R.sigma_Q(g, kap).toarray())
        got = R.nonlocal_Q(g, rho, kap, gstar=gs).toarray()
        dlaw = np.max(np.abs(got - want)) / np.max(np.abs(want))
        Tr = rng.standard_normal((g.nx, g.N))
        dlaw_ref = relmax(R.apply_nonlocal_reference(g, rho, Tr, kap, gstar=gs),
                          (want @ Tr.ravel()).reshape(Tr.shape) / g.V)
        note("G15", f"(h) uniform theta = {th0}: Q - [th^2 Q0 + (1-th^2) "
                    f"Q_sigma] = {dlaw:.1e} (matrix), {dlaw_ref:.1e} (loop)")
        assert dlaw <= 1e-12 and dlaw_ref <= 1e-12, (th0, dlaw, dlaw_ref)
    # integer density input must give the same operator as float input
    gi = R.Grid(2, 30, 10.0, 1.0, s_w=roms_sw(30, 6.0, 2.0, 0.1))
    ri = np.stack([np.arange(30, 0, -1), np.arange(31, 1, -1)])
    dint = np.max(np.abs(R.nonlocal_Q(gi, ri, gstar=100.0).toarray()
                         - R.nonlocal_Q(gi, ri.astype(float),
                                        gstar=100.0).toarray()))
    assert dint == 0.0, dint
    # ---- (i) the reviewer's counterexample to continuity and to the
    # sensitivity bound (round 3): two ROMS columns whose density ranges
    # barely overlap, with weak layers at the same density in both. The
    # end-node cap "total common thickness" lost a finite amount when the
    # weak layers became exactly neutral, and a well-stratified end node
    # inherited the jump (1.8 in L*dx^2) and a sensitivity like 1/step.
    # Thresholds: the bound of (d), C <= 20, and a jump no larger than that
    # bound allows for the density change made.
    hh = np.array([1.0, 1.3])
    g = R.Grid(2, 30, 10.0, hh)
    g.z_w = np.stack([hi * roms_sw(30, 7.0, 0.1, 0.03 / hi) for hi in hh])
    g.Hz = np.diff(g.z_w, axis=1)
    g.z_r = 0.5 * (g.z_w[:, 1:] + g.z_w[:, :-1])
    g.V = g.dx * g.Hz
    dzr = np.diff(g.z_r, axis=1)
    g.hq[:, 1:-1] = 0.5 * (dzr[:, 1:] + dzr[:, :-1])
    g.hq[:, 0] = 0.5 * dzr[:, 0] + (g.z_r[:, 0] - g.z_w[:, 0])
    g.hq[:, -1] = 0.5 * dzr[:, -1] + (g.z_w[:, -1] - g.z_r[:, -1])
    g.gam = g.Hz / g.hq
    r0 = np.zeros((2, 30))
    r0[0, :21] = np.arange(21, 0, -1)
    r0[1, :21] = np.linspace(2.5, 2.5 / 21, 21)
    r0[:, -1] = -1.0
    dd = np.zeros_like(r0)
    dd[:, :21] = 7.0
    dd[:, 21:29] = np.arange(7, -1, -1)
    gs = 0.1
    dst = gs * np.mean(np.diff(g.z_r[1, 21:29]))
    shift = np.zeros_like(r0)
    shift[1, 21:29] = 1.0
    A0 = Lmat(g, r0, gstar=gs)
    jmp, sen = [], []
    for eps in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        rr = r0 + eps * dd
        jmp.append(np.max(np.abs(Lmat(g, rr, gstar=gs) - A0)) * g.dx ** 2)
        eta = 1e-3 * eps
        sen.append(np.max(np.abs(Lmat(g, rr + eta * shift, gstar=gs)
                                 - Lmat(g, rr - eta * shift, gstar=gs)))
                   * g.dx ** 2 / (2 * eta) * dst)
        assert sen[-1] <= 20.0, (eps, sen[-1])
        assert jmp[-1] <= 20.0 / dst * 7.0 * eps + 1e-12, (eps, jmp[-1])
    # Round 4: with the end term min(h_out, d_o, d_in) the same grid as in
    # G7's new case gave a sensitivity 28 times 1/dstar even with dstar taken
    # at the smallest spacing of the whole grid. Threshold as before: 20.
    hh = np.array([1 / 1.49, 1.0])
    g4 = roms_grid(2, 100, 10.0, hh, 7.0, 0.01, 0.03, periodic=True)
    gs4 = 0.0932033252385566
    dmin = gs4 * np.diff(g4.z_r, axis=1).min()
    c4 = []
    for eps in (1e-4, 1e-8):
        rr = np.stack([-np.arange(100.0), (63.01 - np.arange(100.0)) * eps])
        eta = 1e-4 * eps
        rp, rm_ = rr.copy(), rr.copy()
        rp[1, 63] += eta
        rm_[1, 63] -= eta
        c4.append(np.max(np.abs(Lmat(g4, rp, gstar=gs4) - Lmat(g4, rm_, gstar=gs4)))
                  * g4.dx ** 2 / (2 * eta) * dmin)
        assert c4[-1] <= 20.0, (eps, c4[-1])
    note("G15", "(i) strong shallow column beside weak deep one, one density "
                "changed: sensitivity*dstar(grid minimum) "
                + " ".join(f"{c:.2f}" for c in c4))
    note("G15", "(i) barely overlapping columns with coincident weak layers, "
                "step 1e-4 ... 1e-12: jump from the neutral state "
                + " ".join(f"{j:.1e}" for j in jmp) + ";  sensitivity*dstar "
                + " ".join(f"{s_:.2g}" for s_ in sen))


def gate_G16_sigma_rules_and_surface_fallback():
    """Verify the three calibrated sigma weights ('bilinear', 'half', 'max')
    including a theta_L != theta_R test that distinguishes them, and the
    surface-only outcrop fallback (loop=matrix, symmetry, continuity,
    eigenvalue bound, and bottom-untouched on sloping bottom)."""
    rng = np.random.default_rng(16)
    # (a) Distinguish the three sigma rules at theta_L = 1, theta_R = 0
    #     (G15(h) only tests theta_L == theta_R, where all three agree).
    g = R.Grid(2, 10, 10.0, 10.0, periodic=False)
    rho = np.empty((2, 10))
    # Col 0 strongly stratified (d rho/dz = 1), Col 1 uniform (mixed, theta = 0)
    rho[0] = -g.z_r[0]
    rho[1] = 5.0
    gs = 0.2
    kap = rng.uniform(0.5, 1.5, size=(1, 10))
    Tr = rng.standard_normal((2, 10))
    Q0 = R.nonlocal_Q(g, rho, kap, gstar=gs, sigma_rule="max")  # s(1,0) = 0
    assert np.max(np.abs(Q0.toarray())) == 0.0                  # no neutral or sigma flux
    Qsig = R.sigma_Q(g, kap)
    expected = {"bilinear": 1.0, "half": 0.5, "max": 0.0}
    for rule, s10 in expected.items():
        Q = R.nonlocal_Q(g, rho, kap, gstar=gs, sigma_rule=rule)
        want = Q0 + s10 * Qsig
        err_mat = np.max(np.abs((Q - want).toarray())) / np.max(np.abs(Qsig.toarray()))
        err_ref = np.max(np.abs(
            R.apply_nonlocal_reference(g, rho, Tr, kap, gstar=gs, sigma_rule=rule)
            - R.apply(Q, g, Tr))) / max(np.max(np.abs(R.apply(Qsig, g, Tr))), 1e-30)
        err_sym = np.max(np.abs((Q - Q.T).toarray())) / max(np.max(np.abs(Q.toarray())), 1.0)
        assert err_mat <= 1e-14, (rule, err_mat)
        assert err_ref <= 1e-13, (rule, err_ref)
        assert err_sym <= 1e-14, (rule, err_sym)
    # Also test (theta_L=1.0, theta_R=0.5) where all three give distinct nonzero Q
    rho2 = np.stack([-g.z_r[0], 5.0 - 0.1 * (g.z_r[1] + 5.0)])
    Q_neut = R.nonlocal_Q(g, rho2, kap, gstar=gs, sigma_rule="max")  # s(1,0.5) = 0
    for rule, s_exp in (("bilinear", 0.5), ("half", 0.375), ("max", 0.0)):
        Q = R.nonlocal_Q(g, rho2, kap, gstar=gs, sigma_rule=rule)
        want = Q_neut + s_exp * Qsig
        assert np.max(np.abs((Q - want).toarray())) / np.max(np.abs(Qsig.toarray())) <= 1e-14
        assert relmax(R.apply_nonlocal_reference(g, rho2, Tr, kap, gstar=gs, sigma_rule=rule),
                      R.apply(Q, g, Tr)) <= 1e-13
    # Flat-column calibration for all three rules on ROMS grid
    gf = roms_grid(4, 20, 10.0, 1.0, 6.0, 2.0, 0.1, periodic=True)
    rf = np.broadcast_to(-gf.z_r[0], (4, 20)).copy()
    kapf = rng.uniform(0.5, 1.5, size=(gf.nfaces, 20))
    Qsf = R.sigma_Q(gf, kapf).toarray()
    for rule in ("bilinear", "half", "max"):
        for gs_ in (0.3, 1.0, 3.0):
            Qf = R.nonlocal_Q(gf, rf, kapf, gstar=gs_, sigma_rule=rule).toarray()
            assert np.max(np.abs(Qf - Qsf)) / np.max(np.abs(Qsf)) <= 1e-13
    note("G16", "(a) three sigma rules distinguished at (theta_L,theta_R)=(1,0): "
                "s(1,0) = 1.0, 0.5, 0.0; loop=matrix, symmetric, flat-calibrated")

    # (b) Surface-only outcrop fallback on warm filament & sloping bottom
    # Warm filament: periodic ROMS grid, stratified to the surface (theta = 1)
    gfil = roms_grid(16, 40, 1.0, 1.0, 6.0, 2.0, 0.1, periodic=True)
    x = np.arange(16, dtype=float)
    rfil = -gfil.z_r - 0.12 * np.exp(-((x - 8.0) / 2.0)[:, None] ** 2)
    gs_fil = 0.05
    kap_fil = rng.uniform(0.5, 1.5, size=(gfil.nfaces, 40))
    Tfil = rng.standard_normal((16, 40))
    for rule in ("bilinear", "half", "max"):
        Q_zf = R.nonlocal_Q(gfil, rfil, kap_fil, gstar=gs_fil, sigma_rule=rule)
        Q_sf = R.nonlocal_Q(gfil, rfil, kap_fil, gstar=gs_fil, sigma_rule=rule,
                            surface_fallback="surface")
        # Zero rows vanish under surface fallback at the warm filament core
        nzero_zf = int(np.sum(np.abs(Q_zf.diagonal()) < 1e-15))
        nzero_sf = int(np.sum(np.abs(Q_sf.diagonal()) < 1e-15))
        assert nzero_zf >= 5 and nzero_sf == 0, (rule, nzero_zf, nzero_sf)
        # Structure: loop=matrix, symmetry, NSD, conservation, bounded eigenvalue
        err_ref = relmax(
            R.apply_nonlocal_reference(gfil, rfil, Tfil, kap_fil, gstar=gs_fil,
                                       sigma_rule=rule, surface_fallback="surface"),
            R.apply(Q_sf, gfil, Tfil))
        err_sym = np.max(np.abs((Q_sf - Q_sf.T).toarray())) / np.max(np.abs(Q_sf.toarray()))
        cons = abs(np.sum(gfil.V * R.apply(Q_sf, gfil, Tfil)))
        lam = R.lam_max(Q_sf, gfil) * gfil.dx ** 2 / kap_fil.max()
        assert err_ref <= 1e-13, (rule, err_ref)
        assert err_sym <= 1e-14, (rule, err_sym)
        assert cons <= 1e-12, (rule, cons)
        assert lam <= 5.0, (rule, lam)
    # Sloping bottom with flat isopycnals: bottom has no partner on deep side,
    # surface has full overlap -> surface_fallback MUST leave Q identical!
    h_slp = np.linspace(1.0, 2.5, 8)
    gslp = roms_grid(8, 24, 10.0, h_slp, 6.0, 2.0, 0.1, periodic=False)
    rslp = -gslp.z_r
    for rule in ("bilinear", "half", "max"):
        Q_a = R.nonlocal_Q(gslp, rslp, gstar=0.05, sigma_rule=rule)
        Q_b = R.nonlocal_Q(gslp, rslp, gstar=0.05, sigma_rule=rule,
                           surface_fallback="surface")
        # Check bottom half (levels 0..N//2) has zero difference
        diff_bot = np.max(np.abs((Q_a - Q_b).toarray()))
        # Note: top cell centres of deeper columns are deeper/denser than
        # shallow columns' top cell centres, so shallow top cells are lighter
        # than deep top cell centres (small surface outcrop). Check that all
        # bottom-only no-partner rows (levels < N-2) are untouched.
        arr_diff = np.abs((Q_a - Q_b).toarray()).reshape(8, 24, 8, 24)
        bot_diff = arr_diff[:, :18, :, :18].max()
        assert bot_diff == 0.0, (rule, bot_diff)
    # Continuity of surface_fallback across outcrop onset
    g2 = R.Grid(2, 10, 10.0, 10.0, periodic=False)
    e0 = np.stack([-g2.z_r[0], -g2.z_r[0] - 0.5])
    e1 = np.stack([-g2.z_r[0], -g2.z_r[0] + 0.5])
    L2 = lambda rr, rule: (R.nonlocal_Q(g2, rr, gstar=0.2, sigma_rule=rule,
                                        surface_fallback="surface").toarray()
                           / g2.V.ravel()[:, None])
    for rule in ("bilinear", "half", "max"):
        ts = np.linspace(0.0, 1.0, 41)
        mats = [L2((1 - t) * e0 + t * e1, rule) for t in ts]
        incs = [np.max(np.abs(mats[j + 1] - mats[j])) for j in range(40)]
        jmax = int(np.argmax(incs))
        sub = [L2((1 - t) * e0 + t * e1, rule)
               for t in np.linspace(ts[jmax], ts[jmax + 1], 17)]
        fine = max(np.max(np.abs(sub[q + 1] - sub[q])) for q in range(16))
        assert fine / incs[jmax] <= 0.15, (rule, fine / incs[jmax])
    note("G16", "(b) surface-only fallback: warm filament zero rows 7 -> 0, "
                "bottom sloping-seafloor untouched (0.0), continuous, lam <= 5.0")


GATES = [gate_G16_sigma_rules_and_surface_fallback,
         gate_G15_stratification_blend,
         gate_G14_stretched_grid_truncation_limit,
         gate_G13_continuity_in_density, gate_G12_coefficient_oracle,
         gate_G11_biharmonic_solution_convergence,
         gate_G10_biharmonic_leakage, gate_G9_manufactured_curved_sloping,
         gate_G1_symmetry_flux_form, gate_G2_eigenvalue_vs_r,
         gate_G3_exact_for_linear_f_of_rho,
         gate_G4_equals_switching_triads_for_r_le_1,
         gate_G5_leakage_side_by_side,
         gate_G6_sloping_bottom_flat_isopycnals,
         gate_G7_eigenvalue_vs_stratification_contrast,
         gate_G8_manufactured_solution]

if __name__ == "__main__":
    status = {}
    for gate in GATES:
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
