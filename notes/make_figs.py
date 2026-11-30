"""Figures for the review note of the 2D nonlocal neutral-diffusion prototype.

Every figure is computed from ../proto2d/redi2d.py with the configurations
of ../proto2d/test_gates.py, so the numbers can be checked against the gate
log. Key numbers are also written to figs/manifest.txt.

Run:  OMP_NUM_THREADS=8 /home/kaushiks/anaconda3/bin/python make_figs.py [name ...]
"""
import os
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proto2d"))
import redi2d as R          # noqa: E402
import test_gates as G      # noqa: E402

FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
MAN = []

# Okabe-Ito, fixed by entity: the current design is always blue, the legacy
# or rejected choice always vermillion.
C_NL, C_CLIP, C_UNL, C_SIG, C_ALT = ("#0072B2", "#D55E00", "#009E73",
                                     "#7F7F7F", "#CC79A7")
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def man(fig, text):
    MAN.append(f"[{fig}] {text}")
    print(f"[{fig}] {text}", flush=True)


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name + ".pdf"))
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi=170)
    plt.close(fig)


def cells(ax, g, vals, cmap, norm, xscale=1.0, lw=0.0):
    """Draw each cell as a rectangle coloured by vals[i,k]."""
    pat = [Rectangle(((i * g.dx) * xscale, g.z_w[i, k]), g.dx * xscale,
                     g.Hz[i, k]) for i in range(g.nx) for k in range(g.N)]
    pc = PatchCollection(pat, cmap=cmap, norm=norm, linewidths=lw,
                         edgecolors="#BBBBBB")
    pc.set_array(np.asarray(vals).ravel())
    ax.add_collection(pc)
    ax.set_xlim(0, g.nx * g.dx * xscale)
    ax.set_ylim(-g.h.max(), 0)
    ax.grid(False)
    return pc


def xt(ax, vals):
    """Plain tick labels on a log x-axis."""
    ax.set_xticks(list(vals))
    ax.set_xticklabels([str(v) for v in vals])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def exchange(Q, g, kap=1.0):
    """Exchange of each cell with its left and right neighbour column, as a
    fraction of the level-Laplacian value kappa*Hz_face/dx. Rows of Q sum
    to zero, so the sum of a row's entries in the neighbour column is the
    net exchange coefficient with that column."""
    M = Q.toarray()
    out = np.full((2, g.nx, g.N), np.nan)
    for i in range(g.nx):
        for side, j in ((0, i - 1), (1, i + 1)):
            if not g.periodic and not 0 <= j < g.nx:
                continue
            j %= g.nx
            hf = 0.5 * (g.Hz[i] + g.Hz[j])
            blk = M[i * g.N:(i + 1) * g.N, j * g.N:(j + 1) * g.N]
            out[side, i] = blk.sum(axis=1) / (kap * hf / g.dx)
    return out


# ------------------------------------------------------------------ paths
def fig_paths():
    """Actual paths of the prototype on a sloping sigma grid."""
    nx, N, dx = 5, 12, 1.0
    g = R.Grid(nx, N, dx, 1.0 + 0.22 * np.arange(nx), s_w=G.stretch(N, 1.3))
    S = 0.33
    rho = -(g.z_r - S * (g.x[:, None] - g.x[2]))
    p = R.build_paths(g, rho, use_alpha=False)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, mode in zip(axs, ("nonlocal", "triad")):
        cells(ax, g, np.zeros((nx, N)), "Greys", Normalize(0, 1), lw=0.5)
        for c in np.arange(-3, 3, 0.2):                    # isopycnals
            xx = np.array([0, nx * dx])
            ax.plot(xx, -c + S * (xx - g.x[2]), color=C_SIG, lw=0.5, zorder=2)
        ax.plot(g.x[:, None] + 0 * g.z_r, g.z_r, ".", color="#555555",
                ms=2.5, zorder=3)
        A, B = 2, 3
        if mode == "nonlocal":
            sel = (p["a"] // N == A) & (p["b1"] // N == B)
            om = p["w"][sel]
            for a, b1, b2, c1, c2, w in zip(p["a"][sel], p["b1"][sel],
                                            p["b2"][sel], p["c1"][sel],
                                            p["c2"][sel], om):
                za = g.z_r[A, a % N]
                zb = c1 * g.z_r[B, b1 % N] + c2 * g.z_r[B, b2 % N]
                ax.plot([g.x[A], g.x[B]], [za, zb], color=C_NL,
                        lw=0.6 + 2.2 * w / om.max(), zorder=4)
                ax.plot(g.x[B], zb, "o", color=C_NL, ms=3.2, zorder=5)
            launched = set(p["a"][sel] % N)
            for k in range(N):
                if k not in launched:
                    ax.plot(g.x[A], g.z_r[A, k], "x", color="k", ms=5,
                            mew=1.2, zorder=6)
            ax.set_title("(a) nonlocal path")
            man("paths", f"column {A}->{B}: {len(launched)} of {N} launch "
                         f"cells have a partner; levels crossed (max) "
                         f"{np.max(np.abs(p['b1'][sel] % N - p['a'][sel] % N))}")
        else:
            for k in (2, 7):
                za = g.z_r[A, k]
                zt = za + S * dx                 # where the isopycnal lands
                ax.plot([g.x[A], g.x[B]], [za, zt], color=C_NL, lw=0.9,
                        ls=":", zorder=4)
                ax.plot(g.x[B], zt, "o", color=C_NL, mfc="w", ms=4.5, zorder=6)
                # the triad: along-sigma leg to the same level, then the
                # adjacent level pair (k, k+1) of the neighbour
                ax.plot([g.x[A], g.x[B]], [za, g.z_r[B, k]], color=C_CLIP,
                        lw=0.9, zorder=4)
                ax.plot([g.x[B], g.x[B]], [g.z_r[B, k], g.z_r[B, k + 1]],
                        color=C_CLIP, lw=3.0, zorder=5, solid_capstyle="butt")
                ax.annotate("", xy=(g.x[B] + 0.12, zt),
                            xytext=(g.x[B] + 0.12, g.z_r[B, k + 1]),
                            arrowprops=dict(arrowstyle="->", color=C_CLIP,
                                            lw=0.8, ls="--"), zorder=5)
            ax.set_title("(b) local triad")
        ax.set_xlabel("x / dx")
    axs[0].set_ylabel("z / H")
    save(fig, "fig_paths")


# ------------------------------------------------------------------ G2, G5
def fig_r_sweep():
    """Eigenvalue and leakage against the grid slope ratio r."""
    rs = np.array([k + f for k in range(12) for f in (0.25, 0.5, 0.75)])
    lam = {k: [] for k in ("nl", "unl", "clip")}
    for r in rs:
        g, rho, S = G.tilt(r, nx=8, N=64)
        lam["nl"].append(R.lam_max(R.nonlocal_Q(g, rho), g) * g.dx ** 2)
        lam["unl"].append(R.lam_max(R.triad_Q(g, rho), g) * g.dx ** 2)
        lam["clip"].append(R.lam_max(R.triad_Q(g, rho, alpha_max=2.0), g)
                           * g.dx ** 2)
    lk = {k: [] for k in ("nl", "unl", "clip")}
    for r in rs:
        g, rho, S = G.tilt(r, nx=6, N=128)
        T = np.tanh((rho - rho[g.nx // 2, g.N // 2]) / (8.0 / g.N))
        den = R.vnorm(g, R.apply(R.sigma_Q(g), g, T))
        for k, Q in (("nl", R.nonlocal_Q(g, rho)), ("unl", R.triad_Q(g, rho)),
                     ("clip", R.triad_Q(g, rho, alpha_max=2.0))):
            lk[k].append(R.vnorm(g, R.apply(Q, g, T)) / den)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.33))
    lab = {"nl": ("nonlocal", C_NL, "-"),
           "clip": ("triads, limiter r <= 2", C_CLIP, "-"),
           "unl": ("triads, no limiter", C_UNL, "--")}
    for k in ("unl", "clip", "nl"):
        axs[0].semilogy(rs, lam[k], lab[k][2], color=lab[k][1], label=lab[k][0])
        axs[1].semilogy(rs, lk[k], lab[k][2], color=lab[k][1], label=lab[k][0])
    axs[0].set_xlabel("grid slope ratio r = S dx/dz")
    axs[0].set_ylabel(r"$\lambda_{\max}\,dx^2/\kappa$")
    axs[0].set_title("(a) stiffness")
    axs[0].legend(loc="upper left")
    axs[1].set_xlabel("grid slope ratio r = S dx/dz")
    axs[1].set_ylabel(r"$\|LT\|/\|L_\sigma T\|$,  $T=f(\rho)$")
    axs[1].set_title("(b) diapycnal leakage")
    axs[1].set_ylim(3e-6, 3)
    save(fig, "fig_r_sweep")
    for r in (0.5, 2.5, 10.5):
        j = int(np.argmin(np.abs(rs - r)))
        man("r_sweep", f"r={rs[j]:.2f}: lam nonlocal {lam['nl'][j]:.3f}, "
                       f"unlimited {lam['unl'][j]:.1f}, clipped "
                       f"{lam['clip'][j]:.2f}; leakage nonlocal "
                       f"{lk['nl'][j]:.2e}, unlimited {lk['unl'][j]:.2e}, "
                       f"clipped {lk['clip'][j]:.2e}")
    man("r_sweep", f"nonlocal lam range over r in [0.25,12]: "
                   f"{min(lam['nl']):.2f}-{max(lam['nl']):.2f}")


# ------------------------------------------------------------------ G6
def fig_slope_map():
    """Sloping bottom, flat isopycnals, T = f(rho): where the tendency is."""
    g, rho = G.slope()
    T = np.tanh((g.z_r + 0.5) / (8.0 / 64.0))
    ops = (("along sigma", R.sigma_Q(g)),
           ("triads, limiter r <= 2", R.triad_Q(g, rho, alpha_max=2.0)),
           ("nonlocal", R.nonlocal_Q(g, rho)))
    den = R.vnorm(g, R.apply(ops[0][1], g, T))
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
    norm = LogNorm(1e-5, 1e-1)
    for ax, (name, Q) in zip(axs, ops):
        LT = R.apply(Q, g, T)
        pc = cells(ax, g, np.maximum(np.abs(LT) * g.dx ** 2, 1e-12),
                   "Blues", norm, xscale=1.0 / g.dx)
        for c in np.arange(-2.8, 0, 0.2):
            ax.plot([0, g.nx], [c, c], color="k", lw=0.25, alpha=0.5)
        lk = R.vnorm(g, LT) / den
        ax.set_title(f"{name}\nleakage {lk:.2g}")
        ax.set_xlabel("column")
        man("slope_map", f"{name}: leakage {lk:.3e}")
    axs[0].set_ylabel("z")
    cb = fig.colorbar(pc, ax=axs, shrink=0.85, pad=0.02)
    cb.set_label(r"$|LT|\,dx^2$  (exact answer: 0)")
    save(fig, "fig_slope_map")


# ------------------------------------------------------------------ G7
def fig_weight_contrast():
    """Why the sublayer thickness is a harmonic mean on merged nodes."""
    cs = (1, 3, 10, 30, 100)
    lam = {w: [] for w in ("launch", "harmonic", "merged")}
    for c in cs:
        g, rho = G.front(c, N=128 if c <= 30 else 512)
        for w in lam:
            lam[w].append(R.lam_max(R.nonlocal_Q(g, rho, weight=w), g)
                          * g.dx ** 2)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.loglog(cs, lam["launch"], "s-", color=C_CLIP,
              label="launch-cell volume (rejected)")
    ax.loglog(cs, lam["harmonic"], "^--", color=C_UNL,
              label="harmonic, launch class (rejected by G9)")
    ax.loglog(cs, lam["merged"], "o-", color=C_NL,
              label="harmonic on merged nodes (current)")
    ax.set_yticks([4, 8, 16, 32])
    ax.set_yticklabels(["4", "8", "16", "32"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("stratification contrast between columns")
    ax.set_ylabel(r"$\lambda_{\max}\,dx^2/\kappa$")
    ax.legend(loc="upper left")
    save(fig, "fig_weight_contrast")
    for w in lam:
        man("weight_contrast", f"{w}: " + " ".join(f"{v:.2f}" for v in lam[w]))


# ------------------------------------------------------------------ G8, G9
def fig_convergence():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    Ns = np.array([64, 128, 256])
    for r, mk in ((0.5, "o"), (2.5, "s"), (10.5, "^")):
        errs = []
        for nx, N in ((16, 64), (32, 128), (64, 256)):
            g, rho, S = G.tilt(r, nx=nx, N=N, aspect=4.0)
            kx, kz = 2 * np.pi / (nx * g.dx), 2 * np.pi
            T = np.sin(kx * g.x[:, None] + kz * g.z_r)
            exact = -(kx + S * kz) ** 2 / (1 + S * S) * T
            LT = R.apply(R.nonlocal_Q(g, rho), g, T)
            band = (np.abs(g.z_r + 0.5) <= 0.15)
            band[0, :] = band[-1, :] = False
            errs.append(np.max(np.abs(LT - exact)[band])
                        / np.max(np.abs(exact)[band]))
        axs[0].loglog(Ns, errs, mk + "-", color=C_NL, label=f"r = {r}")
        man("convergence", f"planar r={r}: " + " ".join(f"{e:.3e}" for e in errs)
            + f" order {np.log2(errs[1] / errs[2]):.2f}")
    axs[0].loglog(Ns, 0.02 * (64.0 / Ns) ** 2, ":", color="k", lw=1,
                  label="slope 2")
    xt(axs[0], (64, 128, 256))
    axs[0].set_title("(a) planar isopycnals, uniform grid")
    axs[0].set_xlabel("N (levels)")
    axs[0].set_ylabel("relative error of $LT$ (max norm)")
    axs[0].legend()
    tw = 2 * np.pi

    def rho_fn(x, z):
        zeta = z - 0.1 * np.sin(tw * x + 0.5)
        return -zeta - 0.4 * np.cos(tw * x) * np.sin(tw * zeta) / tw

    def T_fn(x, z):
        return np.sin(tw * x + tw * z) + 0.5 * np.cos(1.5 * tw * z)

    Ns = np.array([64, 128, 256, 512])
    sty = {"launch": ("s-", C_CLIP, "launch-cell volume (rejected)"),
           "harmonic": ("^--", C_UNL, "harmonic, launch class (rejected)"),
           "merged": ("o-", C_NL, "merged nodes (current)")}
    for weight in ("launch", "harmonic", "merged"):
        emax = []
        for nx, N in ((16, 64), (32, 128), (64, 256), (128, 512)):
            dx = 1.0 / nx
            xc = (np.arange(nx) + 0.5) * dx
            g = R.Grid(nx, N, dx, 1.0 + 0.25 * np.sin(tw * xc),
                       s_w=G.stretch(N, p=1.3))
            X = np.broadcast_to(g.x[:, None], g.z_r.shape)
            rho, T = rho_fn(X, g.z_r), T_fn(X, g.z_r)
            exact = G._exact_redi(rho_fn, T_fn, X, g.z_r)
            LT = R.apply(R.nonlocal_Q(g, rho, weight=weight), g, T)
            band = ((g.z_r >= -0.45) & (g.z_r <= -0.25)
                    & (X >= 0.25) & (X <= 0.75))
            emax.append(np.max(np.abs((LT - exact)[band]))
                        / np.max(np.abs(exact[band])))
        axs[1].loglog(Ns, emax, sty[weight][0], color=sty[weight][1],
                      label=sty[weight][2])
        man("convergence", f"curved {weight}: " + " ".join(f"{e:.2e}" for e in emax)
            + f" order {np.log2(emax[-2] / emax[-1]):.2f}")
    axs[1].loglog(Ns, 0.03 * (64.0 / Ns) ** 2, ":", color="k", lw=1)
    xt(axs[1], (64, 128, 256, 512))
    axs[1].set_title("(b) curved isopycnals, sloping bottom,\nstretched grid")
    axs[1].set_xlabel("N (levels)")
    axs[1].set_ylim(2e-4, 0.12)
    axs[1].legend(loc="lower left", fontsize=7)
    save(fig, "fig_convergence")


# ------------------------------------------------------------------ G14
def fig_node_crossing():
    """First-order truncation where the landing point falls on a node."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    col = {60: "#9ECAE1", 120: "#4292C6", 240: "#08519C"}
    for N in (60, 120, 240):
        s_w = G.roms_sw(N, 6.0, 2.0, 0.1)
        g0 = R.Grid(2, N, 1.0, 1.0, s_w=s_w)
        k0, nx = N // 2, 11
        dx = g0.Hz[0, k0]
        g = R.Grid(nx, N, dx, 1.0, s_w=s_w)
        X = np.broadcast_to(g.x[:, None], g.z_r.shape)
        err = (R.apply(R.nonlocal_Q(g, -g.z_r + X), g, g.z_r ** 2)
               - 1.0)[nx // 2]
        r_loc = dx / g.Hz[0]
        kk = np.arange(N)
        sel = (kk >= N // 8) & (kk <= N - N // 8) & (r_loc <= 3.3)
        axs[0].semilogy(r_loc[sel], np.abs(err[sel]), "-", color=col[N],
                        lw=1.2, label=f"N = {N}")
        man("node_crossing", f"N={N}: error at r=1 level {abs(err[k0]):.3e}, "
                             f"N*error {N * abs(err[k0]):.2f}")
    axs[0].set_xlabel("local grid slope ratio  r = S dx / Hz")
    axs[0].set_ylabel("|error of $LT$|  (exact $LT$ = 1)")
    axs[0].set_title("(a) error against local r, one column")
    axs[0].legend()
    Ns = np.array([30, 60, 100, 200, 400])
    at = []
    for N in Ns:
        s_w = G.roms_sw(N, 6.0, 2.0, 0.1)
        g0 = R.Grid(2, N, 1.0, 1.0, s_w=s_w)
        k0, nx = N // 2, 11
        g = R.Grid(nx, N, g0.Hz[0, k0], 1.0, s_w=s_w)
        X = np.broadcast_to(g.x[:, None], g.z_r.shape)
        err = (R.apply(R.nonlocal_Q(g, -g.z_r + X), g, g.z_r ** 2)
               - 1.0)[nx // 2]
        at.append(abs(err[k0]))
    axs[1].loglog(Ns, at, "o-", color=C_NL, label="at the r = 1 level")
    axs[1].loglog(Ns, 2.34 / Ns, ":", color="k", lw=1,
                  label=r"$z_{ss}/(2 z_s N) = 2.34/N$")
    axs[1].set_xlabel("N (levels)")
    xt(axs[1], (30, 60, 100, 200, 400))
    axs[1].set_title("(b) first order at the crossing level")
    axs[1].legend()
    save(fig, "fig_node_crossing")
    man("node_crossing", "error at crossing vs N: "
        + " ".join(f"{N}:{e:.3e}" for N, e in zip(Ns, at)))


# ------------------------------------------------------------------ G11
def fig_biharmonic():
    """Composite truncation does not converge; solutions do."""
    tw = 2 * np.pi
    rho_fn, T_fn, L1_fn, L2_fn = G._sym_oracle(False)
    nxs = (16, 32, 64, 128)
    res = {}
    for tB in (1e-5, 1e-3):
        e2, tr, e1 = [], [], []
        for nx in nxs:
            N, dx = 4 * nx, 1.0 / nx
            xc = (np.arange(nx) + 0.5) * dx
            g = R.Grid(nx, N, dx, 1.0 + 0.25 * np.sin(tw * xc),
                       periodic=True, s_w=G.stretch(N, p=1.3))
            X = np.broadcast_to(g.x[:, None], g.z_r.shape)
            Z = g.z_r
            T, L1, L2 = T_fn(X, Z), L1_fn(X, Z), L2_fn(X, Z)
            Q = R.nonlocal_Q(g, rho_fn(X, Z))
            v = g.V.ravel()
            A = (sp.diags(v) + tB * (Q @ sp.diags(1.0 / v) @ Q)).tocsc()
            lu, b = spla.splu(A), v * (T + tB * L2).ravel()
            u = lu.solve(b)
            for _ in range(2):
                u += lu.solve(b - A @ u)
            u = u.reshape(T.shape)
            LT = R.apply(Q, g, T)
            e2.append(R.vnorm(g, u - T) / R.vnorm(g, T))
            tr.append(np.max(np.abs(R.apply(Q, g, LT) - L2)) / np.max(np.abs(L2)))
            e1.append(R.vnorm(g, LT - L1) / R.vnorm(g, L1))
        res[tB] = (e2, tr, e1)
        man("biharmonic", f"tB={tB:.0e}: composite truncation (max) "
            + " ".join(f"{t:.2e}" for t in tr) + "; solution L2 error "
            + " ".join(f"{t:.2e}" for t in e2)
            + f" order {np.log2(e2[-2] / e2[-1]):.2f}; first-pass L2 "
            + " ".join(f"{t:.2e}" for t in e1))
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    n = np.array(nxs)
    ax.loglog(n, res[1e-5][1], "s-", color=C_CLIP,
              label=r"pointwise error of $-L(LT)$")
    ax.loglog(n, res[1e-5][2], "^--", color=C_UNL,
              label=r"error of $LT$ (first pass), $L_2$")
    ax.loglog(n, res[1e-3][0], "o-", color=C_NL,
              label=r"solution error, $t_B=10^{-3}$")
    ax.loglog(n, res[1e-5][0], "o--", color=C_NL, mfc="w",
              label=r"solution error, $t_B=10^{-5}$")
    ax.loglog(n, 3e-3 * (16.0 / n) ** 2, ":", color="k", lw=1, label="slope 2")
    xt(ax, (16, 32, 64, 128))
    ax.set_xlabel("columns nx  (N = 4 nx)")
    ax.set_ylabel("relative error")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig_biharmonic")


# ------------------------------------------------------------------ G13
def fig_continuity():
    """A matrix entry as one density passes through a tie / leaves the range."""
    g4 = R.Grid(2, 4, 10.0, 4.0)
    g3 = R.Grid(2, 3, 10.0, 3.0)
    kvar = np.array([[1.0, 1.0, 10.0, 1.0]])
    cases = (
        ("(a) two node densities cross\n(tenfold $\\kappa$ contrast)", g4,
         lambda e: np.array([[6.0, 4.0, 2.0, 0.0], [7.0, 5.0, 4.0 + e, -1.0]]),
         kvar, dict(kappa_rule="launch"), r"$\kappa$ at launch level (rejected)"),
        ("(b) the common density range\nshrinks to nothing", g3,
         lambda e: np.array([[3.0, 2.0, 1.0], [5.0, 4.0, 3.0 + e]]),
         None, dict(ends="half"), "half-cell end term (rejected)"),
    )
    es = np.r_[-0.3:0.3001:0.005]
    es = es[np.abs(es) > 1e-9]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, (title, g, mk, kap, bad, badlab) in zip(axs, cases):
        def Lm(e, **kw):
            return (R.nonlocal_Q(g, mk(e), kap, **kw).toarray()
                    / g.V.ravel()[:, None]) * g.dx ** 2
        d = np.abs(Lm(1e-7, **bad) - Lm(-1e-7, **bad))
        ij = np.unravel_index(np.argmax(d), d.shape)
        yb = np.array([Lm(e, **bad)[ij] for e in es])
        yg = np.array([Lm(e)[ij] for e in es])
        for y, c, lab in ((yb, C_CLIP, badlab), (yg, C_NL, "current rule")):
            for part in (es < 0, es > 0):
                ax.plot(es[part], y[part], "-", color=c,
                        label=lab if part is not None and part[0] else None)
        jb = np.max(d)
        jg = np.max(np.abs(Lm(1e-7) - Lm(-1e-7)))
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_title(title)
        ax.set_xlabel("density offset of one node")
        ax.legend(loc="lower left" if kap is not None else "lower right")
        man("continuity", f"{title.splitlines()[0]}: jump rejected {jb:.3f}, "
                          f"current {jg:.1e}; entry {ij}")
    axs[0].set_ylabel(r"one entry of $L\,dx^2$")
    save(fig, "fig_continuity")


# ------------------------------------------------------------------ G15 (d)
def fig_weak_sensitivity():
    dstar = 0.05
    eps_l = (0.2, 0.05, 0.02, 1e-3, 1e-5)
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    for one, ls, tag in ((False, "-", "weak layer in all columns"),
                         (True, "--", "weak layer in one column")):
        sb, sn = [], []
        for eps in eps_l:
            g, rho, nodes = G._weak_layer_case(eps, "surface", one)
            gs = dstar / np.mean(np.diff(g.z_r[1, nodes]))
            eta = 1e-3 * eps

            def sens(**kw):
                rp, rm_ = rho.copy(), rho.copy()
                rp[1, nodes] -= eta
                rm_[1, nodes] += eta
                Lp = R.nonlocal_Q(g, rp, **kw).toarray() / g.V.ravel()[:, None]
                Lm = R.nonlocal_Q(g, rm_, **kw).toarray() / g.V.ravel()[:, None]
                return np.max(np.abs(Lp - Lm)) * g.dx ** 2 / (2 * eta)

            sb.append(sens(gstar=gs) * dstar)
            sn.append(sens() * dstar)
        ax.loglog(eps_l, sn, "s" + ls, color=C_CLIP,
                  label="no blend, " + tag, mfc="w" if one else C_CLIP)
        ax.loglog(eps_l, sb, "o" + ls, color=C_NL,
                  label="blend, " + tag, mfc="w" if one else C_NL)
        man("weak_sensitivity", f"surface, one_column={one}: blended "
            + " ".join(f"{v:.2f}" for v in sb) + "; unblended "
            + " ".join(f"{v:.3g}" for v in sn))
    ax.axvline(dstar, color="k", lw=0.5, ls=":")
    ax.text(dstar * 1.15, 2e3, "blend\nstarts", fontsize=7, va="top")
    ax.set_xlabel("density step in the weak layer / interior step")
    ax.set_ylabel(r"sensitivity of $L$ to $\rho$")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=1)
    ax.invert_xaxis()
    save(fig, "fig_weak_sensitivity")


# ------------------------------------------------------------------ Q1
def _mixed_layer_case():
    """Surface mixed layer of varying depth over tilted stratification."""
    nx, N = 24, 40
    g = G.roms_grid(nx, N, 0.05, 1.0 + 0.3 * np.arange(nx) / (nx - 1.0),
                    6.0, 2.0, 0.1)
    xs = g.x / (nx * g.dx)
    hml = 0.13 + 0.07 * np.sin(2 * np.pi * xs)
    S = 0.25
    zc = g.z_r - S * (g.x[:, None] - g.x.mean())       # tilted coordinate
    eps = 0.01
    base = hml[:, None]
    rho = np.where(g.z_r < -base, -zc,
                   -(-base - S * (g.x[:, None] - g.x.mean()))
                   - eps * (g.z_r + base))
    return g, rho, hml


SIGMA_RULES = (
    ("built", r"$1-\theta_L\theta_R$ (built)", lambda a, b: 1 - a * b),
    ("half", r"$1-\frac{1}{2}(\theta_L^2+\theta_R^2)$", lambda a, b: 1 - 0.5 * (a * a + b * b)),
    ("max", r"$1-\max(\theta_L,\theta_R)^2$", lambda a, b: 1 - np.maximum(a, b) ** 2),
)


def fig_blend_rules():
    """Decision 1: the along-sigma weight at a stratified/mixed face. Three
    rules that all give the level Laplacian for identical flat columns
    (s(t,t) = 1 - t^2) and differ in s(1,0) = 1, 1/2, 0."""
    g, rho, hml = _mixed_layer_case()
    gs = 0.3
    rm, th = R.stratification(g, rho, gs)
    kap = np.ones((g.nfaces, g.N))
    facA = np.stack([1.0 - th[f] * th[f + 1] for f in range(g.nfaces)])
    Qn = R.nonlocal_Q(g, rho, gstar=gs) - R.sigma_Q(g, kap * facA)   # neutral part
    T = rm
    strat = th == 1.0
    beside = np.zeros_like(strat)
    beside[:-1] |= strat[:-1] & (th[1:] < 1)
    beside[1:] |= strat[1:] & (th[:-1] < 1)
    allnb = strat.copy()
    allnb[:-1] &= strat[1:]
    allnb[1:] &= strat[:-1]
    drho = np.zeros_like(rm)
    drho[:-1] = np.maximum(drho[:-1], np.where(th[1:] < 1, np.abs(rm[1:] - rm[:-1]), 0))
    drho[1:] = np.maximum(drho[1:], np.where(th[:-1] < 1, np.abs(rm[1:] - rm[:-1]), 0))
    out = {}
    ops = [("sigma", "along sigma", R.sigma_Q(g))]
    for key, lab, sfun in SIGMA_RULES:
        fac = np.stack([sfun(th[f], th[f + 1]) for f in range(g.nfaces)])
        ops.append((key, lab, Qn + R.sigma_Q(g, kap * fac)))
    sig_b = None
    for key, lab, Q in ops:
        LT = R.apply(Q, g, T) * g.dx ** 2
        L2 = R.apply(Q, g, LT) * g.dx ** 2
        ex = np.nanmin(exchange(Q, g), axis=0)
        out[key] = (LT, ex)
        vb = np.sqrt(np.mean(LT[beside] ** 2))
        if key == "sigma":
            sig_b = vb
        clean = allnb & (np.abs(LT) < 1e-12)
        man("blend_rules", f"{key}: lam*dx^2 {R.lam_max(Q, g) * g.dx ** 2:.2f}; "
            f"rms |L rho| dx^2 over all {strat.sum()} theta=1 cells "
            f"{np.sqrt(np.mean(LT[strat] ** 2)):.3e}; over the {beside.sum()} "
            f"theta=1 cells beside a weak one {vb:.3e} ({vb / sig_b:.0%} of "
            f"along-sigma there); median |L rho| dx^2 / density difference "
            f"across the shared face {np.median(np.abs(LT[beside]) / drho[beside]):.2f}; "
            f"cells whose weaker face has < 10% of nominal exchange "
            f"{(ex < 0.1).sum()} of {ex.size}; zero rows "
            f"{int(np.sum(Q.diagonal() == 0))}; second pass: theta=1 cells with "
            f"theta=1 level neighbours and zero first pass that have "
            f"|L(L rho)| dx^4 > 1e-9: {(clean & (np.abs(L2) > 1e-9)).sum()} of "
            f"{clean.sum()}, largest {np.abs(L2[clean]).max() if clean.any() else 0.0:.2e}")
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.1), sharex=True, sharey=True,
                            constrained_layout=True)
    xs_ = 1.0 / g.dx
    pc0 = cells(axs[0, 0], g, th, "Greys_r", Normalize(0, 1), xscale=xs_)
    axs[0, 0].contour(np.broadcast_to(g.x[:, None] * xs_, g.z_r.shape),
                      g.z_r, rho, levels=np.arange(-0.6, 0.6, 0.04),
                      colors=C_NL, linewidths=0.4)
    axs[0, 0].set_title(r"(a) $\theta$ and isopycnals")
    fig.colorbar(pc0, ax=axs[0, 0], shrink=0.75, pad=0.02, location="bottom")
    norm = LogNorm(1e-5, 1e-1)
    v = np.where(strat, np.maximum(np.abs(out["sigma"][0]), 1e-12), np.nan)
    cells(axs[1, 0], g, np.ma.masked_invalid(v), "Oranges", norm, xscale=xs_)
    axs[1, 0].set_title("(e) leak, along sigma")
    for j, (key, lab, _) in enumerate(SIGMA_RULES):
        v = np.where(strat, np.maximum(np.abs(out[key][0]), 1e-12), np.nan)
        pc1 = cells(axs[0, j + 1], g, np.ma.masked_invalid(v), "Oranges", norm,
                    xscale=xs_)
        axs[0, j + 1].set_title(f"({'bcd'[j]}) leak, " + lab, fontsize=8)
        pc2 = cells(axs[1, j + 1], g, out[key][1], "Blues", Normalize(0, 1.2),
                    xscale=xs_)
        axs[1, j + 1].set_title(f"({'fgh'[j]}) exchange", fontsize=8)
    fig.colorbar(pc1, ax=axs[0, 1:], shrink=0.8, pad=0.02,
                 label=r"$|L\rho|\,dx^2$ where $\theta=1$")
    fig.colorbar(pc2, ax=axs[1, 1:], shrink=0.8, pad=0.02,
                 label="fraction of level Laplacian")
    for ax in axs.ravel():
        ax.plot(g.x * xs_, -hml, color="k", lw=0.9, ls="--")
        ax.set_ylim(-0.45, 0)
    for ax in axs[1]:
        ax.set_xlabel("column")
    for ax in axs[:, 0]:
        ax.set_ylabel("z")
    save(fig, "fig_blend_rules")


# ------------------------------------------------------------------ premise
def fig_null_mode():
    """A 2dx pattern along sigma that is constant on isopycnals: what each
    operator does to it (second pass, interior rows)."""
    rs = np.r_[1.0:12.01:0.125]
    res = {"nl": [], "clip": []}
    for r in rs:
        g, rho, S = G.tilt(r, nx=8, N=80)
        ii = np.arange(g.nx)[:, None]
        kk = np.arange(g.N)[None, :]
        T = np.cos(np.pi * ii - np.pi * kk / r)
        inner = np.zeros(T.shape, bool)
        inner[2:-2, 25:55] = True

        def nrm(Q):
            X = R.apply(Q, g, R.apply(Q, g, T))
            return np.sqrt(np.sum((g.V * X * X)[inner]))

        den = nrm(R.sigma_Q(g))
        res["nl"].append(max(nrm(R.nonlocal_Q(g, rho)) / den, 1e-17))
        res["clip"].append(max(nrm(R.triad_Q(g, rho, alpha_max=2.0)) / den, 1e-17))
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6),
                            gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.25]))
    g, rho, S = G.tilt(4.0, nx=8, N=32)
    ii = np.arange(g.nx)[:, None]
    kk = np.arange(g.N)[None, :]
    pc = cells(axs[0], g, np.cos(np.pi * ii - np.pi * kk / 4.0), "RdBu_r",
               Normalize(-1, 1), xscale=1.0 / g.dx)
    for c in np.arange(-1.5, 0.5, 0.125):
        axs[0].plot([0, g.nx], [c, c + S * g.nx * g.dx], color="k", lw=0.4)
    axs[0].set_ylim(-1, 0)
    axs[0].set_xlabel("column")
    axs[0].set_ylabel("z / H")
    axs[0].set_title("(a) the mode at r = 4, with isopycnals")
    axs[1].semilogy(rs, res["clip"], "-", color=C_CLIP, label="triads, limiter r <= 2")
    axs[1].semilogy(rs, res["nl"], "-", color=C_NL, label="nonlocal")
    axs[1].set_ylim(1e-12, 5)
    axs[1].set_xlabel("grid slope ratio r")
    axs[1].set_ylabel(r"$\|L(LT)\|/\|L_\sigma(L_\sigma T)\|$")
    axs[1].set_title("(b) biharmonic damping of the mode")
    axs[1].legend(loc="center right")
    save(fig, "fig_null_mode")
    for r in (1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 10.5):
        j = int(np.argmin(np.abs(rs - r)))
        man("null_mode", f"r={rs[j]:.2f}: nonlocal {res['nl'][j]:.2e}, clipped "
                         f"triads {res['clip'][j]:.2e}")


# ------------------------------------------------------------------ Q2
def fig_outcrop():
    """Decision 2: stratified cells with no neutral partner."""
    nx, N = 12, 40
    g = R.Grid(nx, N, 0.08, 1.0)
    S = 0.9
    rho = -(g.z_r - S * (g.x[:, None] - g.x.mean()))
    Q = R.nonlocal_Q(g, rho)
    ex = exchange(Q, g)
    nopart = np.zeros((2, nx, N), bool)
    for i in range(nx):
        for side, j in ((0, i - 1), (1, i + 1)):
            if 0 <= j < nx:
                nopart[side, i] = (rho[i] > rho[j, 0]) | (rho[i] < rho[j, -1])
    interior = np.zeros((nx, N), bool)
    interior[1:-1] = True
    n_no = (nopart.any(axis=0) & interior).sum()
    n_zero = ((np.nan_to_num(ex, nan=1.0) < 1e-12).any(axis=0) & interior).sum()
    zero = np.nan_to_num(ex, nan=0.0) < 1e-12
    man("outcrop", f"cells with zero exchange on every face they have: "
                   f"{zero.all(axis=0).sum()} of {nx * N} (all in the two wall "
                   f"columns: {zero.all(axis=0)[[0, -1]].sum()})")
    man("outcrop", f"exchange fraction in connected cells: "
                   f"{np.nanmedian(ex[ex > 1e-12]):.3f}; alpha = "
                   f"{1 / (1 + S * S):.3f}")
    man("outcrop", f"planar isopycnals, r = S dx/dz = {S * g.dx * N:.2f}: "
                   f"{n_no} of {interior.sum()} interior-column cells launch no "
                   f"path across one face; {n_zero} have exactly zero exchange "
                   f"across one face")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    xs_ = 1.0 / g.dx
    for ax, side, ttl in ((axs[0], 0, "(a) with the left neighbour"),
                          (axs[1], 1, "(b) with the right neighbour")):
        pc = cells(ax, g, np.ma.masked_invalid(ex[side]), "Blues",
                   Normalize(0, 1.2), xscale=xs_, lw=0.2)
        for c in np.arange(-1.5, 1.5, 0.1):
            xx = np.array([0, nx * g.dx])
            ax.plot(xx * xs_, -c + S * (xx - g.x.mean()), color="k", lw=0.3,
                    alpha=0.6)
        zz = np.nan_to_num(ex[side], nan=1.0) < 1e-12
        ii, kk = np.nonzero(zz)
        ax.plot((g.x[ii]) * xs_, g.z_r[ii, kk], "x", color=C_CLIP, ms=3.5,
                mew=0.9)
        ax.set_title(ttl)
        ax.set_xlabel("column")
    axs[0].set_ylabel("z / H")
    fig.colorbar(pc, ax=axs, shrink=0.85, pad=0.02,
                 label="fraction of level-Laplacian exchange")
    save(fig, "fig_outcrop")


# ------------------------------------------------------------------ end term
def fig_end_term():
    """What the receiving cap does: eigenvalue, and what it costs."""
    hh = np.array([1 / 1.49, 1.0])
    g = G.roms_grid(2, 100, 10.0, hh, 7.0, 0.01, 0.03, periodic=True)
    rho = np.stack([-np.arange(100.0), (62 - np.arange(100.0)) * 1e-4])
    lam = {e: R.lam_max(R.nonlocal_Q(g, rho, ends=e), g) * g.dx ** 2
           for e in ("half", "nocap", "overlap")}
    man("end_term", "round-4 case (strong shallow beside weak deep, N=100): "
        + ", ".join(f"ends={e}: lam*dx^2 {v:.3f}" for e, v in lam.items()))
    man("end_term", f"shallow bottom half-cell {g.z_r[0, 0] - g.z_w[0, 0]:.5f}, "
                    f"receiving cell Hz[1,62] {g.Hz[1, 62]:.6f}, ratio "
                    f"{(g.z_r[0, 0] - g.z_w[0, 0]) / g.Hz[1, 62]:.1f}")
    Ns, keep = (30, 60, 100, 200), []
    for N in Ns:
        gg = G.roms_grid(2, N, 10.0, [1 / 1.49, 1.0], 7.0, 0.01, 0.03)
        rr = -gg.z_r + np.array([0.0, 0.5])[:, None]
        e1 = exchange(R.nonlocal_Q(gg, rr), gg)
        e0 = exchange(R.nonlocal_Q(gg, rr, ends="nocap"), gg)
        keep.append((e1[1, 0, 0], e0[1, 0, 0], e1[0, 1, 0], e0[0, 1, 0]))
        man("end_term", f"N={N}: bottom cell exchange (fraction of level "
                        f"Laplacian), shallow column: capped {e1[1, 0, 0]:.3f} "
                        f"uncapped {e0[1, 0, 0]:.3f}; deep column: capped "
                        f"{e1[0, 1, 0]:.3f} uncapped {e0[0, 1, 0]:.3f}")
    keep = np.array(keep)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(wspace=0.35))
    names = ["half-cell\n(v1)", "no receiving\ncap (v3)", "four-term\nmin (v4)"]
    vals = [lam["half"], lam["nocap"], lam["overlap"]]
    b = axs[0].bar(names, vals, color=[C_SIG, C_CLIP, C_NL], width=0.55)
    axs[0].set_yscale("log")
    axs[0].axhline(4, color="k", lw=0.6, ls=":")
    for rect, v in zip(b, vals):
        axs[0].text(rect.get_x() + rect.get_width() / 2, v * 1.12, f"{v:.1f}",
                    ha="center", fontsize=8)
    axs[0].set_ylim(1, 120)
    axs[0].set_ylabel(r"$\lambda_{\max}\,dx^2/\kappa$")
    axs[0].set_title("(a) stiffness, strong shallow\nbeside weak deep column")
    axs[1].plot(Ns, keep[:, 1], "s--", color=C_CLIP, label="no receiving cap")
    axs[1].plot(Ns, keep[:, 0], "o-", color=C_NL, label="four-term min (current)")
    axs[1].set_xscale("log")
    axs[1].minorticks_off()
    axs[1].set_xticks(Ns)
    axs[1].set_xticklabels([str(n) for n in Ns])
    axs[1].set_ylim(0, None)
    axs[1].set_xlabel("N (levels)")
    axs[1].set_ylabel("bottom-cell exchange / level Laplacian")
    axs[1].set_title("(b) cost of the cap, bottom cell\n(sloping ROMS grid)")
    axs[1].legend()
    save(fig, "fig_end_term")


ALL = {"paths": fig_paths, "r_sweep": fig_r_sweep, "slope_map": fig_slope_map,
       "weight_contrast": fig_weight_contrast, "convergence": fig_convergence,
       "node_crossing": fig_node_crossing, "biharmonic": fig_biharmonic,
       "continuity": fig_continuity, "weak_sensitivity": fig_weak_sensitivity,
       "blend_rules": fig_blend_rules, "null_mode": fig_null_mode,
       "outcrop": fig_outcrop,
       "end_term": fig_end_term}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for nm in names:
        ALL[nm]()
    mname = "manifest.txt" if not sys.argv[1:] else "manifest_partial.txt"
    with open(os.path.join(FIGS, mname), "w") as fh:
        fh.write("\n".join(MAN) + "\n")
