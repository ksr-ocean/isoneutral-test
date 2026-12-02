"""Generate figures for roms/CODE_WALKTHROUGH.md (geometry + 10-day ROMS eddy twins).

Produces 4 crisp PNG figures in roms/figs/:
  fig1_cgrid_vs_nonlocal.png     : C-grid local triads vs nonlocal neutral stencil + Manhattan halo
  fig2_eddy_geometry_and_flow.png: Shelf-slope bathymetry, s-levels/p_iso section, Day-10 vorticity
  fig3_eddy_slope_leakage.png    : Day-10 cross-slope diapycnal leakage (up3 vs legacy_iso vs nl_half_sf)
  fig4_eddy_diagnostics_cost.png : Time series (p_iso leak, T_ovr, rho_hp) + O(N) & ROMS cost
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
EDDY_DIR = os.environ.get(
    "EDDY_TWIN_DIR",
    "/home/kaushiks/new/0528/ucla-roms/Work/REDI_NONLOCAL/eddy_twin",
)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.4,
    "figure.dpi": 180,
})


def sigma0_jm95(T, S):
    sqrtS = np.sqrt(np.maximum(0.0, S))
    return (
        (999.842594 - 1000.0)
        + T * (6.793952e-2 + T * (-9.095290e-3 + T * (1.001685e-4 + T * (-1.120083e-6 + T * 6.536332e-9))))
        + S * (
            0.824493 + T * (-4.08990e-3 + T * (7.64380e-5 + T * (-8.24670e-7 + T * 5.38750e-9)))
            + sqrtS * (-5.72466e-3 + T * (1.02270e-4 + T * -1.65460e-6))
            + S * 4.8314e-4
        )
    )


def roms_sc_cs(N, theta_s=6.0, theta_b=2.0):
    sc_w = np.linspace(-1.0, 0.0, N + 1)
    sc_r = 0.5 * (sc_w[:-1] + sc_w[1:])

    def csf(sc):
        c = (1.0 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1.0)
        return (np.exp(theta_b * c) - 1.0) / (1.0 - np.exp(-theta_b))

    return sc_w, csf(sc_w), sc_r, csf(sc_r)


def roms_z_r(h, N=60, theta_s=6.0, theta_b=2.0, hc=50.0):
    _, _, sc_r, cs_r = roms_sc_cs(N, theta_s, theta_b)
    h_arr = np.asarray(h)[None, ...]
    sc = sc_r[:, None] if h_arr.ndim == 2 else sc_r[:, None, None]
    cs = cs_r[:, None] if h_arr.ndim == 2 else cs_r[:, None, None]
    return h_arr * (hc * sc + h_arr * cs) / (hc + h_arr)


def highpass_2dx(A):
    d2x = 0.25 * (np.roll(A, -1, axis=-1) - 2.0 * A + np.roll(A, 1, axis=-1))[:, 3:-3, :]
    d2y = 0.25 * (A[:, 4:-2, :] - 2.0 * A[:, 3:-3, :] + A[:, 2:-4, :])
    return float(np.sqrt(np.mean(d2x ** 2 + d2y ** 2)))


# =========================================================================
# FIGURE 1: Legacy C-grid triads vs Nonlocal neutral stencil + Manhattan halo
# =========================================================================
def make_fig1():
    fig = plt.figure(figsize=(13.6, 5.5), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.35, 0.92])

    xL, xR = 0.0, 1.05
    zwL = np.array([-1.00, -0.78, -0.58, -0.40, -0.24, -0.11, 0.0])
    zwR = np.array([-0.68, -0.53, -0.40, -0.28, -0.18, -0.08, 0.0])
    zrL = 0.5 * (zwL[:-1] + zwL[1:])
    zrR = 0.5 * (zwR[:-1] + zwR[1:])

    def draw_cols(ax):
        hw = 0.28
        for k in range(len(zwL)):
            ax.plot([xL - hw, xL + hw], [zwL[k], zwL[k]], color="#9aa4b2", lw=0.9)
            ax.plot([xR - hw, xR + hw], [zwR[k], zwR[k]], color="#9aa4b2", lw=0.9)
        for xc, zb in [(xL, zwL[0]), (xR, zwR[0])]:
            ax.plot([xc - hw, xc - hw], [zb, 0.0], color="#475569", lw=1.2)
            ax.plot([xc + hw, xc + hw], [zb, 0.0], color="#475569", lw=1.2)
        ax.fill_between([xL - 0.34, xL + hw, xR - hw, xR + 0.38],
                        [zwL[0], zwL[0], zwR[0], zwR[0]], -1.24,
                        color="#d6cfc2", alpha=0.85, zorder=0)
        ax.plot([xL - 0.34, xL + hw, xR - hw, xR + 0.38],
                [zwL[0], zwL[0], zwR[0], zwR[0]], color="#6b5b45", lw=1.8)
        ax.scatter(np.full_like(zrL, xL), zrL, s=24, color="#1e293b", zorder=5)
        ax.scatter(np.full_like(zrR, xR), zrR, s=24, color="#1e293b", zorder=5)
        ax.text(xL, 0.035, "Column $L$ ($i-1$)", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
        ax.text(xR, 0.035, "Column $R$ ($i$)", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
        ax.set_xlim(-0.36, 1.54)
        ax.set_ylim(-1.24, 0.28)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    # --- Panel (a): Legacy local triad ---
    ax = fig.add_subplot(gs[0, 0])
    draw_cols(ax)
    ax.set_title("(a) Legacy Local Triads (step3d_t_ISO.F)", fontweight="bold", pad=6)

    k0 = 1
    z_launch = zrL[k0]
    z_true_land = 0.65 * zrR[3] + 0.35 * zrR[4]
    ax.plot([xL - 0.22, xR + 0.22],
            [z_launch - 0.22 * (z_true_land - z_launch) / (xR - xL),
             z_true_land + 0.22 * (z_true_land - z_launch) / (xR - xL)],
            "--", color="#0284c7", lw=2.0, label="True neutral surface ($r \\approx 2.6$)")

    ax.scatter([0.5 * (xL + xR)], [0.5 * (zrL[k0] + zrR[k0])], marker="s", s=65, color="#dc2626", zorder=7,
               label="$\\partial_\\sigma\\rho$ at U-point")
    ax.scatter([xL, xR], [zwL[k0 + 1], zwR[k0 + 1]], marker="^", s=65, color="#d97706", zorder=7,
               label="$1/\\partial_z\\rho$ (idRz) at W-points")

    ax.annotate("", xy=(xR, zrR[k0 + 1]), xytext=(xL, zrL[k0]),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.4))
    ax.annotate("Local bracket frozen at $(k, k+1)$:\nextrapolates ($r>1$) or clips\n(ALPHA_MAX = 2) $\\Rightarrow$ diapycnal leak",
                xy=(0.56 * xR, 0.5 * (zrL[k0] + zrR[k0 + 1])), xytext=(0.48, 0.145),
                ha="center", va="center", fontsize=8.0, color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#dc2626", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.15))
    ax.text(xL - 0.31, zrL[k0], "$k$", va="center", ha="right", fontsize=8.5, fontweight="bold")
    ax.text(xR + 0.31, zrR[k0], "$k$", va="center", ha="left", fontsize=8.5)
    ax.text(xR + 0.31, zrR[k0 + 1], "$k+1$", va="center", ha="left", fontsize=8.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=7.8)

    # --- Panel (b): Nonlocal neutral path ---
    ax = fig.add_subplot(gs[0, 1])
    draw_cols(ax)
    ax.set_title("(b) Nonlocal Neutral Path (redi_nonlocal_mod.F)", fontweight="bold", pad=6)

    m = 3
    cl, cu = 0.65, 0.35
    z_land = cl * zrR[m] + cu * zrR[m + 1]
    ax.plot([xL, xR], [z_launch, z_land], "-", color="#0f766e", lw=2.6, zorder=6,
            label="Exact neutral chord ($M(k, z_{\\rm land})=0$)")
    ax.scatter([xL], [z_launch], s=65, color="#0f766e", zorder=8)
    ax.scatter([xR], [z_land], s=75, marker="D", color="#0f766e", zorder=8,
               label="Landing $z_{\\rm land} = c_l z_m + c_u z_{m+1}$")
    ax.scatter([xR, xR], [zrR[m], zrR[m + 1]], s=55, color="#0ea5e9", edgecolor="#0369a1", zorder=7)

    poly = Polygon([[xL, zrL[k0]], [xR, z_land], [xR, zrR[m]], [xL, 0.5 * (zrL[k0] + zrL[k0 - 1])]],
                   closed=True, fc="#99f6e4", alpha=0.38, ec="none", zorder=2)
    ax.add_patch(poly)

    ax.text(xL - 0.31, zrL[k0], "$k$", va="center", ha="right", fontsize=8.5, fontweight="bold", color="#0f766e")
    ax.text(xR + 0.31, zrR[m], "$m$", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0369a1")
    ax.text(xR + 0.31, zrR[m + 1], "$m+1$", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0369a1")

    ax.annotate("No $1/\\rho_z$! Convex $c_l, c_u \\in [0,1]$\nExact slope $S_p=(z_{\\rm land}-z_k)/\\Delta x$\nSingle scalar $\\alpha_p=(1+S_p^2)^{-1}$",
                xy=(0.48 * xR, 0.5 * (z_launch + z_land)), xytext=(0.52, 0.145),
                ha="center", va="center", fontsize=8.0, color="#115e59",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ccfbf1", ec="#0f766e", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.15))
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.19), frameon=True, framealpha=0.96, fontsize=7.6)
    ax.text(0.58, -1.12,
            "Symmetric scatter-gather (exact conservation & V*L = (V*L)^T):\n"
            "tendL(k) += flx    tendR(m) -= c_l * flx    tendR(m+1) -= c_u * flx",
            ha="center", va="center", fontsize=7.3, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="#f1f5f9", ec="#64748b", lw=0.85))

    # --- Panel (c): 2-point Manhattan halo diamond for biharmonic -L^2 ---
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("(c) 2-Point Manhattan Halo\n(Zero Inter-Pass MPI Exchange)", fontweight="bold", pad=6)
    for di in range(-2, 3):
        for dj in range(-2, 3):
            dist = abs(di) + abs(dj)
            if dist == 0:
                fc, ec, lbl, tc = "#0f766e", "#042f2e", "Int", "white"
            elif dist == 1:
                fc, ec, lbl, tc = "#38bdf8", "#0369a1", "P1", "#0c4a6e"
            elif dist == 2:
                fc, ec, lbl, tc = "#bae6fd", "#0284c7", "H2", "#0c4a6e"
            else:
                fc, ec, lbl, tc = "#f1f5f9", "#cbd5e1", "X", "#94a3b8"
            rect = Rectangle((di - 0.44, dj - 0.44), 0.88, 0.88, fc=fc, ec=ec, lw=1.2)
            ax.add_patch(rect)
            ax.text(di, dj, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$\\Delta i$\nInt: Pass 2  |  P1: Pass 1 LapT\nH2: $T, \\rho$ only  |  X: never read", fontsize=8.2)
    ax.set_ylabel("$\\Delta j$")

    out = os.path.join(HERE, "fig1_cgrid_vs_nonlocal.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


# =========================================================================
# FIGURE 2: 10-day ROMS Eddy Twin geometry, s-grid section & Day-10 flow
# =========================================================================
def make_fig2():
    Lx = 128.0
    x = np.arange(128) + 0.5
    y = np.arange(96) + 0.5
    X, Y = np.meshgrid(x, y)
    y_slope = 36.0 + 4.0 * np.sin(2.0 * np.pi * X / Lx) + 2.5 * np.cos(4.0 * np.pi * X / Lx)
    h = 180.0 + 0.5 * (1800.0 - 180.0) * (1.0 + np.tanh((Y - y_slope) / 8.5))

    nc_path = os.path.join(EDDY_DIR, "nl_half_sf_his.20000101000000.nc")
    with Dataset(nc_path) as ds:
        T0 = np.asarray(ds.variables["temp"][0, :, 1:-1, :128], dtype=np.float64)
        S0 = np.asarray(ds.variables["salt"][0, :, 1:-1, :128], dtype=np.float64)
        P1_0 = np.asarray(ds.variables["p_iso"][0, :, 1:-1, :128], dtype=np.float64)
        Tf = np.asarray(ds.variables["temp"][-1, :, 1:-1, :128], dtype=np.float64)
        uf = np.asarray(ds.variables["u"][-1, :, 1:-1, :128], dtype=np.float64)
        vf = np.asarray(ds.variables["v"][-1, :, :, :128], dtype=np.float64)

    sig0_init = sigma0_jm95(T0, S0)
    i_sec = 32
    Ny_int = T0.shape[1]
    y_int = np.arange(Ny_int) + 0.5
    h_sec = h[:Ny_int, i_sec]
    zr_sec = roms_z_r(h_sec, N=60, theta_s=6.0, theta_b=2.0, hc=50.0)
    Y_sec = np.broadcast_to(y_int[None, :], zr_sec.shape)

    dvdx = (np.roll(vf[-1, 1:-1, :], -1, axis=-1) - vf[-1, 1:-1, :]) / 1000.0
    dudy = (uf[-1, 1:, :] - uf[-1, :-1, :]) / 1000.0
    ny_v = min(dvdx.shape[0], dudy.shape[0])
    nx_v = min(dvdx.shape[1], dudy.shape[1])
    ro = (dvdx[:ny_v, :nx_v] - dudy[:ny_v, :nx_v]) / 1e-4

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    ax = axes[0]
    cf = ax.contourf(X, Y, h, levels=np.linspace(180, 1800, 19), cmap="YlGnBu")
    ax.contour(X, Y, h, levels=[250, 500, 1000, 1500], colors="k", linewidths=0.6, alpha=0.5)
    ax.axvline(x[i_sec], color="#dc2626", ls="--", lw=1.6, label="Section in (b)")
    cb = fig.colorbar(cf, ax=ax, shrink=0.92, pad=0.02)
    cb.set_label("Depth $h$ (m)")
    ax.set_title("(a) 3D Shelf-Slope Bathymetry\n($rx_0=0.061$, $rx_1=3.79$, $N=60$)", fontweight="bold")
    ax.set_xlabel("$x$ (km, periodic)")
    ax.set_ylabel("$y$ (km)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    ax = axes[1]
    cf = ax.pcolormesh(Y_sec, zr_sec, P1_0[:, :, i_sec], cmap="magma_r", vmin=0.0, vmax=1.0, shading="auto")
    for k in range(0, 60, 5):
        ax.plot(y_int, zr_sec[k], color="white", lw=0.55, alpha=0.55)
    cs = ax.contour(Y_sec, zr_sec, sig0_init[:, :, i_sec], levels=np.arange(25.0, 27.6, 0.3),
                    colors="#0284c7", linewidths=0.95)
    ax.clabel(cs, fmt="%.1f", fontsize=7, inline=True)
    ax.fill_between(y_int, -h_sec, -1850.0, color="#c2b8a3")
    ax.plot(y_int, -h_sec, "k-", lw=1.3)
    ax.set_ylim(-1400, 0)
    ax.set_xlim(0, 96)
    cb = fig.colorbar(cf, ax=ax, shrink=0.92, pad=0.02)
    cb.set_label("Initial $p_{\\rm iso} = f(\\sigma_0)$")
    ax.set_title("(b) Cross-Slope $s$-Grid & Isopycnals\n(white: $s$-levels, blue: $\\sigma_0$)", fontweight="bold")
    ax.set_xlabel("$y$ (km)")
    ax.set_ylabel("$z$ (m)")

    ax = axes[2]
    im = ax.pcolormesh(np.arange(nx_v) + 0.5, np.arange(ny_v) + 1.5, ro,
                       cmap="RdBu_r", vmin=-2.0, vmax=2.0, shading="auto")
    ax.contour(np.arange(nx_v) + 0.5, np.arange(ny_v) + 1.5, Tf[-1, :ny_v, :nx_v],
               levels=np.arange(12.5, 18.5, 0.75), colors="k", linewidths=0.55, alpha=0.65)
    cb = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.02, extend="both")
    cb.set_label("Surface $\\zeta / f_0$ (Ro)")
    ax.set_title("(c) Day 10 Eddies (nl_half_sf)\n(${\\rm Ro}_{\\rm rms}=0.64$, black: SST)", fontweight="bold")
    ax.set_xlabel("$x$ (km)")
    ax.set_ylabel("$y$ (km)")

    out = os.path.join(HERE, "fig2_eddy_geometry_and_flow.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


# =========================================================================
# FIGURE 3: Day-10 cross-slope diapycnal leakage section
# =========================================================================
def make_fig3():
    Lx = 128.0
    x = np.arange(128) + 0.5
    y = np.arange(96) + 0.5
    X, Y = np.meshgrid(x, y)
    y_slope = 36.0 + 4.0 * np.sin(2.0 * np.pi * X / Lx) + 2.5 * np.cos(4.0 * np.pi * X / Lx)
    h = 180.0 + 0.5 * (1800.0 - 180.0) * (1.0 + np.tanh((Y - y_slope) / 8.5))

    h_y = np.mean(h, axis=1)
    y_int = np.arange(len(h_y)) + 0.5
    zr_y = roms_z_r(h_y, N=60, theta_s=6.0, theta_b=2.0, hc=50.0)
    Y_sec = np.broadcast_to(y_int[None, :], zr_y.shape)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), sharey=True, constrained_layout=True)
    specs = [
        ("up3", "UP3 (no isoneutral rotation)\nint leak = 0.0537, var retained = 81.2%"),
        ("legacy_iso", "Legacy ADV_ISONEUTRAL (ALPHA_MAX = 2)\nint leak = 0.0447, var retained = 85.3%"),
        ("nl_half_sf", "REDI_NONLOCAL (nl_half_sf, no STABILIZE)\nint leak = 0.0403, var retained = 87.8%"),
    ]
    pcm = None
    for ax, (tag, title) in zip(axes, specs):
        nc_path = os.path.join(EDDY_DIR, f"{tag}_his.20000101000000.nc")
        with Dataset(nc_path) as ds:
            Tf = np.asarray(ds.variables["temp"][-1, :, 1:-1, :128], dtype=np.float64)
            Sf = np.asarray(ds.variables["salt"][-1, :, 1:-1, :128], dtype=np.float64)
            P1 = np.asarray(ds.variables["p_iso"][-1, :, 1:-1, :128], dtype=np.float64)
        sigf = sigma0_jm95(Tf, Sf)
        P1_id = np.exp(-((sigf - 26.55) / 0.38) ** 2)
        leak_yz = np.sqrt(np.mean((P1 - P1_id) ** 2, axis=2))
        sig_yz = np.mean(sigf, axis=2)

        pcm = ax.pcolormesh(Y_sec, zr_y, leak_yz, cmap="inferno", vmin=0.0, vmax=0.14, shading="auto")
        ax.contour(Y_sec, zr_y, sig_yz, levels=[25.8, 26.2, 26.55, 26.9, 27.2],
                   colors="cyan", linewidths=0.85, alpha=0.85)
        ax.fill_between(y_int, -h_y, -1450.0, color="#c2b8a3")
        ax.plot(y_int, -h_y, "k-", lw=1.2)
        ax.set_xlim(5, 92)
        ax.set_ylim(-1100, 0)
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("$y$ (km)")

    axes[0].set_ylabel("$z$ (m)")
    cb = fig.colorbar(pcm, ax=axes, shrink=0.90, pad=0.015, extend="max")
    cb.set_label("Zonal-RMS Diapycnal Leakage\n$\\sqrt{\\langle (p_{\\rm iso} - f(\\sigma_0))^2 \\rangle_x}$", fontsize=9.2)
    fig.suptitle("Day 10 Spurious Diapycnal Leakage Across the Steep Continental Slope (cyan: mean $\\sigma_0$)",
                 fontsize=11, fontweight="bold")

    out = os.path.join(HERE, "fig3_eddy_slope_leakage.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


# =========================================================================
# FIGURE 4: Time evolution diagnostics + O(N) & 32-rank ROMS performance
# =========================================================================
def make_fig4():
    tags = ["up3", "legacy_iso", "nl_half_sf", "nl_half_zf"]
    labels = {
        "up3": "UP3",
        "legacy_iso": "Legacy step3d_t_ISO",
        "nl_half_sf": "REDI_NONLOCAL (half + surf fallback)",
        "nl_half_zf": "REDI_NONLOCAL (half, zero-flux)",
    }
    colors = {
        "up3": "#64748b",
        "legacy_iso": "#d97706",
        "nl_half_sf": "#0f766e",
        "nl_half_zf": "#dc2626",
    }
    styles = {
        "up3": ":",
        "legacy_iso": "--",
        "nl_half_sf": "-",
        "nl_half_zf": "-.",
    }

    series = {t: {"days": [], "p1_deep": [], "T_ovr": [], "rho_hp": []} for t in tags}
    for tag in tags:
        nc_path = os.path.join(EDDY_DIR, f"{tag}_his.20000101000000.nc")
        with Dataset(nc_path) as ds:
            times = np.asarray(ds.variables["ocean_time"][:]) / 86400.0
            T0 = np.asarray(ds.variables["temp"][0, :, 1:-1, :128], dtype=np.float64)
            T0_min, T0_max = float(T0.min()), float(T0.max())
            for it in range(len(times)):
                T = np.asarray(ds.variables["temp"][it, :, 1:-1, :128], dtype=np.float64)
                S = np.asarray(ds.variables["salt"][it, :, 1:-1, :128], dtype=np.float64)
                P1 = np.asarray(ds.variables["p_iso"][it, :, 1:-1, :128], dtype=np.float64)
                sig = sigma0_jm95(T, S)
                P1_id = np.exp(-((sig - 26.55) / 0.38) ** 2)
                series[tag]["days"].append(float(times[it]))
                series[tag]["p1_deep"].append(float(np.sqrt(np.mean((P1[5:38] - P1_id[5:38]) ** 2))))
                series[tag]["T_ovr"].append(float(max(0.0, T0_min - T.min(), T.max() - T0_max)))
                series[tag]["rho_hp"].append(highpass_2dx(sig[4:50]))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    # (a) Deep pycnocline p_iso leakage
    ax = axes[0, 0]
    for tag in tags:
        ax.plot(series[tag]["days"], series[tag]["p1_deep"],
                ls=styles[tag], color=colors[tag], lw=2.2, marker="o", ms=3.5, label=labels[tag])
    ax.set_title("(a) Deep-Pycnocline Diapycnal Leakage ($k=5..38$)", fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("RMS $|p_{\\rm iso} - f(\\sigma_0)|$")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    # (b) Surface outcrop temperature overshoot T_ovr
    ax = axes[0, 1]
    for tag in tags:
        ax.plot(series[tag]["days"], series[tag]["T_ovr"],
                ls=styles[tag], color=colors[tag], lw=2.2, marker="o", ms=3.5, label=labels[tag])
    ax.set_title("(b) Max Temperature Overshoot (top cell $k=59$)", fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Max $T$ overshoot ($^\\circ$C)")
    ax.grid(alpha=0.25)
    ax.annotate("Zero-flux outcrop:\n$0.61^\\circ$C (3.2x larger)",
                xy=(10.0, series["nl_half_zf"]["T_ovr"][-1]), xytext=(5.8, 1.48),
                fontsize=8.4, color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fee2e2", ec="#dc2626"),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax.annotate("Surface fallback:\n$0.19^\\circ$C (matches legacy)",
                xy=(10.0, series["nl_half_sf"]["T_ovr"][-1]), xytext=(5.2, 0.56),
                fontsize=8.4, color="#115e59",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ccfbf1", ec="#0f766e"),
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2))

    # (c) Interior density 2dx noise
    ax = axes[1, 0]
    for tag in tags:
        ax.plot(series[tag]["days"], series[tag]["rho_hp"],
                ls=styles[tag], color=colors[tag], lw=2.2, marker="o", ms=3.5, label=labels[tag])
    ax.set_title("(c) Active-Tracer Density $2\\Delta x$ Noise (No STABILIZE)", fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Interior $\\sigma_0$ high-pass RMS (kg m$^{-3}$)")
    ax.grid(alpha=0.25)
    ax.annotate("Monotonic decay\nDay 2 $\\to$ Day 10\n(zero instability)",
                xy=(7.0, series["nl_half_sf"]["rho_hp"][7]), xytext=(4.8, 0.0112),
                fontsize=8.4, color="#115e59",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#0f766e"),
                arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1))

    # (d) O(N) vs O(N^2) kernel scaling + 32-rank ROMS wall time
    ax = axes[1, 1]
    Ns = np.array([32, 64, 100])
    t_n2 = np.array([0.160, 0.645, 1.503])
    t_on = np.array([0.142, 0.305, 0.485])
    ax.plot(Ns, t_n2, "s--", color="#dc2626", lw=2.2, ms=6, label="Initial $O(N^2)$ Mmat(N,N) (40k faces)")
    ax.plot(Ns, t_on, "o-", color="#0f766e", lw=2.4, ms=6, label="Optimized $O(N)$ nonlocal_search_dir")
    for n, y1, y2 in zip(Ns, t_on, t_n2):
        ax.text(n, y1 + 0.08, f"{y2/y1:.2f}x", ha="center", fontsize=8.6, fontweight="bold", color="#0f766e")
    ax.set_title("(d) O(N) Weight-Setup Scaling & Full ROMS Cost", fontweight="bold")
    ax.set_xlabel("Vertical levels $N$ (SPLIT_EOS + surface/bottom ML)")
    ax.set_ylabel("Kernel time for 40,000 faces (s)")
    ax.set_xlim(24, 108)
    ax.set_ylim(0, 1.78)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # Clean inset in open left-middle whitespace (zero overlap with curves or labels)
    ax.text(0.03, 0.56,
            "10-day ROMS (128x96x60, 4 tracers, 32 ranks):\n"
            "  up3        : 177.9 s\n"
            "  legacy_iso : 257.2 s  (1.00x)\n"
            "  nl_half_sf : 302.1 s  (1.17x)\n"
            "  nl_half_zf : 304.5 s  (1.18x)",
            transform=ax.transAxes, ha="left", va="center",
            family="monospace", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#475569", lw=0.9))

    out = os.path.join(HERE, "fig4_eddy_diagnostics_cost.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
