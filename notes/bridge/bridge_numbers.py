"""Numbers for the primer's bridge section (triads -> switching -> paths).
Uniform flat grid, planar isopycnals rho = -(z - S x), dz = 1, dx = 10,
so r = S*dx/dz = 10 S.  Test field T = rho**2 (constant on isopycnals: the
exact operator gives LT = 0; anything else is spurious diapycnal flux)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "proto2d"))
import redi2d as R

nx, N, dx = 8, 60, 10.0
g = R.Grid(nx, N, dx, h=float(N))           # Hz = 1 everywhere
def setup(r):
    S = r * 1.0 / dx
    rho = -(g.z_r - S * g.x[:, None])
    return rho
A, k0 = 3, 25                                # interior launch cell (column, level)
print("launch cell column", A, "level", k0)
for r in (0.4, 1.0, 2.6):
    rho = setup(r)
    P = R.build_paths(g, rho, use_alpha=False)
    a = g.idx(A, k0)
    sel = np.where(P["a"] == a)[0]
    for s in sel:
        b1, b2 = divmod(P["b1"][s], N), divmod(P["b2"][s], N)
        if b1[0] != A + 1: continue
        e_path = P["c1"][s] * rho.ravel()[P["b1"][s]]**2 + P["c2"][s] * rho.ravel()[P["b2"][s]]**2 - rho.ravel()[a]**2
        print(f"r={r}: path to column {b1[0]}: levels (k{b1[1]-k0:+d}, k{b2[1]-k0:+d})"
              f" c1={P['c1'][s]:.3f} c2={P['c2'][s]:.3f}  S_p={P['S'][s]:.3f}  e_path(T=rho^2)={e_path:.4f}")
    # triad that keeps the adjacent pair (k, k+1) in column A+1, written as an interpolation
    T = lambda c, m: rho[c, m]**2
    e_tri = (1 - r) * T(A + 1, k0) + r * T(A + 1, k0 + 1) - T(A, k0)
    print(f"      adjacent-pair triad: weights ({1-r:.1f}, {r:.1f}) on (k, k+1); e(T=rho^2)={e_tri:.4f}")

print("\nOperator leak for T = rho^2: max |L T| over interior rows (kappa=1), units of 1/dx^2")
def leak(Q, rho):
    T = (rho**2).ravel()
    LT = R.apply(Q, g, T).reshape(nx, N)
    return np.abs(LT[2:-2, 8:-8]).max() * dx**2
for r in (0.4, 1.0, 2.6):
    rho = setup(r)
    out = dict(path=leak(R.nonlocal_Q(g, rho, use_alpha=False), rho),
               triad_sw=leak(R.triad_Q(g, rho, switching=True), rho),
               triad_4=leak(R.triad_Q(g, rho, switching=False), rho),
               triad_lim2=leak(R.triad_Q(g, rho, switching=True, alpha_max=2.0), rho))
    print(f"r={r}: " + "  ".join(f"{k}={v:.3e}" for k, v in out.items()))

print("\nSharp front in density space, T = tanh((rho - rho_c)/2): exact operator gives LT = 0.")
print("Spurious |LT| (max over interior rows) as a fraction of the along-sigma |L_sigma T| max")
for r in (0.4, 1.0, 2.6):
    rho = setup(r)
    rc = rho[nx // 2, N // 2]
    T = np.tanh((rho - rc) / 2.0).ravel()
    ref = np.abs(R.apply(R.sigma_Q(g), g, T).reshape(nx, N)[2:-2, 8:-8]).max()
    def lk(Q):
        return np.abs(R.apply(Q, g, T).reshape(nx, N)[2:-2, 8:-8]).max() / ref
    out = dict(path=lk(R.nonlocal_Q(g, rho, use_alpha=False)),
               triad_sw=lk(R.triad_Q(g, rho, switching=True)),
               triad_4=lk(R.triad_Q(g, rho, switching=False)),
               triad_lim2=lk(R.triad_Q(g, rho, switching=True, alpha_max=2.0)))
    lam = dict(path=R.lam_max(R.nonlocal_Q(g, rho, use_alpha=False), g) * dx**2,
               triad_sw=R.lam_max(R.triad_Q(g, rho, switching=True), g) * dx**2)
    print(f"r={r}: " + "  ".join(f"{k}={v:.3g}" for k, v in out.items())
          + "   lam_max*dx^2: " + "  ".join(f"{k}={v:.3g}" for k, v in lam.items()))
