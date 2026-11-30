"""Mutation test (30 variants; extended after each review round and for the blend). Each mutant of redi2d.py must
make at least one gate fail. 'both:' mutants break the vectorised and the
loop construction identically, so the loop-vs-matrix comparison cannot see
them. Usage: python mutation_test.py <proto2d dir> [mutant index]"""
import sys, types, importlib, io, contextlib, subprocess, os
D = sys.argv[1]
sys.path.insert(0, D)
src = open(D + "/redi2d.py").read()
M = [
 ("flux form: scatter weights swapped",
  [("tend[B, m] -= cl * flux\n                tend[B, m + 1] -= cu * flux",
    "tend[B, m] -= cu * flux\n                tend[B, m + 1] -= cl * flux")]),
 ("matrix: pair weight doubled",
  [("w = kap * alpha * om / g.dx", "w = 2.0 * kap * alpha * om / g.dx")]),
 ("both: alpha dropped (linear tensor)",
  [("alpha = 1.0 / (1.0 + S * S) if use_alpha else np.ones(N)", "alpha = np.ones(N)"),
   ("alpha = 1.0 / (1.0 + slope * slope) if use_alpha else 1.0", "alpha = 1.0")]),
 ("matrix: interpolation weights swapped",
  [('acc["c1"].append(c1[ok])\n            acc["c2"].append(c2[ok])',
    'acc["c1"].append(c2[ok])\n            acc["c2"].append(c1[ok])')]),
 ("both: bracket frozen at adjacent level (triad extrapolation)",
  [("j = np.clip(np.searchsorted(asc, rA, side=\"right\") - 1, 0, N - 2)",
    "j = np.clip(N - 1 - kk - (rA < rB).astype(int), 0, N - 2)"),
   ("while m < N - 2 and rho[B, m + 1] > ra:\n                    m += 1\n                if rho[B, m] > rho[B, m + 1]:",
    "m = min(max(k if ra < rho[B, k] else k - 1, 0), N - 2)\n                if rho[B, m] > rho[B, m + 1]:")]),
 ("matrix: alpha from sigma-relative slope",
  [("S = (zB - g.z_r[A]) / g.dx", "S = (zB - g.z_r[B]) / g.dx")]),
 ("both: kappa ignored",
  [("            kap = kappa[f]\n", "            kap = np.ones(N)\n"),
   ("                kap = kappa[f, k]\n                if kappa_rule == \"mean\":\n                    kap = 0.5 * (kap + cl * kappa[f, m] + cu * kappa[f, m + 1])",
    "                kap = 1.0")]),
 ("both: kappa from the launch level only (N3 as first accepted)",
  [("kap = 0.5 * (kap + c1 * kap[klo] + c2 * kap[khi])", "pass"),
   ("kap = 0.5 * (kap + cl * kappa[f, m] + cu * kappa[f, m + 1])", "pass")]),
 ("both: end term = half outer half-cell (first version)",
  [('ends="overlap"', 'ends="half"')]),
 ("both: end term without the inner-distance cap",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "om_c[kc] += max(min(h_out, d_o, h_rec), 0.0)"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return max(min(h_out, d_o, h_rec), 0.0)")]),
 ("both: end term without the other column's outer thickness",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "om_c[kc] += max(min(h_out, d_in, h_rec), 0.0)"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return max(min(h_out, d_in, h_rec), 0.0)")]),
 ("both: end term without the receiving-thickness cap (review round 4)",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "om_c[kc] += max(min(h_out, d_o, d_in), 0.0)"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return max(min(h_out, d_o, d_in), 0.0)")]),
 ("both: end term capped by the total common thickness instead (round-3 defect)",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "om_c[kc] += max(min(h_out, d_o, float(he.sum())), 0.0)"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return max(min(h_out, d_o, _dc_mut(g, rho, A, B)), 0.0)"),
   ("def _end_omega_ref(", "def _dc_mut(g, rho, A, B):\n    N = g.N\n    nodes = sorted([rho[c, k] for c, o in ((A, B), (B, A)) for k in range(N) if rho[o, N - 1] <= rho[c, k] <= rho[o, 0]])\n    tot = 0.0\n    for n in range(len(nodes) - 1):\n        hA = _layer_ref(g, rho, A, nodes[n], nodes[n + 1])\n        hB = _layer_ref(g, rho, B, nodes[n], nodes[n + 1])\n        if hA > 0.0 and hB > 0.0:\n            tot += 2.0 * hA * hB / (hA + hB)\n    return tot\n\n\ndef _end_omega_ref(")]),
 ("both: receiving-thickness cap doubled (review round 5)",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "om_c[kc] += max(min(h_out, d_o, d_in, 2.0 * h_rec), 0.0)"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return max(min(h_out, d_o, d_in, 2.0 * h_rec), 0.0)")]),
 ("both: end term dropped",
  [("om_c[kc] += max(min(h_out, d_o, d_in, h_rec), 0.0)", "pass"),
   ("return max(min(h_out, d_o, d_in, h_rec), 0.0)", "return 0.0")]),
 ("both: no cell-thickness rescale",
  [("rescale=True", "rescale=False")]),
 ("both: rescale by the launch cell only",
  [("om = om * 0.5 * (g.gam[A] + c1 * g.gam[B, klo]\n                                     + c2 * g.gam[B, khi])",
    "om = om * g.gam[A]"),
   ("om *= 0.5 * (\n                            hA / _quad_thickness_ref(g, A, k)\n                            + cl * g.Hz[B, m] / _quad_thickness_ref(g, B, m)\n                            + cu * g.Hz[B, m + 1]\n                            / _quad_thickness_ref(g, B, m + 1))",
    "om *= hA / _quad_thickness_ref(g, A, k)")]),
 ("both: quadrature thickness = full centre spacing",
  [("self.hq[:, 1:-1] = 0.5 * (dzr[:, 1:] + dzr[:, :-1])", "self.hq[:, 1:-1] = 1.0 * (dzr[:, 1:] + dzr[:, :-1])"),
   ("lower = 0.5 * (zr[k] - zr[k - 1]) if k > 0", "lower = 1.0 * (zr[k] - zr[k - 1]) if k > 0"),
   ("upper = 0.5 * (zr[k + 1] - zr[k]) if k < N - 1", "upper = 1.0 * (zr[k + 1] - zr[k]) if k < N - 1")]),
 ("both: arithmetic instead of harmonic sublayer mean",
  [("he[pos] = 2.0 * hL[pos] * hR[pos] / (hL[pos] + hR[pos])", "he[pos] = 0.5 * (hL[pos] + hR[pos])"),
   ("om += 0.5 * 2.0 * hA * hB / (hA + hB)", "om += 0.5 * 0.5 * (hA + hB)")]),
 ("both: N1 range test uses the wrong end (lighter-side nodes kept)",
  [("ok = (rA >= rB[-1]) & (rA <= rB[0])                 # N1", "ok = (rA <= rB[0])                 # N1"),
   ("if ra > rho[B, 0] or ra < rho[B, N - 1]:\n                    continue                                    # N1: no match",
    "if ra > rho[B, 0]:\n                    continue")]),
 ("both: weight x1.25 where 0.25 < c1 < 0.75 (review round 2)",
  [("w = kap * alpha * om / g.dx", "w = kap * alpha * om / g.dx * np.where((c1 > 0.25) & (c1 < 0.75), 1.25, 1.0)"),
   ("w = kap * alpha * om / dx", "w = kap * alpha * om / dx * (1.25 if 0.25 < cl < 0.75 else 1.0)")]),
 ("both: weight x1.02 where 0.25 < c1 < 0.75 (small jump)",
  [("w = kap * alpha * om / g.dx", "w = kap * alpha * om / g.dx * np.where((c1 > 0.25) & (c1 < 0.75), 1.02, 1.0)"),
   ("w = kap * alpha * om / dx", "w = kap * alpha * om / dx * (1.02 if 0.25 < cl < 0.75 else 1.0)")]),
 ("both, blend: path factor from the launch node only",
  [("w = w * theta[A] * (c1 * theta[B, klo] + c2 * theta[B, khi])", "w = w * theta[A]"),
   ("w *= theta[A, k] * (cl * theta[B, m] + cu * theta[B, m + 1])", "w *= theta[A, k]")]),
 ("both, blend: mean instead of product, sigma complement to match",
  [("w = w * theta[A] * (c1 * theta[B, klo] + c2 * theta[B, khi])", "w = w * 0.5 * (theta[A] + c1 * theta[B, klo] + c2 * theta[B, khi])"),
   ("w *= theta[A, k] * (cl * theta[B, m] + cu * theta[B, m + 1])", "w *= 0.5 * (theta[A, k] + cl * theta[B, m] + cu * theta[B, m + 1])"),
   ("fac[f] = 1.0 - theta[L] * theta[R_]", "fac[f] = 1.0 - 0.5 * (theta[L] + theta[R_])"),
   ("w = ((1.0 - theta[L, k] * theta[R_, k]) * kappa[f, k]", "w = ((1.0 - 0.5 * (theta[L, k] + theta[R_, k])) * kappa[f, k]")]),
 ("both, blend: along-sigma complement dropped",
  [("Q = Q + sigma_Q(g, kap * fac)", "pass"),
   ("w = ((1.0 - theta[L, k] * theta[R_, k]) * kappa[f, k]", "w = (0.0 * kappa[f, k]")]),
 ("both, blend: theta = mean (not min) of the adjacent intervals",
  [("theta[:, 1:-1] = np.minimum(phi[:, :-1], phi[:, 1:])", "theta[:, 1:-1] = 0.5 * (phi[:, :-1] + phi[:, 1:])"),
   ("theta[i, k] = min(phi[max(k - 1, 0)], phi[min(k, N - 2)])", "theta[i, k] = 0.5 * (phi[max(k - 1, 0)] + phi[min(k, N - 2)])")]),
 ("both, blend: phi = sqrt of the linear ramp",
  [("/ (np.diff(g.z_r, axis=1) * gstar), 0.0, 1.0)", "/ (np.diff(g.z_r, axis=1) * gstar), 0.0, 1.0) ** 0.5"),
   ("/ ((g.z_r[i, k + 1] - g.z_r[i, k]) * gstar), 0.0), 1.0)", "/ ((g.z_r[i, k + 1] - g.z_r[i, k]) * gstar), 0.0), 1.0) ** 0.5")]),
 ("both: sublayer thickness by plain interpolation (flat stretches not excluded)",
  [('g.z_r[L], dens[1:], "left"), 0.0)', 'g.z_r[L], dens[1:], "right"), 0.0)'),
   ('g.z_r[R_], dens[1:], "left"), 0.0)', 'g.z_r[R_], dens[1:], "right"), 0.0)'),
   ("- _ztop_ref(g, rho, col, d_dense), 0.0)", "- _zbot_ref(g, rho, col, d_dense), 0.0)")]),
 ("both, blend: theta squared (review round 3)",
  [("theta[:, 1:-1] = np.minimum(phi[:, :-1], phi[:, 1:])", "theta[:, 1:-1] = np.minimum(phi[:, :-1], phi[:, 1:])\n    theta = theta ** 2"),
   ("theta[i, k] = min(phi[max(k - 1, 0)], phi[min(k, N - 2)])", "theta[i, k] = min(phi[max(k - 1, 0)], phi[min(k, N - 2)]) ** 2")]),
 ("matrix: tie order flipped (expected equivalent)",
  [("order = np.lexsort((-lev, tag, dens))", "order = np.lexsort((-lev, -tag, dens))")]),
]
def run_one(i):
    name, subs = M[i]
    code = src
    for old, new in subs:
        assert old in code, (name, old[:50])
        code = code.replace(old, new)
    m = types.ModuleType("redi2d"); exec(compile(code, "redi2d_mut", "exec"), m.__dict__)
    sys.modules["redi2d"] = m
    tg = importlib.import_module("test_gates")
    failed = []
    for gate in tg.GATES:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                gate()
        except AssertionError:
            failed.append(gate.__name__.split("_")[1])
        except Exception as exc:
            failed.append(gate.__name__.split("_")[1] + "(error:%s)" % type(exc).__name__)
    print(f"{'KILLED  ' if failed else 'SURVIVED'} {name:66s} by {','.join(failed) or '-'}", flush=True)
if len(sys.argv) > 2:
    run_one(int(sys.argv[2]))
else:
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    procs = [subprocess.Popen([sys.executable, __file__, D, str(i)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for i in range(len(M))]
    for p in procs:
        out, _ = p.communicate()
        print(out.strip().splitlines()[-1] if out.strip() else "NO OUTPUT")
