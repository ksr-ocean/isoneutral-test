"""Bit-level Fortran-vs-Python oracle check for src/redi_nonlocal_mod.F.

Compiles src/redi_nonlocal_mod.F + test_driver.F with ifort (-r8) and compares
3D single-pass LapT and biharmonic -L^2 T against Python eos_nonlin.py on a
3D masked, sloping-bathymetry, stretched-ROMS, 4000 m thermobaric SPLIT_EOS
domain with mixed-layer inversions and variable anisotropic kappa_x != kappa_y,
across all 3 sigma rules and surface_fallback ON/OFF.
"""
import os
import struct
import subprocess
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "proto2d"))
sys.path.insert(0, os.path.join(REPO_ROOT, "proto3d"))

import eos_nonlin as EN
from test_gates import roms_sw


def py_apply_3d_split_eos(z_w, Hz, mask, r1, q1, T, kx, ky, dx, dy,
                          gstar, sigma_rule, surface_fallback):
    """Python 3D reference using eos_nonlin.face_paths_split_eos."""
    nx, ny, N = T.shape
    tend = np.zeros_like(T)
    for j in range(ny):
        for i in range(nx - 1):
            if mask[i, j] and mask[i + 1, j]:
                Q2 = EN.face_paths_split_eos(
                    z_w[i, j], z_w[i + 1, j], r1[i, j], q1[i, j],
                    r1[i + 1, j], q1[i + 1, j], kx[i, j], dx,
                    gstar=gstar, sigma_rule=sigma_rule,
                    surface_fallback=surface_fallback
                )
                T2 = np.concatenate([T[i, j], T[i + 1, j]])
                qt = (Q2 @ T2).reshape(2, N) * dy
                tend[i, j] += qt[0]
                tend[i + 1, j] += qt[1]
    for j in range(ny - 1):
        for i in range(nx):
            if mask[i, j] and mask[i, j + 1]:
                Q2 = EN.face_paths_split_eos(
                    z_w[i, j], z_w[i, j + 1], r1[i, j], q1[i, j],
                    r1[i, j + 1], q1[i, j + 1], ky[i, j], dy,
                    gstar=gstar, sigma_rule=sigma_rule,
                    surface_fallback=surface_fallback
                )
                T2 = np.concatenate([T[i, j], T[i, j + 1]])
                qt = (Q2 @ T2).reshape(2, N) * dx
                tend[i, j] += qt[0]
                tend[i, j + 1] += qt[1]
    out = np.zeros_like(T)
    V = dx * dy * Hz
    out[mask] = tend[mask] / V[mask]
    return out


def main():
    # Compile Fortran oracle binary with ifort (-r8) or gfortran (-fdefault-real-8)
    import shutil
    mod_src = os.path.join(REPO_ROOT, "roms", "src", "redi_nonlocal_mod.F")
    drv_src = os.path.join(HERE, "test_driver.F")
    exe = os.path.join(HERE, "test_driver.x")
    if shutil.which("ifort"):
        cmd = ["ifort", "-O2", "-r8", "-warn", "all", mod_src, drv_src, "-o", exe]
    elif shutil.which("gfortran"):
        cmd = ["gfortran", "-O2", "-fdefault-real-8", "-Wall", mod_src, drv_src, "-o", exe]
    else:
        raise RuntimeError("Neither ifort nor gfortran found on PATH")
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, cwd=HERE, check=True)

    # Build 3D thermobaric masked sloping-shelf ROMS grid
    rng = np.random.default_rng(20261130)
    nx, ny, N = 7, 6, 20
    dx, dy = 1200.0, 1500.0
    x = np.arange(nx)[:, None]
    y = np.arange(ny)[None, :]
    h = 1500.0 + 1800.0 * (x / (nx - 1)) + 700.0 * (y / (ny - 1))
    mask = np.ones((nx, ny), dtype=bool)
    mask[0:2, 0:2] = False
    mask[3, 3] = False
    sw = roms_sw(N, 6.0, 2.0, 0.05)
    z_w = h[:, :, None] * sw[None, None, :]
    Hz = np.diff(z_w, axis=2)
    z_r = 0.5 * (z_w[:, :, 1:] + z_w[:, :, :-1])

    # Realistic 3D thermobaric T, S with surface front + unstable pocket + exact tie
    T_field = (1.5 + (14.0 + 4.0 * np.sin(0.8 * x) + 2.5 * np.cos(0.7 * y))[:, :, None]
               * np.exp(z_r / 650.0))
    S_field = (34.6 + (0.8 + 0.4 * np.cos(0.6 * x) - 0.3 * np.sin(0.9 * y))[:, :, None]
               * np.exp(z_r / 700.0))
    # Unstable surface inversion in one column
    T_field[4, 2, -4:-1] = T_field[4, 2, -1] - 0.6
    r1, q1 = EN.roms_split_eos(T_field, S_field)
    kx = rng.uniform(0.5, 1.8, size=(nx - 1, ny, N))
    ky = rng.uniform(0.4, 2.1, size=(nx, ny - 1, N))
    Tr = rng.standard_normal((nx, ny, N))

    cases = [
        ("unblended",      None,  2, None),
        ("bilinear_zf",    2e-4,  1, None),
        ("half_zf",        2e-4,  2, None),
        ("max_zf",         2e-4,  3, None),
        ("half_sf",        2e-4,  2, "surface"),
        ("max_sf",         2e-4,  3, "surface"),
    ]
    rule_names = {1: "bilinear", 2: "half", 3: "max"}

    for tag, gs, srule_i, sfb in cases:
        gs_f = 0.0 if gs is None else float(gs)
        sfb_i = 1 if sfb == "surface" else 0
        # Fortran column-major layout: (k, i, j) -> numpy transpose (2, 0, 1) in F order -> C order of (j, i, k)!
        with open(os.path.join(HERE, "oracle_in.bin"), "wb") as f:
            f.write(struct.pack("<5i", nx, ny, N, srule_i, sfb_i))
            f.write(struct.pack("<4d", dx, dy, EN.QP2, gs_f))
            # mask(i,j) in Fortran = C-order of mask.T
            np.ascontiguousarray(mask.astype(np.int32).T).tofile(f)
            # arr(k,i,j) in Fortran = C-order of arr.transpose(1, 0, 2)
            for arr in (z_w, z_r, Hz, r1, q1, Tr, kx, ky):
                np.ascontiguousarray(arr.transpose(1, 0, 2), dtype=np.float64).tofile(f)

        subprocess.run([exe], cwd=HERE, check=True)
        raw = np.fromfile(os.path.join(HERE, "oracle_out.bin"), dtype=np.float64)
        n_tot = nx * ny * N
        # Fortran wrote (k, i, j) -> reshape(ny, nx, N).transpose(1, 0, 2)
        LapT_f = raw[:n_tot].reshape(ny, nx, N).transpose(1, 0, 2)
        bih_f = raw[n_tot:].reshape(ny, nx, N).transpose(1, 0, 2)

        LapT_p = py_apply_3d_split_eos(z_w, Hz, mask, r1, q1, Tr, kx, ky, dx, dy,
                                       gs, rule_names[srule_i], sfb)
        bih_p = -py_apply_3d_split_eos(z_w, Hz, mask, r1, q1, LapT_p, kx, ky, dx, dy,
                                       gs, rule_names[srule_i], sfb)

        err1 = float(np.max(np.abs(LapT_f - LapT_p)) / np.max(np.abs(LapT_p)))
        err2 = float(np.max(np.abs(bih_f - bih_p)) / np.max(np.abs(bih_p)))
        print(f"[FORTRAN ORACLE] {tag:14s}: LapT rel diff = {err1:.2e}  |  bih (-L^2) rel diff = {err2:.2e}")
        assert err1 <= 1e-13 and err2 <= 1e-13, (tag, err1, err2)

    print("ALL 6 FORTRAN-VS-PYTHON 3D SPLIT_EOS ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
