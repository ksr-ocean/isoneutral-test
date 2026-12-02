"""Realistic 3D Eddy-Resolving Shelf-Slope Baroclinic Jet Twin (128x96x60, 10 days).

Compares 4 tracer-advection/diffusion schemes on identical 32-rank MPI SLURM runs:
  1. up3        : Pure UP3 (no isoneutral rotation)
  2. legacy_iso : Legacy ADV_ISONEUTRAL (step3d_t_ISO.F, local triads + ALPHA_MAX=2)
  3. nl_half_sf : REDI_NONLOCAL (O(N), gstar=1e-4, sigma_rule=half, surface fallback ON)
  4. nl_half_zf : REDI_NONLOCAL (O(N), gstar=1e-4, sigma_rule=half, zero-flux outcrop)

Grid: EW_PERIODIC 128x96x60 (dx=dy=1 km), steep 3D continental slope (h=180..1800 m,
      rx0~0.13, rx1~5-7) with submarine canyon/ridge meander, SPLIT_EOS + LMD_KPP +
      LMD_BKPP, thermal-wind baroclinic shelfbreak jet + 45 m ML + deep-slope spice
      filament + 2 zero-flux passive tracers (p_iso = f(sigma_0), p_sp = spice dye).

Usage:
  python run_eddy_twins.py build    # build all 4 binaries & write SLURM script
  python run_eddy_twins.py analyze  # analyze joined NetCDF outputs -> eddy_results.json
"""
import glob
import json
import os
import re
import subprocess
import sys
import numpy as np
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))

RUNS = [
    ("up3",        "up3",        False),
    ("legacy_iso", "legacy_iso", False),
    ("nl_half_sf", "nonlocal",   False),
    ("nl_half_zf", "nonlocal",   True),
]


def write_param(np_xi=8, np_eta=4):
    txt = f"""      integer, parameter :: LLm=128, MMm=96, N=60
      integer, parameter :: NP_XI={np_xi}, NP_ETA={np_eta}
      integer, parameter :: NSUB_X=1, NSUB_E=1
      integer, parameter :: nt_passive=2
      integer, parameter :: nt=4
      real,    parameter :: HD=1800.
"""
    with open(os.path.join(HERE, "param.opt"), "w") as f:
        f.write(txt)


def write_cppdefs(scheme, no_sfb=False):
    lines = [
        "#define REDI_EDDY_TWIN",
        "#if defined REDI_EDDY_TWIN",
        "# define ANA_GRID",
        "# define ANA_INITIAL",
        "# define ANA_SMFLUX",
        "# define ANA_SRFLUX",
        "# define ANA_STFLUX",
        "# define ANA_SSFLUX",
        "# define SOLVE3D",
        "# define UV_ADV",
        "# define UV_COR",
        "# define UPSTREAM_UV",
        "# define EW_PERIODIC",
        "# define SALINITY",
        "# define NONLIN_EOS",
        "# define SPLIT_EOS",
        "# define LMD_MIXING",
        "# define LMD_KPP",
        "# define LMD_BKPP",
        "# define LMD_NONLOCAL",
        "# define LMD_RIMIX",
        "# define LMD_CONVEC",
        "# define MASKING",
    ]
    if scheme == "legacy_iso":
        lines.append("# define ADV_ISONEUTRAL")
    elif scheme == "nonlocal":
        lines.append("# define ADV_ISONEUTRAL")
        lines.append("# define REDI_NONLOCAL")
        lines.append("# define REDI_NONLOCAL_GSTAR 1.0e-4")
        if no_sfb:
            lines.append("# define REDI_NONLOCAL_NO_SFB")
    elif scheme == "up3":
        pass
    else:
        raise ValueError(scheme)
    lines += ["#endif", '#include "set_global_definitions.h"']
    with open(os.path.join(HERE, "cppdefs.opt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_in(tag, ntimes=9600, dt=90.0):
    # 9600 * 90 s = 864000 s = 10.0 days
    txt = f"""title:
   Realistic Eddy-Resolving Shelf-Slope Twin ({tag})

time_stepping: NTIMES   dt[sec]  NDTFAST  NINFO
               {ntimes}   {dt}      60     480

S-coord: THETA_S,   THETA_B,    hc (m)
          6.0D0       2.0D0      50.0D0

forcing: filename

initial: NRREC  filename
          0
      none

output_root_name:
      {tag}

rho0:
      1027.4

vertical_mixing:  Akv  Akt1  Akt2
                  1.0e-4  1.0e-5  1.0e-5

bottom_drag:     RDRG [m/s],  RDRG2,  Zob [m],  Cdb_min, Cdb_max
                  0.E-4       1.5E-3   1.E-2     1.E-4    1.E-2

lin_rho_eos:  Tcoef    T0    Scoef   S0
              0.20   10.0   0.78   34.5
"""
    with open(os.path.join(HERE, f"{tag}.in"), "w") as f:
        f.write(txt)


def build_all():
    write_param(8, 4)
    for tag, scheme, no_sfb in RUNS:
        print(f"Building eddy_twin {tag} (128x96x60, 8x4=32 ranks)...", flush=True)
        write_cppdefs(scheme, no_sfb)
        write_in(tag)
        subprocess.run(["make", "compile_clean"], cwd=HERE, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        res = subprocess.run(["make"], cwd=HERE, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-1500:])
            print(res.stderr[-1500:])
            raise RuntimeError(f"Build failed for {tag}")
        os.replace(os.path.join(HERE, "roms"), os.path.join(HERE, f"roms_{tag}"))

    lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=redi_eddy_twin",
        f"#SBATCH --output={HERE}/slurm_eddy_twin.out",
        "#SBATCH --partition=shared",
        "#SBATCH --account=cla181",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=32",
        "#SBATCH --mem=48G",
        "#SBATCH -t 00:45:00",
        "",
        "set -euo pipefail",
        "export MV2_USE_RDMA_CM=0",
        "export MV2_IBA_HCA=mlx5_2",
        "export MV2_DEFAULT_PORT=1",
        "module purge",
        "module load slurm",
        "module load cpu/0.15.4 intel/19.1.1.217 mvapich2/2.3.4",
        "module load netcdf-c/4.7.4 netcdf-fortran/4.5.3",
        f"cd {HERE}",
        "rm -f *_his*.nc *.log timing.txt",
    ]
    for tag, _, _ in RUNS:
        lines += [
            f"echo '=== Running {tag} (32 ranks, 10 days) ==='",
            "T0=$(date +%s.%N)",
            f"srun --mpi=pmi2 -n 32 ./roms_{tag} {tag}.in > {tag}.log 2>&1",
            "T1=$(date +%s.%N)",
            f"WALL=$(python3 -c \"print(f'{{$T1 - $T0:.2f}}')\" 2>/dev/null || echo 0)",
            f"python3 -c \"print('{tag}', round($T1 - $T0, 2))\" >> timing.txt",
            f"echo 'Finished {tag}'",
            f"~/bin/ncjoin -d {tag}_his.20000101000000.*.nc",
        ]
    lines.append("echo '=== ALL 4 EDDY TWINS COMPLETE ==='")
    sh_path = os.path.join(HERE, "submit_eddy_twin.sh")
    with open(sh_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(sh_path, 0o755)
    print(f"Wrote {sh_path}")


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


def highpass_2dx_periodic_x(A):
    """Horizontal 2*dx second-difference RMS (periodic in x, interior in y)."""
    d2x = 0.25 * (np.roll(A, -1, axis=-1) - 2.0 * A + np.roll(A, 1, axis=-1))[:, 3:-3, :]
    d2y = 0.25 * (A[:, 4:-2, :] - 2.0 * A[:, 3:-3, :] + A[:, 2:-4, :])
    return float(np.sqrt(np.mean(d2x ** 2 + d2y ** 2)))


def analyze_all():
    timings = {}
    tfile = os.path.join(HERE, "timing.txt")
    if os.path.exists(tfile):
        with open(tfile) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    timings[parts[0]] = float(parts[1])

    results = {}
    print("\n" + "=" * 116)
    print("REALISTIC EDDY-RESOLVING SHELF-SLOPE JET TWIN (128x96x60, 10 days, 32 MPI ranks, SPLIT_EOS + LMD_KPP)")
    print("=" * 116)
    print(f"{'scheme':>12s} | {'p_iso leak':>10s} {'slope leak':>10s} {'p_iso varR':>10s} | "
          f"{'T hp_int':>9s} {'T hp_top':>9s} {'rho hp':>9s} | "
          f"{'p_sp ovr':>8s} {'EKE':>8s} {'wmax':>8s} | {'wall(s)':>7s}")
    print("-" * 116)

    for tag, _, _ in RUNS:
        nc_path = os.path.join(HERE, f"{tag}_his.20000101000000.nc")
        log_path = os.path.join(HERE, f"{tag}.log")
        rx0, rx1, wall_log = 0.0, 0.0, 0.0
        if os.path.exists(log_path):
            txt = open(log_path).read()
            m = re.search(r"rx0\s*=\s*([0-9.eE+-]+)\s+rx1\s*=\s*([0-9.eE+-]+)", txt)
            if m:
                rx0, rx1 = float(m.group(1)), float(m.group(2))
            mt = re.search(r"MPI_run_time\s*=\s*([0-9.eE+-]+)", txt)
            if mt:
                wall_log = float(mt.group(1))

        with Dataset(nc_path) as ds:
            # Strip 1-cell south/north wall ghosts (y=0, y=-1)
            T0 = np.asarray(ds.variables["temp"][0, :, 1:-1, :], dtype=np.float64)
            Tf = np.asarray(ds.variables["temp"][-1, :, 1:-1, :], dtype=np.float64)
            S0 = np.asarray(ds.variables["salt"][0, :, 1:-1, :], dtype=np.float64)
            Sf = np.asarray(ds.variables["salt"][-1, :, 1:-1, :], dtype=np.float64)
            P1_0 = np.asarray(ds.variables["p_iso"][0, :, 1:-1, :], dtype=np.float64)
            P1_f = np.asarray(ds.variables["p_iso"][-1, :, 1:-1, :], dtype=np.float64)
            P2_0 = np.asarray(ds.variables["p_sp"][0, :, 1:-1, :], dtype=np.float64)
            P2_f = np.asarray(ds.variables["p_sp"][-1, :, 1:-1, :], dtype=np.float64)
            u = np.asarray(ds.variables["u"][-1, :, 1:-1, :], dtype=np.float64)
            v = np.asarray(ds.variables["v"][-1, :, 1:-1, :], dtype=np.float64)
            w = np.asarray(ds.variables["w"][-1, :, 1:-1, :], dtype=np.float64)
            nt_out = len(ds.variables["ocean_time"][:])
            t_days = float(ds.variables["ocean_time"][-1]) / 86400.0

        N, Ny, Nx = Tf.shape
        sigf = sigma0_jm95(Tf, Sf)
        P1_ideal = np.exp(-((sigf - 26.55) / 0.38) ** 2)

        # Direct diapycnal leakage diagnostic: RMS |p_iso - f(sigma_0)| in interior pycnocline
        # (exclude top 10 ML levels and bottom 3 BBL levels so we measure interior/slope numerical mixing)
        sl_int = slice(3, N - 10)
        leak_all = float(np.sqrt(np.mean((P1_f[sl_int] - P1_ideal[sl_int]) ** 2)))
        # Specifically over the steep continental slope band (j = 20..52 -> y = 20..52 km)
        leak_slope = float(np.sqrt(np.mean((P1_f[sl_int, 20:52, :] - P1_ideal[sl_int, 20:52, :]) ** 2)))
        # Retention of p_iso variance in pycnocline
        var_ratio = float(np.var(P1_f[sl_int]) / max(1e-30, np.var(P1_0[sl_int])))

        # Grid-scale 2*dx noise (interior vs surface ML)
        T_hp_int = highpass_2dx_periodic_x(Tf[4:N - 10])
        T_hp_top = highpass_2dx_periodic_x(Tf[N - 8:])
        rho_hp_int = highpass_2dx_periodic_x(sigf[4:N - 10])

        # Passive spice dye overshoot & eddy kinetic energy (v^2 + (u - <u>_x)^2)/2
        p2_ovr = float(max(0.0, P2_0.min() - P2_f.min(), P2_f.max() - P2_0.max()))
        u_eddy = u - np.mean(u, axis=-1, keepdims=True)
        v_eddy = v - np.mean(v, axis=-1, keepdims=True)
        eke = float(0.5 * (np.mean(u_eddy ** 2) + np.mean(v_eddy ** 2)))
        wmax = float(np.max(np.abs(w)))
        wall = wall_log if wall_log > 0.0 else timings.get(tag, 0.0)

        # Also water-mass preservation: temperature/salinity overshoot
        T_ovr = float(max(0.0, T0.min() - Tf.min(), Tf.max() - T0.max()))
        S_ovr = float(max(0.0, S0.min() - Sf.min(), Sf.max() - S0.max()))

        results[tag] = {
            "days": t_days, "nt_out": nt_out, "rx0": rx0, "rx1": rx1,
            "p_iso_leak_int": leak_all,
            "p_iso_leak_slope": leak_slope,
            "p_iso_var_ratio": var_ratio,
            "T_hp_int": T_hp_int,
            "T_hp_top": T_hp_top,
            "rho_hp_int": rho_hp_int,
            "p_sp_ovr": p2_ovr,
            "T_ovr": T_ovr,
            "S_ovr": S_ovr,
            "eke": eke,
            "wmax": wmax,
            "wall_s": wall,
        }
        print(f"{tag:>12s} | {leak_all:10.5f} {leak_slope:10.5f} {var_ratio:10.5f} | "
              f"{T_hp_int:9.5f} {T_hp_top:9.5f} {rho_hp_int:9.5f} | "
              f"{p2_ovr:8.5f} {eke:8.5f} {wmax:8.5f} | {wall:7.2f}")

    print(f"\nGrid stiffness: rx0 = {rx0:.4f}, rx1 = {rx1:.3f}; integration = {t_days:.1f} days")
    out_path = os.path.join(HERE, "eddy_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_all()
    elif cmd == "analyze":
        analyze_all()
    else:
        raise ValueError(cmd)
