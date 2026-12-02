"""Build, submit on SLURM, and verify multi-rank MPI tile invariance for REDI_NONLOCAL.

Tests two full-physics 3D SPLIT_EOS + LMD_KPP + LMD_BKPP + REDI_NONLOCAL cases:
  M1: Closed-wall 64x32x32 basin with steep seamount (rx1=5.23) + masked island
      straddling the MPI seam: NP = 1x1 vs 2x2 vs 4x2 (60 steps, dt=30s).
  M2: EW_PERIODIC 64x32x32 channel with steep seamount (rx1=5.23) testing both
      interior and periodic wraparound MPI seams: NP = 2x1 vs 2x2 vs 4x2.

Usage:
  python run_mpi_tile_test.py build    # compile all 6 executables & write SLURM script
  python run_mpi_tile_test.py verify   # verify joined NetCDF outputs bit-for-bit
"""
import glob
import json
import os
import subprocess
import sys
import numpy as np
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))

CASES = [
    # (tag, np_xi, np_eta, ew_periodic, island)
    ("m1_1x1", 1, 1, False, True),
    ("m1_2x2", 2, 2, False, True),
    ("m1_4x2", 4, 2, False, True),
    ("m2_2x1", 2, 1, True,  False),
    ("m2_2x2", 2, 2, True,  False),
    ("m2_4x2", 4, 2, True,  False),
]


def write_param(np_xi, np_eta):
    txt = f"""      integer, parameter :: LLm=64, MMm=32, N=32
      integer, parameter :: NP_XI={np_xi}, NP_ETA={np_eta}
      integer, parameter :: NSUB_X=1, NSUB_E=1
      integer, parameter :: nt_passive=0
      integer, parameter :: nt=2
      real,    parameter :: HD=500.
"""
    with open(os.path.join(HERE, "param.opt"), "w") as f:
        f.write(txt)


def write_cppdefs(ew_periodic, island):
    lines = [
        "#define REDI_MPI_TILE_TEST",
        "#if defined REDI_MPI_TILE_TEST",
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
        "# define MASKING",
        "# define SALINITY",
        "# define NONLIN_EOS",
        "# define SPLIT_EOS",
        "# define LMD_MIXING",
        "# define LMD_KPP",
        "# define LMD_BKPP",
        "# define LMD_NONLOCAL",
        "# define LMD_RIMIX",
        "# define LMD_CONVEC",
        "# define ADV_ISONEUTRAL",
        "# define REDI_NONLOCAL",
    ]
    if ew_periodic:
        lines.append("# define EW_PERIODIC")
    if island:
        lines.append("# define TEST_ISLAND")
    lines += ["#endif", '#include "set_global_definitions.h"']
    with open(os.path.join(HERE, "cppdefs.opt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_in(tag, ntimes=60, dt=30.0):
    txt = f"""title:
   REDI_NONLOCAL MPI Tile Invariance ({tag})

time_stepping: NTIMES   dt[sec]  NDTFAST  NINFO
               {ntimes}   {dt}      50     20

S-coord: THETA_S,   THETA_B,    hc (m)
          6.0D0       2.0D0      25.0D0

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
                  0.E-4       1.0E-3   1.E-2     1.E-4    1.E-2

lin_rho_eos:  Tcoef    T0    Scoef   S0
              0.20   10.0   0.78   34.5
"""
    with open(os.path.join(HERE, f"{tag}.in"), "w") as f:
        f.write(txt)


def build_all():
    for tag, npx, npe, ewp, isl in CASES:
        print(f"Building {tag} (NP={npx}x{npe}, ewp={ewp}, island={isl})...", flush=True)
        write_param(npx, npe)
        write_cppdefs(ewp, isl)
        write_in(tag)
        subprocess.run(["make", "compile_clean"], cwd=HERE, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        res = subprocess.run(["make"], cwd=HERE, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-1500:])
            print(res.stderr[-1500:])
            raise RuntimeError(f"Build failed for {tag}")
        os.replace(os.path.join(HERE, "roms"), os.path.join(HERE, f"roms_{tag}"))

    # Write SLURM job script
    lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=redi_mpi_tile",
        f"#SBATCH --output={HERE}/slurm_mpi_tile.out",
        "#SBATCH --partition=shared",
        "#SBATCH --account=cla181",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=8",
        "#SBATCH --mem=16G",
        "#SBATCH -t 00:15:00",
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
        "rm -f m1_*_his*.nc m2_*_his*.nc m1_*.log m2_*.log",
    ]
    for tag, npx, npe, _, _ in CASES:
        np_tot = npx * npe
        lines.append(f"echo '=== Running {tag} (np={np_tot}) ==='")
        lines.append(f"srun --mpi=pmi2 -n {np_tot} ./roms_{tag} {tag}.in > {tag}.log 2>&1")
        if np_tot > 1:
            lines.append(f"~/bin/ncjoin -d {tag}_his.20000101000000.*.nc")
    lines.append("echo '=== ALL 6 MPI TILE RUNS COMPLETE ==='")
    sh_path = os.path.join(HERE, "submit_mpi_tile.sh")
    with open(sh_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(sh_path, 0o755)
    print(f"Wrote {sh_path}")


def find_his(tag):
    joined = os.path.join(HERE, f"{tag}_his.20000101000000.nc")
    if os.path.exists(joined):
        return joined
    single = os.path.join(HERE, f"{tag}_his.20000101000000.0.nc")
    if os.path.exists(single):
        return single
    cands = sorted(glob.glob(os.path.join(HERE, f"{tag}_his*.nc")))
    if not cands:
        raise FileNotFoundError(f"No history file found for {tag}")
    return cands[0]


def compare_pair(tag_ref, tag_cmp):
    f_ref = find_his(tag_ref)
    f_cmp = find_his(tag_cmp)
    out = {}
    with Dataset(f_ref) as a, Dataset(f_cmp) as b:
        for var in ["temp", "salt", "u", "v", "zeta"]:
            va = np.asarray(a.variables[var][-1], dtype=np.float64)
            vb = np.asarray(b.variables[var][-1], dtype=np.float64)
            assert va.shape == vb.shape, f"Shape mismatch for {var}: {va.shape} vs {vb.shape}"
            assert np.all(np.isfinite(va)) and np.all(np.isfinite(vb)), f"Non-finite in {var}"
            diff = float(np.max(np.abs(va - vb)))
            rel = diff / max(1e-30, float(np.max(np.abs(va))))
            out[var] = {"max_abs": diff, "max_rel": rel}
    return out


def verify_all():
    results = {}
    pairs = [
        ("m1_1x1", "m1_2x2"),
        ("m1_1x1", "m1_4x2"),
        ("m2_2x1", "m2_2x2"),
        ("m2_2x1", "m2_4x2"),
    ]
    all_ok = True
    for a, b in pairs:
        res = compare_pair(a, b)
        results[f"{a}_vs_{b}"] = res
        line = "  ".join(f"{k}={v['max_abs']:.2e}(rel {v['max_rel']:.2e})" for k, v in res.items())
        print(f"[MPI TILE] {a} vs {b}: {line}")
        for k, v in res.items():
            # UCLA-ROMS history NetCDF stores fields as float32 (eps=1.19e-7);
            # require < 1e-8 relative diff (< 0.1 float32 ULP) and exact 0 for T/S.
            if k in ("temp", "salt", "zeta") and v["max_abs"] > 0.0:
                all_ok = False
            if v["max_rel"] > 1e-8:
                all_ok = False
    with open(os.path.join(HERE, "mpi_tile_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    assert all_ok, "MPI tile invariance tolerance exceeded!"
    print("ALL 4 MULTI-RANK MPI TILE-INVARIANCE CHECKS PASSED!")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_all()
    elif cmd == "verify":
        verify_all()
    else:
        raise ValueError(cmd)
