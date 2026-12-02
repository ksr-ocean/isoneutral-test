# Nonlocal Neutral (Exact-Redi) Diffusion for Terrain-Following Ocean Models

Self-contained Python prototypes, verification gates, advection experiments, and pedagogical/technical LaTeX documentation for a **symmetric, negative-semidefinite, conservative nonlocal isoneutral diffusion operator** designed for terrain-following ($\sigma / s$-coordinate) ocean models (UCLA-ROMS).

Unlike local switching-triad schemes—which lose stability or clip heavily once the grid slope ratio $r = S\,\Delta x / H_z > 1$ over steep bathymetry or sharp fronts—the nonlocal stencil re-brackets each neutral path onto the exact density-matching levels of the adjacent column. This preserves exact discrete symmetry ($V L = (V L)^T \preceq 0$), conservation, variance dissipation for both Laplacian ($L$) and biharmonic ($-L^2$) passes, and bounded stiffness $\lambda_{\max}\Delta x^2/\kappa \lesssim 4$–$5$ at arbitrary slope ratios $r \gg 1$ with no slope limiter and no `STABILIZE` vertical floor.

---

## Suggested Reading Order (For Collaborators)

1. **Start here — Finite-Volume Pedagogical Primer (6 pages, 3 TikZ figures):**
   - [`notes/nonlocal_finite_volume_primer.pdf`](notes/nonlocal_finite_volume_primer.pdf) ([`.tex`](notes/nonlocal_finite_volume_primer.tex))
   - Derives the operator forward from standard C-grid finite-volume face fluxes `(FX, FSC)` and chain-rule isopycnal gradients, showing why nonlocal vertical landing is required when $r > 1$, how symmetry guarantees variance dissipation, and why the path-sum formulation is algebraically identical to standard telescoping C-grid flux divergence (`2.1e-16`).
2. **Slide Deck — From Triads to Nonlocal Paths (Beamer):**
   - [`slides/nonlocal_redi_primer.pdf`](slides/nonlocal_redi_primer.pdf) ([`.tex`](slides/nonlocal_redi_primer.tex), [`primer_bridge.tex`](slides/primer_bridge.tex))
   - Includes a step-by-step visual bridge from local triads $\to$ switching triads $\to$ nonlocal neutral paths, plus figures across all design milestones.
   - Background on why local triad fixes fail at finite slope: [`slides/redi_reassessment.pdf`](slides/redi_reassessment.pdf) ([`.tex`](slides/redi_reassessment.tex)).
3. **Full Technical Reference & Derivations (44 pages, 13 figures):**
   - [`notes/nonlocal_redi_review.pdf`](notes/nonlocal_redi_review.pdf) ([`.tex`](notes/nonlocal_redi_review.tex)) and [`notes/math_supplement.md`](notes/math_supplement.md)
   - Complete derivation of merged-node harmonic trapezoid weights, the receiving-capped end term (`v4`), density-tie continuity, the stratification-driven mixed-layer blend (`N1a`), calibrated along-sigma rules (`bilinear`, `half`, `max`), and known mathematical limits.
4. **UCLA-ROMS Fortran Kernel Walkthrough & 3D Model Results (GitHub-native Markdown + Figures):**
   - [**`roms/CODE_WALKTHROUGH.md`**](roms/CODE_WALKTHROUGH.md)
   - Pedagogical line-by-line walkthrough of [`roms/src/redi_nonlocal_mod.F`](roms/src/redi_nonlocal_mod.F) and [`roms/src/step3d_t_NONLOCAL.F`](roms/src/step3d_t_NONLOCAL.F), showing how nonlocal neutral paths bypass legacy C-grid `1/rho_z` inversions, slope clipping, and 4-point `1/(1+S^2)` averaging—followed by 4 figures from the 10-day `128x96x60` UCLA-ROMS shelf-slope eddy twins.

---

## Repository Layout

```text
.
├── proto2d/                  # 2D x-z nonlocal operator, gates G1-G16, Step A advection, mutation tests
│   ├── redi2d.py             # Core 2D nonlocal operator (matrix + plain-loop flux reference)
│   ├── test_gates.py         # Full 2D verification suite: G1-G16
│   ├── stepA_advection.py    # 2D C4/UP3 LF-AM3 advection + biharmonic experiments (A1-A3)
│   ├── stepA_results.json    # Saved Step A quantitative results
│   └── mutation_test.py      # 30 deliberate mutants checking gate sensitivity
├── proto3d/                  # 3D L_x + L_y operator, gates G3D-1..G3D-7, nonlinear SPLIT_EOS
│   ├── redi3d.py             # 3D wet-face L_x + L_y operator + 2-point halo tiled biharmonic
│   ├── test_gates_3d.py      # 3D verification suite: G3D-1 to G3D-7
│   └── eos_nonlin.py         # Midpoint-depth Jackett-McDougall SPLIT_EOS matching & EOS-1..EOS-5
├── notes/                    # LaTeX primers, full technical review, figure scripts
│   ├── nonlocal_finite_volume_primer.{tex,pdf}
│   ├── nonlocal_redi_review.{tex,pdf}
│   ├── math_supplement.md
│   ├── make_figs.py          # Regenerates all 13 PDF figures in notes/figs/
│   ├── figs/                 # Compiled PDF figures + manifest.txt
│   └── bridge/               # Script reproducing triad-vs-path bridge numbers
├── slides/                   # Beamer presentations + slide figures
│   ├── nonlocal_redi_primer.{tex,pdf}
│   ├── primer_bridge.tex
│   ├── redi_reassessment.{tex,pdf}
│   └── figs_redi_nonlocal/
└── roms/                     # UCLA-ROMS O(N) Fortran kernel, walkthrough, oracle & 3D twins
    ├── CODE_WALKTHROUGH.md   # Pedagogical walkthrough + 4 inline geometry/results figures
    ├── src/                  # redi_nonlocal_mod.F, step3d_t_NONLOCAL.F, step3d_t_ISO.diff
    ├── figs/                 # Walkthrough PNG figures + make_walkthrough_figs.py
    ├── fortran_oracle/       # 3D SPLIT_EOS Fortran-vs-Python oracle & 600-case O(N) benchmark
    ├── twin_case/            # Steep-seamount active-tracer twins (C1-C3) + JSON results
    ├── mpi_tile_test/        # Multi-rank MPI tile-invariance tests (1x1/2x2/4x2) + JSON
    └── eddy_twin/            # 10-day 32-rank 128x96x60 shelf-slope eddy twins + JSON
```

---

## Quickstart: Running the Python Test Suites

Install dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Run the verification suites (every test exits `0` on full pass):

```bash
# 1. 2D verification gates G1-G16 (structure, stiffness, convergence, continuity, blend, fallback)
python proto2d/test_gates.py

# 2. 2D advection + nonlocal biharmonic experiments (A1: LF-AM3 stability; A2: ML front; A3: outcrops)
python proto2d/stepA_advection.py

# 3. 3D L_x + L_y gates G3D-1 to G3D-7 (land mask, 2-pt halo tile invariance, 45-deg cross term, resolvent)
python proto3d/test_gates_3d.py

# 4. Nonlinear SPLIT_EOS neutral matching gates EOS-1 to EOS-5 (thermobaric symmetry, ties, 3500 m spice front)
python proto3d/eos_nonlin.py

# 5. Optional: regenerate figures for the review note
python notes/make_figs.py
```

---

## Summary of Verified Properties (28 Python Gates)

| Suite | Script | Gates | Key Verified Results |
|---|---|---|---|
| **2D Operator & Blend** | `proto2d/test_gates.py` | `G1`–`G16` (16/16) | Loop = matrix (`~3e-16`); exact symmetry, NSD, conservation, `T = a + b*rho` null space; $\lambda\Delta x^2/\kappa \in [2.9, 4.0]$ up to $r = 20$ (vs $1633$ for unlimited triads); 2nd-order planar & biharmonic resolvent convergence; continuous across density ties & static instability; weak-layer sensitivity bounded; half-budget surface-only outcrop fallback (`lam = 3.45`, zero bottom leakage). |
| **2D Advection Coupling** | `proto2d/stepA_advection.py` | `A1`–`A3` | Stable LF-AM3 at `CFL = 0.5` across $r = 0.5\text{–}10.5$ with no `STABILIZE` (clipped triads blow up for $r \ge 1.5$); ~2.8x lower stratified front error than UP3 with zero overshoot; compares all 3 calibrated mixed-layer rules (`bilinear`, `half`, `max`) and validates half-budget surface fallback on stagnant/sloshing outcrops. |
| **3D $L_x + L_y$ Operator** | `proto3d/test_gates_3d.py` | `G3D-1`–`G3D-7` (7/7) | Complex land masks clean; exact 2-point Manhattan halo (`|di|+|dj| <= 2`, zero inter-pass exchange) tile invariance (`<= 3.4e-16` with NaN outer corners); 45° omitted $O(S_x S_y)$ cross term is `0.005%` at $S=0.01$ and `0.50%` at $S=0.10$; 3D biharmonic resolvent order `1.99`. |
| **Nonlinear `SPLIT_EOS`** | `proto3d/eos_nonlin.py` | `EOS-1`–`EOS-5` (5/5) | Antisymmetric midpoint-depth neutral comparison $M(k_L, k_R)$ using Jackett–McDougall `rho1, qp1`; 4000 m thermobaric symmetry `1.1e-17`; 3100 m tie continuity `3.5e-4 -> 3.5e-10`; 3500 m spice-front landing error **`1.20 m`** vs **`475.0 m`** for $\sigma_0$. |

---

## UCLA-ROMS Fortran Kernel & 3D Model Validation (`roms/`)

See [**`roms/CODE_WALKTHROUGH.md`**](roms/CODE_WALKTHROUGH.md) for the full pedagogical code walkthrough and figures:
- **3D Fortran-vs-Python Oracle:** `python roms/fortran_oracle/verify_fortran_oracle.py` — 6/6 thermobaric `SPLIT_EOS` checks pass to **`1.6e-16`–`5.1e-16`**.
- **Exact `O(N)` Search:** 600/600 adversarial cases match `O(N^2)` to **`0.0000E+00`** (`-fp-model precise`); `2.12x` speedup at `N = 64`, `3.10x` at `N = 100`.
- **SLURM Multi-Rank MPI Tile Invariance:** `temp`, `salt`, `zeta` bit-exact **`0.00e+00`** across `1x1/2x2/4x2` masked-island and `2x1/2x2/4x2` `EW_PERIODIC` decompositions.
- **10-Day Eddy-Resolving Shelf-Slope Twins (`128x96x60`, 32 ranks, `rx1 = 3.79`):** `nl_half_sf` runs at **`1.17x`** `legacy_iso` (`302.1 s` vs `257.2 s`), cuts pycnocline `p_iso` variance loss **35% vs `UP3`** and **17% vs `legacy_iso`**, and cuts surface-outcrop `T` overshoot **3.2x** vs zero-flux (`0.191 °C` vs `0.608 °C`).
