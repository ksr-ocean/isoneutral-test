# UCLA-ROMS `REDI_NONLOCAL` Kernel & 3D Model Twins

**Start here:** read [**`CODE_WALKTHROUGH.md`**](CODE_WALKTHROUGH.md) for a pedagogical walkthrough of the Fortran implementation, explaining how the nonlocal formulation avoids the C-grid staggered-gradient (`1/rho_z`), slope-averaging, and `1/(1+S^2)` pitfalls of legacy `step3d_t_ISO.F`.

## Contents

- [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md) — Pedagogical walkthrough anchored to exact line numbers in `src/`
- [`src/redi_nonlocal_mod.F`](src/redi_nonlocal_mod.F) — Core `O(N)` column/face kernel (`nonlocal_col_geom`, `nonlocal_search_dir`, `nonlocal_face_weights`, `nonlocal_face_apply`)
- [`src/step3d_t_NONLOCAL.F`](src/step3d_t_NONLOCAL.F) — Drop-in UCLA-ROMS `step3d_t` driver (`#ifdef REDI_NONLOCAL`)
- [`src/step3d_t_ISO.diff`](src/step3d_t_ISO.diff) — 1-line `#ifdef` guard leaving legacy `ADV_ISONEUTRAL` untouched
- [`fortran_oracle/`](fortran_oracle/) — Standalone 3D `SPLIT_EOS` Fortran-vs-Python oracle (`verify_fortran_oracle.py`, `test_driver.F`) and 600-case `O(N)` exactness/speed benchmark (`bench_on.F`)
- [`twin_case/`](twin_case/) — `64x32x32` steep seamount (`rx1 = 5.23`) active-tracer noise twins (`C1`–`C3`) + `stepC_results.json`
- [`mpi_tile_test/`](mpi_tile_test/) — Multi-rank MPI tile-invariance configs (`1x1/2x2/4x2` masked island & `2x1/2x2/4x2` `EW_PERIODIC`) + `mpi_tile_results.json`
- [`eddy_twin/`](eddy_twin/) — 10-day 32-rank `128x96x60` eddy-resolving shelf-slope baroclinic jet twins (`rx0 = 0.061`, `rx1 = 3.79`) + `eddy_results.json`
