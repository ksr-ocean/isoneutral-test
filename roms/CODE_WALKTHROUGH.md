# Pedagogical Code Walkthrough: `REDI_NONLOCAL` in UCLA-ROMS

This document walks through the UCLA-ROMS Fortran implementation of the nonlocal neutral (exact-Redi) biharmonic diffusion operator—[`src/redi_nonlocal_mod.F`](src/redi_nonlocal_mod.F) and [`src/step3d_t_NONLOCAL.F`](src/step3d_t_NONLOCAL.F)—from a finite-volume C-grid perspective.

The central goal is to explain **not only what each subroutine computes, but why the C-grid / Redi-tensor pathologies of the legacy local-triad kernel (`step3d_t_ISO.F`) vanish here without ad-hoc slope limiters, `1/rho_z` floors, or four-point tensor averages.**

---

## 1. Why the Old ROMS Redi Tensor Is a C-Grid Minefield (and How Nonlocal Paths Bypass It)

In the continuum, the exact Redi (1982) isoneutral diffusion flux is

$$\mathbf{F} = -\kappa\, \mathbf{P}\, \nabla T, \qquad \mathbf{P} = \mathbf{I} - \hat{\mathbf{n}}\hat{\mathbf{n}}^T,$$

where $\hat{\mathbf{n}} = \nabla\rho / |\nabla\rho|$ is the unit normal to an isopycnal. Written in terms of isopycnal slopes $S_x = -\rho_x/\rho_z$ and $S_y = -\rho_y/\rho_z$ with $\alpha = (1 + S_x^2 + S_y^2)^{-1}$, the projector becomes

$$\mathbf{P} = \frac{1}{1 + S_x^2 + S_y^2} \begin{pmatrix} 1 + S_y^2 & -S_x S_y & S_x \\ -S_x S_y & 1 + S_x^2 & S_y \\ S_x & S_y & S_x^2 + S_y^2 \end{pmatrix}.$$

Trying to discretize this matrix directly on a terrain-following C-grid (`step3d_t_ISO.F`) immediately runs into **five interlocking traps**:

| C-grid / Redi-tensor trap in legacy `step3d_t_ISO.F` | Why it breaks | How `REDI_NONLOCAL` eliminates it |
|---|---|---|
| **1. Staggered-grid mismatch between $\rho_x$ and $\rho_z$** | Horizontal differences `dRdx` live at `(U, rho_z)` points while vertical differences `dRdz` live at `(rho_h, W)` points. Forming $S = -\rho_x/\rho_z$ forces combining values from different grid locations across four triad corners. | **Never forms $S = -\rho_x/\rho_z$ or `idRz = 1/dRdz` anywhere.** Instead, it directly finds the landing height $z_{\text{land}}$ in the adjacent column where $\rho_R(z_{\text{land}}) = \rho_L(k)$ by piecewise-linear root-finding in density. |
| **2. Inverting $\rho_z \to 0$ (`1/dRdz` blowup & floors)** | In mixed layers or weak stratification, $\rho_z \to 0$ blows up `1/dRdz`. Clipping `dRdz` or limiting $S$ (`ALPHA_MAX = 2`) destroys the exact neutral null space $L(\rho) = 0$ and injects huge spurious diapycnal mixing whenever grid slope ratio $r = S\,\Delta x / H_z > 1$. | Uses a **stratification confidence $\theta \in [0, 1]$** computed from the *uninverted* adiabatic gradient $\Delta\rho_{\text{ad}}/\Delta z$. Where $\Delta\rho_{\text{ad}} \to 0$, $\theta \to 0$ smoothly multiplies the entire path conductance $w_p \to 0$ *before* any small denominator can act, while keeping $E\rho \equiv 0$ exact everywhere $\theta > 0$. |
| **3. Four-point averaging of $\alpha = (1+S^2)^{-1}$ and $S^2$** | In `step3d_t_ISO.F`, horizontal (`FX`) and vertical (`FSC`) fluxes sit on different faces and average slopes/denominators differently across triads. The discrete matrix no longer factorizes as $-\mathbf{E}^T \mathbf{W} \mathbf{E}$, breaking symmetry ($VL \ne (VL)^T$) and allowing positive eigenvalues (variance growth), which forces an artificial `STABILIZE` vertical `Akz` floor. | Every neutral path $p$ has **one unambiguous scalar residual** $e_p = c_1 T_{b_1} + c_2 T_{b_2} - T_a$ and **one unambiguous physical slope** $S_p = (z_{\text{land}} - z_{\text{launch}})/\Delta x_f$. Its exact Redi factor $\alpha_p = (1 + S_p^2)^{-1}$ is simply a positive scalar multiplying $w_p e_p^2$ in one discrete energy functional $\Phi = \frac{1}{2}\sum_p w_p e_p^2$. Zero 4-point averaging; exact $VL = (VL)^T \preceq 0$ by construction. |
| **4. Extrapolation instability when $r = S\,\Delta x / H_z > 1$** | A local switching triad fixes the vertical bracket to `k` and `k+1`, so when the isopycnal crosses more than one vertical cell across a single $\Delta x$, the weight $r > 1$ extrapolates and the spectral radius grows like $O(r^2)$ (exceeding $1600\,\kappa/\Delta x^2$ at $r = 20$). | The search re-brackets onto whichever `[m, m+1]` pair in the neighbor column actually brackets $\rho_L(k)$, so the interpolation weights always stay convex: $c_1, c_2 \in [0, 1]$, $c_1 + c_2 = 1$. Eigenvalues stay bounded ($\lambda_{\max}\Delta x^2/\kappa \lesssim 4$–$5$) for *any* $r$, with **no slope limiter** and **no `STABILIZE`**. |
| **5. The 3D $S_x S_y$ cross term & common $(1+S_x^2+S_y^2)^{-1}$** | Combining $x$- and $y$-paths into a discrete 3D corner square introduces a jump discontinuity at density ties and fails to reduce cleanly to 2D when one directional partner outcrops (tested in `notes/nonlocal_redi_review.pdf` §6). | `step3d_t_NONLOCAL.F` uses the directional sum **$L_{3\text{D}} = L_x + L_y$**, with $\alpha_x = (1 + S_x^2)^{-1}$ on U-faces and $\alpha_y = (1 + S_y^2)^{-1}$ on V-faces. This preserves exact symmetry, tie continuity, and 2-point halo tile invariance; the omitted $O(S_x S_y)$ term is `0.005%` at $S = 0.01$ and `0.50%` at $S = 0.10$ even in the worst-case 45° orientation (`G3D-5`). |

> **Key mental shift:** Instead of computing a rotated tensor $\mathbf{P}$ on staggered points and hoping the horizontal and vertical flux divergences cancel along isopycnals, we **build the discrete dissipation functional directly from neutral column-to-column tracer differences** $e_p = T(\text{landing}) - T(\text{launch})$:
>
> $$\Phi(T) = \frac{1}{2} \sum_{p} w_p \, e_p^2, \qquad (QT)_i = -\frac{\partial \Phi}{\partial T_i}, \qquad (LT)_i = \frac{(QT)_i}{V_i}.$$
>
> Because every path $p$ connects cells on opposite sides of a U- or V-face, $(QT)$ is **algebraically identical** to the divergence of standard C-grid horizontal and vertical face fluxes `(FX, FSC)` with zero flux through the sea surface and seafloor (proved in [`notes/nonlocal_finite_volume_primer.pdf`](../notes/nonlocal_finite_volume_primer.pdf), verified to `2.1e-16`), while guaranteeing by construction:
> - **Exact conservation:** $\sum_i (QT)_i = 0$
> - **Exact symmetry & variance dissipation:** $T^T V L T = -\sum_p w_p e_p^2 \le 0$ and for the biharmonic pass $T^T V (-L^2) T = -\|LT\|_V^2 \le 0$
> - **Exact neutral null space:** whenever $T = a + b\,\rho$ in stratified water, $e_p \equiv 0 \implies LT \equiv 0$.

![C-grid local triads vs nonlocal neutral stencil and 2-point Manhattan halo](figs/fig1_cgrid_vs_nonlocal.png)
*Figure 1: **(a)** Legacy `step3d_t_ISO.F` computes $\partial_\sigma\rho$ at U-points and $1/\partial_z\rho$ (`idRz`) at W-points, trapping the stencil in `(k, k+1)` where steep isopycnals ($r > 1$) extrapolate or clip at `ALPHA_MAX = 2`. **(b)** `redi_nonlocal_mod.F` matches neutral density directly to find the landing bracket `[m, m+1]` with convex weights $c_l, c_u \in [0, 1]$, a single exact geometric slope $S_p$, and symmetric scatter-gather fluxes. **(c)** The directional $L_x + L_y$ biharmonic stencil touches only the 2-point Manhattan diamond (`|di| + |dj| <= 2`), requiring zero inter-pass MPI exchange.*

---

## 2. Big-Picture Dataflow of One Timestep (`step3d_t_NONLOCAL.F`)

[`step3d_t_nonlocal_tile`](src/step3d_t_NONLOCAL.F#L24-L544) executes one full tracer timestep in four stages:

```mermaid
flowchart TD
    A["Stage 0: 2-pt Manhattan Halo Bounds<br/>(|di| + |dj| <= 2; outer corners untouched)"]
    B["Stage 1: Per-Column Geometry (once/step)<br/>nonlocal_col_geom -> hq, gam=Hz/hq, th"]
    C["Stage 2: Wet U/V Face Weights (once/step)<br/>nonlocal_face_weights -> (b1L, c1L, wL, b1R, c1R, wR, w_sig)"]
    D["Stage 3: Loop over tracers itrc = 1..nt"]
    D1["3a. Centered 4th-order horiz. advection (FX, FE)"]
    D2["3b. Pass 1: LapT = V^-1 Q T(nstp) on |di|+|dj| <= 1"]
    D3["3c. Pass 2: t(nnew) -= dt * V^-1 Q LapT on interior"]
    D4["3d. Vertical advection + surface/KPP forcing + implicit Akv/Akt<br/>(NO STABILIZE Akz!)"]
    E["Stage 4: t3dbc_tile + single halo exchange_xxx"]

    A --> B --> C --> D
    D --> D1 --> D2 --> D3 --> D4 --> E
```

### Why 2 Halo Points Suffice with Zero Inter-Pass MPI Exchange
Look at [`step3d_t_NONLOCAL.F#L101-L168`](src/step3d_t_NONLOCAL.F#L101-L168) and [`#L204-L296`](src/step3d_t_NONLOCAL.F#L204-L296):

- Because `L = L_x + L_y` is purely directional (no diagonal corner couplings!), computing the biharmonic `-L^2(T)` at an interior column `(i, j)` needs `LapT` at `(i, j)` and its 4 cardinal neighbors `(i±1, j)` and `(i, j±1)` (`|di| + |dj| <= 1`).
- Computing `LapT` at those 1-cell halo columns needs `T(nstp)`, `rho1`, `qp1`, `z_r`, `Hz` only at distance `|di| + |dj| <= 2` (the **2-point Manhattan diamond**).
- The 4 outer corner cells of the `(-1:nx+2, -1:ny+2)` halo (`|di| + |dj| > 2`) are **never read**!
- Because UCLA-ROMS already maintains a 2-point halo on `t`, `rho1`, `qp1`, `z_r`, `Hz`, `diff3u`, `diff3v`, both Pass 1 and Pass 2 complete inside the tile with **zero extra MPI communication**. This was proven in both Python (`G3D-4`, outer corners poisoned with `NaN`, max diff `3.4e-16`) and compiled multi-rank MPI UCLA-ROMS (`mpi_tile_test`, `temp`/`salt`/`zeta` diff **`0.00e+00`** across `1x1`, `2x2`, `4x2` and `EW_PERIODIC` `2x1`, `2x2`, `4x2`).

### Why Precomputing Face Weights Once Per Step Matters
Notice the order of loops in [`step3d_t_NONLOCAL.F#L236-L302`](src/step3d_t_NONLOCAL.F#L236-L302):
- Density matching depends only on `(z_w, z_r, Hz, rho1, qp1, diff3u, diff3v)`, **not** on which tracer `itrc` is being diffused or whether we are on Pass 1 (`T`) or Pass 2 (`LapT`).
- So each wet U-face and V-face builds its compact sparse path list `(b1L, c1L, wL, b1R, c1R, wR, w_sig)` **once per timestep** and reuses it across **2 passes × `nt` tracers** (`2 * nt` applications per step). In our 10-day `N = 60`, 4-tracer (`T, S, p_iso, p_sp`) shelf-slope twin, this brings total model runtime down to **`1.17x` `legacy_iso`** (`302 s` vs `257 s`), and amortizes even further with BGC/MARBL tracers.

---

## 3. Line-by-Line Walkthrough of `src/redi_nonlocal_mod.F`

Everything mathematically interesting lives in four self-contained subroutines inside [`src/redi_nonlocal_mod.F`](src/redi_nonlocal_mod.F).

---

### Step 3.1 — Per-Column Geometry & Stratification: `nonlocal_col_geom`
**Code:** [`src/redi_nonlocal_mod.F#L21-L70`](src/redi_nonlocal_mod.F#L21-L70)

For each wet column on the Manhattan halo, we compute three 1D profiles:

1. **Quadrature cell thickness `hq(k)` and calibration `gam(k) = Hz(k) / hq(k)` ([L42-L50](src/redi_nonlocal_mod.F#L42-L50)):**
   ```fortran
   hq(1) = 0.5*(z_r(2) - z_r(1)) + (z_r(1) - z_w(0))
   do k = 2, N-1
     hq(k) = 0.5*(z_r(k+1) - z_r(k-1))
   enddo
   hq(N) = 0.5*(z_r(N) - z_r(N-1)) + (z_w(N) - z_r(N))
   do k = 1, N
     gam(k) = Hz(k) / hq(k)
   enddo
   ```
   - **Why `hq` and `gam` exist:** Our trapezoid quadrature integrates over the intervals between adjacent cell centers `z_r(k)` and `z_r(k+1)`. On a stretched ROMS $s$-grid, the trapezoid weight of level `k` between two identical flat columns is `hq(k)`, whereas the finite-volume cell volume is `Hz(k) * dx * dy`. Dividing by `Hz(k)` would leave a factor `hq(k)/Hz(k)` — small ($O(1/N^2)$) in the interior, but up to ~18% in stretched end cells and unbounded if a thin cell sits between two thick ones. Multiplying each path by the symmetric mean `0.5*(gam_launch + gam_land)` restores the **exact** along-level Laplacian (and exact $\lambda_{\max} = 4\,\kappa/\Delta x^2$) for identical flat columns on *any* vertical stretching.

2. **Adiabatic stratification confidence `th(k)` ([L52-L69](src/redi_nonlocal_mod.F#L52-L69)):**
   ```fortran
   do k = 1, N-1
     dzr   = z_r(k+1) - z_r(k)
     dm    = -0.5*(z_r(k) + z_r(k+1))
     dr_ad = (r1(k) - r1(k+1))
    &      + (q1(k) - q1(k+1)) * dm * (1. - qp2*dm)
     phi(k) = min(max(dr_ad / (dzr * gstar), 0.), 1.)
   enddo
   th(1) = phi(1)
   do k = 2, N-1
     th(k) = min(phi(k-1), phi(k))
   enddo
   th(N) = phi(N-1)
   ```
   - **Why `SPLIT_EOS` adiabatic difference:** In UCLA-ROMS, `rho(T, S, z) = rho1(T, S) + qp1(T, S) * d * (1 - qp2 * d)` where `d = -z`. Evaluating `rho(k) - rho(k+1)` at the common midpoint depth `dm` cancels the hydrostatic compressibility term cleanly, giving the exact local buoyancy gradient $\Delta\rho_{\text{ad}} / \Delta z = (\rho_0 / g) N^2$ with **zero extra EOS calls**.
   - **Why `th(k) = min(phi(k-1), phi(k))` (not the average!):** A node `k` sits at the junction of the lower interval `(k-1, k)` and the upper interval `(k, k+1)`. If *either* interval becomes weakly stratified ($\Delta\rho \to 0$), neutral interpolation across that bracket becomes ill-conditioned ($O(1/\Delta\rho)$). Taking `min` guarantees `th(k)` vanishes linearly with the *weaker* adjacent interval, bounding the density sensitivity of the operator globally (verified in `G15` and `EOS-5`).

---

### Step 3.2 — Midpoint-Depth `SPLIT_EOS` Comparison & Exact `O(N)` Search: `nonlocal_search_dir`
**Code:** [`src/redi_nonlocal_mod.F#L73-L399`](src/redi_nonlocal_mod.F#L73-L399)

Given two adjacent wet columns $A$ (launch) and $B$ (target), we want to know where each level `k` of column $A$ lands in column $B$.

#### Why midpoint-depth $M(k_L, k_R)$ beats surface $\sigma_0$
In a nonlinear ocean with thermobaricity, comparing surface-referenced potential density $\sigma_0$ fails at depth: in `EOS-4` (a 3500 m spice front with $\Delta T = +2^\circ\text{C}$ compensated to be exact-neutral at 3500 m), matching $\sigma_0$ lands **`475.0 m` off** the true neutral surface!

Instead, we compare parcel `(A, k)` and parcel `(B, m)` at their **exact midpoint depth** $d_m = -\frac{1}{2}(z_A(k) + z_B(m))$:

$$M_{A \to B}(k, m) = \big(\rho_{1B}(m) - \rho_{1A}(k)\big) + \big(q_{1B}(m) - q_{1A}(k)\big)\, d_m (1 - q_{p2} d_m).$$

This single expression has three crucial properties:
1. **Strict antisymmetry:** $M_{B \to A}(m, k) = -M_{A \to B}(k, m)$. Because the sign flips identically when swapping columns $L \leftrightarrow R$, neutral paths never cross in stably stratified columns and the two-pointer merge order is unambiguous and continuous across ties (`EOS-3`).
2. **Exact thermobaric accuracy:** Reduces the 3500 m spice-front landing error from `475.0 m` ($\sigma_0$) to **`1.20 m`** (`EOS-4`).
3. **Handles static inversions cleanly:** Define the monotone suffix-max
   $$f_k(m) = \max_{j \ge m} M(k, j),$$
   which is non-increasing in $m$ for *any* profile (even statically inverted mixed layers). Level `k` matches column $B$ iff $f_k(1) \ge 0 \ge f_k(N)$. Its landing bracket `[m, m+1]` satisfies $f_k(m) \ge 0 \ge f_k(m+1)$, with convex interpolation weights
   $$c_u = \frac{f_k(m)}{f_k(m) - f_k(m+1)} \in [0, 1], \qquad c_l = 1 - c_u, \qquad z_{\text{land}} = c_l z_B(m) + c_u z_B(m+1).$$
   Notice what happens if $f_k$ has an exactly neutral plateau ($f_k = 0$ over several levels in a mixed layer): we also record the **open-interval bottom and top depths** `zbA(k)` and `ztA(k)` so that an exactly neutral stretch has zero sublayer thickness in density space (making neutral stretches continuous limits of weakly stable layers; see [`Isoneutral_Redi.md`](../notes/nonlocal_redi_review.pdf)).

#### How `nonlocal_search_dir` achieves exact `O(N)` scaling (bit-identical to `O(N^2)`)
A naive implementation evaluates the full $N \times N$ matrix `Mmat(k, m)` and takes its suffix max for every `k`. `nonlocal_search_dir` avoids that with **zero approximation**:

- **Linear EOS (`q1 == 0`, [L113-L176](src/redi_nonlocal_mod.F#L113-L176)):** $M(k, m) = \rho_{1B}(m) - \rho_{1A}(k)$, so $f_k(m) = \rho_{m,B}(m) - \rho_{1A}(k)$ where $\rho_{m,B}(m) = \max_{j \ge m} \rho_{1B}(j)$ is precomputed once in $O(N)$, and a two-pointer scan finds every bracket in $O(N)$ even for arbitrary inversions.
- **Nonlinear `SPLIT_EOS` ([L178-L398](src/redi_nonlocal_mod.F#L178-L398)):**
  1. **Analytic monotonicity certificate ([L182-L202](src/redi_nonlocal_mod.F#L182-L202)):** For each interface `m = 1..N-1`, we compute an exact analytical lower bound `lb` on $M(k, m) - M(k, m+1)$ valid for *every* `k = 1..N`. Wherever `lb >= 0`, $M(k, m) \ge M(k, m+1)$ is mathematically guaranteed! Only the sparse set of uncertain/inverted upper endpoints `b_idx(1..nb)` (typically just the few mixed-layer levels) can ever be a local maximum of $M(k, \cdot)$.
  2. **Exact identity:** For every `k` and every `m`,
     $$f_k(m) = \max\!\Big(M(k, m),\; \max_{\substack{p \in \texttt{b\_idx} \\ p > m}} M(k, p)\Big).$$
  3. **Fast interior path ([L254-L315](src/redi_nonlocal_mod.F#L254-L315)):** Using an exact upper bound `M_b_ub` on $M(k, p)$ over `p in b_idx`, whenever an interior cell `k` sits below the surface mixed layer (`M_b_ub < M(k, m+1)`), the bad-point max cannot affect $f_k(m)$ or $f_k(m+1)$ at all—so a two-pointer scan finds the exact bracket in **$O(1)$ amortized calls**! Only the few levels near/inside the mixed layer touch `b_idx` ([L318-L397](src/redi_nonlocal_mod.F#L318-L397)).
  - **Verification (`bench_on.F`):** Across 600 adversarial `N = 32, 64, 100` cases (deep 4000 m thermobaric, ML/BBL inversions, random interior inversions, exact multi-level ties), `max_rel_diff = 0.0000E+00` (`-fp-model precise`) with `2.12x` speedup at `N = 64` and `3.10x` at `N = 100`.

---

### Step 3.3 — Two-Pointer Merge, Harmonic Sublayers & End Cap: `nonlocal_face_weights` (Parts 1–4)
**Code:** [`src/redi_nonlocal_mod.F#L402-L561`](src/redi_nonlocal_mod.F#L402-L561)

Once we have the matched levels from $L \to R$ (`okL, b1L, c1L, zlL, ztL, zbL`) and $R \to L$ (`okR, b1R, c1R, zlR, ztR, zbR`), how much vertical area (`omega`, in meters) should each path carry?

1. **Merge both columns into one density-ordered node list ([L443-L485](src/redi_nonlocal_mod.F#L443-L485)):**
   We walk `iL` and `iR` downward from `N` to `1` (lightest to densest), picking whichever column's node is lighter (`Mval >= 0`). This partitions the common density range of the two columns into sublayers bounded by consecutive merged nodes `idx` and `idx+1`—so every node receives exact trapezoidal quadrature weight for the piecewise-linear hat functions!
   - *Why not simply use launch-cell thickness `HzL(k)`?* If an interval in column $R$ receives 0 or 2 launch points from $L$, launch-cell weighting creates an $O(\Delta x)$ asymmetry between left and right face fluxes, which gets divided by $\Delta x$ and stalls first-pass convergence at order 0 (`G9` failure in our early prototype). Merged-node trapezoid weighting fixes this completely.

2. **Harmonic-mean sublayer thickness ([L487-L508](src/redi_nonlocal_mod.F#L487-L508)):**
   ```fortran
   hL = max(zLb(idx) - zLt(idx+1), 0.)
   hR = max(zRb(idx) - zRt(idx+1), 0.)
   if (hL > 0. .and. hR > 0.) then
     he = 2.*hL*hR / (hL + hR)
     ! deposit 0.5*he onto node idx and 0.5*he onto node idx+1
   endif
   ```
   - **Why harmonic mean (same choice as MOM6, Shao et al. 2020):** If a thick layer in column $L$ faces a very thin layer in column $R$ ($h_L / h_R = 100$), an arithmetic mean gives the thin cell $50\times$ too much conductance and blows up its explicit eigenvalue (`G7`). The harmonic mean $2 h_L h_R / (h_L + h_R) \le 2 \min(h_L, h_R)$ guarantees bounded stiffness at *any* thickness contrast!

3. **The `v4` receiving-capped end term ([L510-L561](src/redi_nonlocal_mod.F#L510-L561)):**
   At the light end of the common density range (the column whose top node `N` is denser, so it lands inside the other column), the outer half-cell above `z_r(N)` is not covered by interior sublayers. It gets:
   ```fortran
   h_out = z_wL(N) - z_rL(N)       ! (1) own outer half-cell
   d_o   = z_wR(N) - ztL(N)        ! (2) neighbor thickness above landing point
   d_in  = zbL(N)  - z_rR(1)       ! (3) neighbor thickness below landing point
   h_rec = cl*hqR(m) + (1.-cl)*hqR(m+1) ! (4) receiving cell's quadrature thickness
   omL(N) = omL(N) + max(min(h_out, d_o, d_in, h_rec), 0.)
   ```
   Every single argument in `min(h_out, d_o, d_in, h_rec)` has a specific job learned across five external review rounds:
   - `h_out`: exact outer half-cell for identical flat columns.
   - `d_o`: smoothly vanishes when the end node exits the neighbor's top range (no jump!).
   - `d_in`: smoothly vanishes locally when the two columns stop overlapping (without depending non-locally on far-away weak layers!).
   - `h_rec`: prevents a thick shallow end cell landing in a thin deep interior cell from generating an eigenvalue spike (`38 -> 2.07` in review round 4!).
   An exact mirror image applies at the dense bottom end `k = 1`.

---

### Step 3.4 — Path Conductances, Exact $\alpha_p = (1 + S_p^2)^{-1}$, and the Symmetry Rule (Part 5)
**Code:** [`src/redi_nonlocal_mod.F#L563-L593`](src/redi_nonlocal_mod.F#L563-L593)

```fortran
fac_geom = dy_f / dx_f
do k = 1, N
  if (okL(k) == 1 .and. omL(k) > 0.) then
    m      = b1L(k)
    cl     = c1L(k)
    cu     = 1. - cl
    slp    = (zlL(k) - z_rL(k)) / dx_f
    al     = 1. / (1. + slp*slp)
    om_eff = omL(k)*0.5*(gamL(k) + cl*gamR(m) + cu*gamR(m+1))
    kap_p  = 0.5*(kap_f(k) + cl*kap_f(m) + cu*kap_f(m+1))
    wL(k)  = kap_p * al * om_eff * fac_geom
    if (gstar > 0.) then
      wL(k) = wL(k) * thL(k) * (cl*thR(m) + cu*thR(m+1))
    endif
  endif
  ! exact mirror image for R -> L (wR(k))
enddo
```

Look closely at **every factor** in `wL(k)`:
1. **`slp = (zlL(k) - z_rL(k)) / dx_f` and `al = 1. / (1. + slp*slp)`:**
   This is where the exact Redi $1/(1 + S^2)$ factor enters! Notice there is **no `1/rho_z`**, **no 4-point averaging**, and **no `ALPHA_MAX` limiter**—just the exact geometric slope of this single neutral chord from `(L, z_rL(k))` to `(R, zlL(k))`, bounded cleanly in $(0, 1]$!
2. **The Tie-Continuity Symmetry Rule:**
   When a node in column $L$ and a node in column $R$ cross at equal density (a density tie), they swap their trapezoid weights `omL` and `omR` while their residuals are equal and opposite ($e_L = -e_R$, so $e_L^2 = e_R^2$). Therefore, **the operator is continuous across density ties iff every factor *except* `omega` is symmetric between launch node and landing point!**
   - `slp^2`: symmetric (`zlR - z_rR = -(zlL - z_rL)` at a tie).
   - `gam`: mean `0.5*(gam_launch + gam_land)` — symmetric!
   - `kap_p`: mean `0.5*(kap_launch + kap_land)` — symmetric! (Launch-only `kappa` gave a `0.44` jump in review round 1.)
   - `th`: **product** `th_launch * th_land` — symmetric, *and* vanishes whenever *either* the launch cell or the landing bracket lies in a weakly stratified mixed layer! (A mean would leave half-weight when a stratified cell lands inside a mixed layer.)

---

### Step 3.5 — Mixed-Layer Along-Sigma Complement & Surface-Only Outcrop Fallback (Part 6)
**Code:** [`src/redi_nonlocal_mod.F#L595-L623`](src/redi_nonlocal_mod.F#L595-L623)

```fortran
if (sigma_rule == SIGMA_BILINEAR) then
  s_w = 1. - thL(k)*thR(k)
elseif (sigma_rule == SIGMA_HALF) then
  s_w = 1. - 0.5*(thL(k)*thL(k) + thR(k)*thR(k))
else
  t_m = max(thL(k), thR(k))
  s_w = 1. - t_m*t_m
endif
if (use_sfb) then
  dm   = -0.5*(z_rL(k) + z_rR(N))
  Mval = (r1R(N) - r1L(k)) + (q1R(N) - q1L(k))*dm*(1. - qp2*dm)
  chiL = min(max(Mval / (gstar*HzL(k)), 0.), 1.)
  dm   = -0.5*(z_rL(N) + z_rR(k))
  Mval = (r1L(N) - r1R(k)) + (q1L(N) - q1R(k))*dm*(1. - qp2*dm)
  chiR = min(max(Mval / (gstar*HzR(k)), 0.), 1.)
  s_w  = s_w + (1. - s_w) * 0.5 * (chiL + chiR)
endif
w_sig(k) = s_w * kap_f(k) * 0.5*(HzL(k) + HzR(k)) * fac_geom
```

- **Why an along-sigma complement in weak layers?** Inside a surface or bottom mixed layer ($\theta \to 0$), isopycnals are nearly vertical and ill-defined; neutral paths smoothly turn off ($\theta_L \theta_R \to 0$), and along-sigma diffusion turns on smoothly with weight `s_w`, keeping horizontal grid-scale damping active. All three rules satisfy $s(\theta, \theta) = 1 - \theta^2$ (exact flat-column calibration for any $g^*$), differing only at a stratified-adjacent-to-mixed face $(\theta_L, \theta_R) = (1, 0)$ where `bilinear` gives `1`, **`half` (default) gives `0.5`**, and `max` gives `0`.
- **Why the half-budget surface-only outcrop fallback (`use_sfb = .true.`)?** When a **stratified** warm surface filament outcrops ($\theta = 1$ everywhere, so `s_w = 0`), its top cells are lighter than the entire neighbor column (`Mval = rho_R(N) - rho_L(k) > 0`), leaving them with no neutral partner (zero row in $L$). Without a fallback, C4 advection builds grid-scale noise and overshoots in stagnant/sloshing outcrops (`T_ovr = 0.608 °C` in our 10-day eddy twin!).
  - `chiL` ramps smoothly from `0` to `1` *only* when cell `(L, k)` is lighter than column `R`'s **surface** cell `N` — it is identically `0` at the sloping seafloor (`k = 1`), so **bottom water-mass preservation is completely untouched**!
  - The factor **`0.5 * (chiL + chiR)`** restores only the outcropping side's unused half of the face budget (without double-counting the non-outcropping neighbor's still-active neutral path, which otherwise pushed $\lambda$ from `3.45` to `5.21` in `G16`). In our 10-day ROMS eddy twin, this cut surface temperature overshoot by **3.2x** (`0.608 -> 0.191 °C`).

---

### Step 3.6 — Symmetric Scatter-Gather Flux Application: `nonlocal_face_apply`
**Code:** [`src/redi_nonlocal_mod.F#L627-L667`](src/redi_nonlocal_mod.F#L627-L667)

This 25-line routine is the entire operator application for both Pass 1 (`T -> LapT`) and Pass 2 (`LapT -> dT`):

```fortran
do k = 1, N
  if (wL(k) > 0.) then
    m   = b1L(k)
    cl  = c1L(k)
    cu  = 1. - cl
    flx = wL(k) * (cl*TR(m) + cu*TR(m+1) - TL(k))
    tendL(k)   = tendL(k)   + flx
    tendR(m)   = tendR(m)   - cl*flx
    tendR(m+1) = tendR(m+1) - cu*flx
  endif

  if (wR(k) > 0.) then
    m   = b1R(k)
    cl  = c1R(k)
    cu  = 1. - cl
    flx = wR(k) * (cl*TL(m) + cu*TL(m+1) - TR(k))
    tendR(k)   = tendR(k)   + flx
    tendL(m)   = tendL(m)   - cl*flx
    tendL(m+1) = tendL(m+1) - cu*flx
  endif

  if (w_sig(k) > 0.) then
    flx = w_sig(k) * (TR(k) - TL(k))
    tendL(k) = tendL(k) + flx
    tendR(k) = tendR(k) - flx
  endif
enddo
```

Pause and check the four algebraic properties that drop out of those 4 lines **for every single path independently**:
1. **Exact conservation:** `(+1 - cl - cu) * flx = (1 - 1) * flx = 0` to machine precision!
2. **Exact symmetry ($Q = Q^T$):** The tendency vector for path $p$ is literally $-\nabla_T \big(\frac{1}{2} w_p (c_l T_{R,m} + c_u T_{R,m+1} - T_{L,k})^2\big) = -w_p \mathbf{e}_p \mathbf{e}_p^T T$. Every single `if` block adds a symmetric rank-1 negative-semidefinite matrix!
3. **Exact finite-volume C-grid flux divergence:** Summing the horizontal component `+flx` across the face and telescoping the vertical transfer between `k` and `(m, m+1)` inside the receiving column is algebraically identical to standard `(FX, FSC)` flux divergence with `FSC = 0` at `k = 0` and `k = N` (see [`notes/nonlocal_finite_volume_primer.pdf`](../notes/nonlocal_finite_volume_primer.pdf)).
4. **Exact biharmonic dissipation:**
   - Pass 1 ([`step3d_t_NONLOCAL.F#L316-L373`](src/step3d_t_NONLOCAL.F#L316-L373)): `LapT(k,i,j) = tend1(k,i,j) * pm*pn / Hz_c(k,i,j)` $= (V^{-1} Q T)_{i,j,k}$.
   - Pass 2 ([`step3d_t_NONLOCAL.F#L375-L420`](src/step3d_t_NONLOCAL.F#L375-L420)): `t(nnew) = t(nnew) - dt * pm*pn * tend1(k,i,j)` (remember `t(nnew)` in UCLA-ROMS is still thickness-weighted `Hz * T` before the implicit vertical tridiagonal solve at [`#L471-L510`](src/step3d_t_NONLOCAL.F#L471-L510), so dividing by `Hz` happens in the tridiagonal solve, making the update $-\Delta t \, V^{-1} Q (V^{-1} Q T) = -\Delta t \, L^2 T$!).

---

## 4. Side-by-Side Summary: Legacy `step3d_t_ISO.F` vs `step3d_t_NONLOCAL.F`

| Feature | Legacy `ADV_ISONEUTRAL` (`step3d_t_ISO.F`) | New `REDI_NONLOCAL` (`step3d_t_NONLOCAL.F`) |
|---|---|---|
| Vertical density derivative `1/dRdz` | Explicitly inverted at W-points (`idRz`), floored/clipped | **Never computed** |
| Slope ratio $r = S\,\Delta x / H_z > 1$ | Extrapolates / clips at `ALPHA_MAX = 2` (leaks across steep slopes) | Re-brackets onto matching `[m, m+1]` with convex weights $c_1, c_2 \in [0, 1]$ |
| Exact Redi $(1 + S^2)^{-1}$ factor | Omitted (small-slope) or breaks symmetry under 4-pt averaging | Exact per-path scalar $\alpha_p = (1 + S_p^2)^{-1}$ on each square |
| Discrete symmetry & variance dissipation | Not guaranteed ($VL \ne (VL)^T$ on sloping stretched grids) | **Exact** ($VL = (VL)^T \preceq 0$; $-L^2$ strictly dissipative) |
| Artificial `STABILIZE` vertical `Akz` floor | Required to prevent triad blowup | **Not needed (`Akz = 0`)** |
| Nonlinear EOS (`SPLIT_EOS`) | Local staggered `dRdx, dRdz` | Exact antisymmetric midpoint-depth $M(k_L, k_R)$ reusing `rho1, qp1` |
| Mixed layers & static inversions | Depth taper (`hbls`) + `dRdz` clipping | Continuous stratification confidence $\theta \in [0, 1]$ + half-budget surface fallback |
| 3D cross term $S_x S_y$ | Omitted (directional triads) | Omitted ($L_x + L_y$; `< 0.5%` at $S = 0.10$, 45° worst case) |
| MPI halo requirement | 2-point halo, 0 inter-pass exchanges | 2-point Manhattan halo (`|di|+|dj| <= 2`), 0 inter-pass exchanges (bit-exact) |
| Runtime at `N = 60`, 4 tracers, 32 ranks | `257.2 s` (10 days) | **`302.1 s` (`1.17x` legacy)** using `O(N)` search |

---

## 5. Verification, Model Geometry, and 10-Day UCLA-ROMS Results

### 5.1 Bit-Level Verification (3D Oracle, `O(N)` Stress Test, Multi-Rank MPI)

1. **Standalone 3D Fortran-vs-Python Oracle ([`fortran_oracle/verify_fortran_oracle.py`](fortran_oracle/verify_fortran_oracle.py)):**
   ```bash
   python roms/fortran_oracle/verify_fortran_oracle.py
   ```
   Compiles `roms/src/redi_nonlocal_mod.F` + `test_driver.F` (`ifort` or `gfortran`) and checks all 6 combinations of `sigma_rule` and `surface_fallback` on a 3D masked sloping-shelf thermobaric `SPLIT_EOS` grid: matches Python `proto3d/eos_nonlin.py` to **`1.6e-16`–`5.1e-16`**.
2. **600-Case Adversarial `O(N)` Exactness & Speed Benchmark ([`fortran_oracle/bench_on.F`](fortran_oracle/bench_on.F)):**
   `idx_err = 0`, `max_rel_diff = 0.0000E+00` (`-fp-model precise`); `2.12x` speedup at `N = 64`, `3.10x` at `N = 100`.
3. **Multi-Rank MPI Tile Invariance ([`mpi_tile_test/`](mpi_tile_test/), [`mpi_tile_results.json`](mpi_tile_test/mpi_tile_results.json)):**
   `64 x 32 x 32` steep seamount (`rx1 = 5.23`) with masked island (`1x1` vs `2x2` vs `4x2`) and `EW_PERIODIC` channel (`2x1` vs `2x2` vs `4x2`): **`temp = 0.00e+00`**, **`salt = 0.00e+00`**, **`zeta = 0.00e+00`**.

---

### 5.2 10-Day Eddy-Resolving Shelf-Slope Twin: Geometry & Flow

Configuration ([`eddy_twin/`](eddy_twin/)): `EW_PERIODIC` channel (`128 x 96 x 60`, `dx = dy = 1 km`, `dt = 90 s`, `9600` steps = 10 days, `8 x 4 = 32` MPI ranks), 3D meandering continental shelf-slope (`h = 180..1800 m`, **`rx0 = 0.061`, `rx1 = 3.79`**), `SPLIT_EOS + LMD_KPP + LMD_BKPP`, thermal-wind shelfbreak jet + 45 m ML + deep-slope spice filament + two zero-flux passive diagnostic tracers (`p_iso = exp(-((sigma_0 - 26.55)/0.38)^2)` and along-isopycnal dye `p_sp`). By Day 10, vigorous mesoscale/submesoscale eddies spin up (`Ro_rms = 0.64`, `|u|_max = 1.16 m/s`), with **`18.3%`** of stratified interior cross-slope faces exceeding $r_y > 1$ and **`5.3%`** exceeding $r_y > 2$ (legacy `ALPHA_MAX = 2`).

![Shelf-slope bathymetry, cross-slope s-grid, and Day 10 surface vorticity](figs/fig2_eddy_geometry_and_flow.png)
*Figure 2: **(a)** 3D meandering continental slope bathymetry (`h = 180..1800 m`, `rx0 = 0.061`, `rx1 = 3.79`). **(b)** Cross-slope transect at `x = 32.5 km` showing the stretched `N = 60` ROMS $s$-levels (white), initial $\sigma_0$ contours (blue), and the mid-pycnocline neutral water-mass tag `p_iso` (shading) crossing steep $s$-surfaces over the slope. **(c)** Day 10 surface relative vorticity $\zeta/f_0$ and SST contours (`nl_half_sf`).*

---

### 5.3 Cross-Slope Spurious Diapycnal Leakage (Day 10)

Because `p_iso` is initialized as an exact function of $\sigma_0$ in the mid-pycnocline (zero at the surface and seafloor), any departure $|p_{\rm iso} - f(\sigma_0)|$ in the interior directly measures diapycnal mixing (physical KPP vertical mixing + numerical leakage):

![Day 10 cross-slope diapycnal leakage across up3, legacy_iso, and nl_half_sf](figs/fig3_eddy_slope_leakage.png)
*Figure 3: Zonal-RMS diapycnal leakage $\sqrt{\langle (p_{\rm iso} - f(\sigma_0))^2 \rangle_x}$ at Day 10 across the steep continental slope (`cyan`: zonal-mean $\sigma_0$ contours). `REDI_NONLOCAL` (`nl_half_sf`, right) shrinks the bright leakage plume over the steep upper slope and mid-pycnocline relative to both `UP3` (left) and slope-clipped legacy `ADV_ISONEUTRAL` (middle), cutting total pycnocline `p_iso` variance loss by **35% vs `UP3`** and **17% vs `legacy_iso`**.*

---

### 5.4 Time Evolution, Surface Outcrop Fallback, and Performance

![Time series of diapycnal leakage, temperature overshoot, active-tracer density noise, and O(N) performance](figs/fig4_eddy_diagnostics_cost.png)
*Figure 4: **(a)** Deep-pycnocline diapycnal leakage (`k = 5..38`) over Days 0–10. **(b)** Maximum temperature overshoot (sitting in top cell `k = 59` at the stratified surface outcrop): half-budget surface fallback (`nl_half_sf`, `0.19 °C`) cuts overshoot **3.2x** vs zero-flux (`nl_half_zf`, `0.61 °C`) and matches `legacy_iso` (`0.18 °C`). **(c)** Interior density $2\Delta x$ high-pass RMS decays monotonically from Day 2 to Day 10 with zero instability and no `STABILIZE`. **(d)** Standalone `O(N)` vs `O(N^2)` face-weight scaling (`2.11x` at `N = 64`, `3.10x` at `N = 100`) and full 10-day 32-rank ROMS wall times (`nl_half_sf` = **`1.17x`** `legacy_iso`).*

| scheme | `p_iso` leak (int) | `p_iso` leak (deep slope) | `p_iso` var retained | `T` overshoot (d10, `k=59`) | `rho hp` (d2 $\to$ d10) | `EKE` | `MPI_run_time` (s) |
|---|---|---|---|---|---|---|---|
| `up3` | `0.05366` | `0.0684` | `81.2%` | `0.321 °C` | `0.0087 -> 0.0038` | `0.0406` | `177.9` |
| `legacy_iso` | `0.04468` | `0.0626` | `85.3%` | `0.180 °C` | `0.0095 -> 0.0042` | `0.0408` | `257.2` |
| **`nl_half_sf`** | **`0.04034`** | **`0.0550`** | **`87.8%`** | **`0.191 °C`** | `0.0124 -> 0.0054` | `0.0404` | **`302.1` (`1.17x`)** |
| `nl_half_zf` | `0.03978` | `0.0511` | `87.8%` | `0.608 °C` | `0.0127 -> 0.0053` | `0.0380` | `304.5` (`1.18x`) |

---

### 5.5 Enabling `REDI_NONLOCAL` in UCLA-ROMS

1. Copy [`roms/src/redi_nonlocal_mod.F`](src/redi_nonlocal_mod.F) and [`roms/src/step3d_t_NONLOCAL.F`](src/step3d_t_NONLOCAL.F) into UCLA-ROMS `src/`.
2. Apply the 1-line `#ifdef` guard in [`roms/src/step3d_t_ISO.diff`](src/step3d_t_ISO.diff) (keeps legacy `ADV_ISONEUTRAL` completely unchanged when `REDI_NONLOCAL` is not defined).
3. Add `redi_nonlocal_mod.F` and `step3d_t_NONLOCAL.F` to `KRNSRC` in `src/Makefile` and run `make depend`.
4. Define `#define ADV_ISONEUTRAL` and `#define REDI_NONLOCAL` in `cppdefs.opt`. Optional CPP overrides: `REDI_NONLOCAL_GSTAR` (default `1.0e-4`), `REDI_NONLOCAL_SIGMA_BILIN`, `REDI_NONLOCAL_SIGMA_MAX`, `REDI_NONLOCAL_NO_SFB`.
5. All figures above can be regenerated from the NetCDF outputs via [`roms/figs/make_walkthrough_figs.py`](figs/make_walkthrough_figs.py).
