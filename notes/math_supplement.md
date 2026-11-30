# Mathematical supplement for the review note (written by the lead)

These are the derivations the note may use. Each is marked PROVED (algebra
that is complete here), GATED (verified numerically by the named gate), or
HEURISTIC (an argument, consistent with the gates, not a proof). The note
must carry the same labels in its own words. Do not add derivations that are
not here or in `Isoneutral_Redi.md` Sections 9.3-9.6.

Notation: column index i, level k (k = 0 at the bottom), cell thickness Hz,
cell volume V = dx Hz (2D), cell-centre depth z_r. A path p launches from
cell a = (A,k) and lands in the adjacent column B between the bracketing
cell centres b1 (denser, lower) and b2 (lighter, upper):

    c1 = (rho_a - rho_b2)/(rho_b1 - rho_b2),  c2 = 1 - c1,
    z_land = c1 z_b1 + c2 z_b2,   S_p = (z_land - z_a)/dx,
    e_p = c1 T_b1 + c2 T_b2 - T_a .

## M1. Structure (PROVED; GATED by G1)

Phi(T) = 1/2 sum_p w_p e_p^2 with w_p >= 0. Write e = E T, with E the
(paths x cells) matrix whose row p has -1 at a, c1 at b1, c2 at b2. Then

    Q = -dPhi/dT = -E^T W E,    L = V^{-1} Q.

- Q is symmetric and negative semidefinite: T^T Q T = -sum_p w_p e_p^2 <= 0.
  So L is self-adjoint and negative semidefinite in the inner product
  <a,b>_V = sum V a b.
- Constants are annihilated: each row of E sums to c1 + c2 - 1 = 0.
- Conservation: 1^T Q = (Q 1)^T = 0, so sum_cells V (L T) = 0. In flux form:
  path p carries the flux F_p = w_p e_p; it is added to cell a and removed
  from b1 and b2 in the proportions c1, c2 (the transposed interpolation).
- Biharmonic: the production operator is -L(L T). Then
  <T, -L L T>_V = -T^T Q V^{-1} Q T = -||L T||_V^2 <= 0. Variance cannot grow.
  This needs only the symmetry of Q; it is the reason the weight is a
  single number per path and every rule is expressed through w_p and c.
- Any rule that edits fluxes after the fact (a limiter on F_p that depends
  on T, a one-sided mask) breaks Q = Q^T and with it the last identity.

## M2. Exact null vector T = a + b rho (PROVED; GATED by G3)

e_p(rho) = c1 rho_b1 + c2 rho_b2 - rho_a = 0 by the definition of c1, c2.
Every residual vanishes, so L rho = 0 to roundoff on any grid, at any slope.
For nonlinear f, T = f(rho) is not annihilated exactly: the residual is the
linear-interpolation error of f between b1 and b2, O(c1 c2 (delta rho)^2 f'').
That is what the leakage gates G5, G6 measure.

## M3. Continuum limit (HEURISTIC; GATED by G8, G9, G12)

For smooth T, e_p = T(x_B, z_land) - T(x_A, z_a) + (interpolation error)
= +-dx (T_x + S T_z) + O(dx^2) + (1/2) c1 c2 dz_B^2 T_zz + ...
The two paths across one face (one launched from each side) each stand for
about half the layer thickness, so

    Phi -> 1/2 integral kappa alpha (T_x + S T_z)^2 dx dz,
    alpha = 1/(1+S^2),

which is the quadratic form of the exact 2D Redi tensor
K = kappa alpha [[1, S],[S, S^2]]:  grad T . K grad T = kappa alpha
(T_x + S T_z)^2. The factor alpha is put into w_p explicitly; S is the
geopotential slope of the path, measured from depths, so there is no
small-slope approximation and no unit ambiguity.

## M4. Relation to switching triads (PROVED for the stated case; GATED by G4)

A switching triad's residual times dx is c1 T_b1 + c2 T_b2 - T_a with the
bracket FROZEN at the adjacent level pair of the neighbour column, and
c2 = r (the grid slope ratio). For r <= 1 the frozen bracket is the true
bracket, and the two operators coincide (alpha = 1, constant kappa, uniform
grid and stratification, interior rows). For r > 1 the triad extrapolates:
its coefficients are c2 = r, c1 = 1 - r < 0, of size r, so its weights grow
like r^2 for the Laplacian and r^4 for the biharmonic. The nonlocal path
re-brackets, so 0 <= c1, c2 <= 1 always. That is the whole difference.

## M5. Why the eigenvalue does not grow with r (HEURISTIC; GATED by G2, G7)

lambda_max(-L) is of the order of twice the largest diagonal entry of -L
(a row-sum estimate; each square couples at most three cells with
coefficients of size <= 1). The diagonal of cell a collects: its own
launches, sum_p w_p / V_a, and the landings on it, sum_p c^2 w_p / V_a.
Launch weights add up to about kappa Hz/dx per face by construction of the
quadrature (omega_p is the thickness the node stands for); landing weights
are bounded because the harmonic mean never lets a sublayer count for more
than twice its thickness in the thinner column, and (end cells) because of
the receiving cap. Neither bound involves r. For identical flat columns the
operator IS the level Laplacian, whose largest eigenvalue is 4 kappa/dx^2
(even periodic domain). Measured maxima elsewhere: about 5 (review round 5).

## M6. Accuracy and the node-crossing limit (HEURISTIC; GATED by G8, G14)

Expand the residual of a path launched from the left, and of the path
launched from the right across the same face:

    e_LR = +dx D T + q_LR,   e_RL = -dx D T + q_RL,   D = d/dx + S d/dz,
    q = (1/2) c1 c2 dz^2 T_zz        (linear-interpolation error).

In Phi the squares give dx^2 (D T)^2 (the Redi form), q^2 (a vertical
fourth-derivative term of size dz^4/dx^2, harmless), and the cross terms
+dx D T q_LR - dx D T q_RL. On a uniform grid with planar isopycnals the
two landing fractions are complementary (f and 1 - f), so c1 c2 is the same
for both paths and the cross terms cancel: second order (G8: 2.00, 2.00,
1.98). On a smoothly stretched grid the two fractions differ by O(h), and
the cross terms cancel to O(h) relative, so still second order, EXCEPT
where the landing point is within O(h) of a node: c1 c2 behaves like
|delta| there (a kink), the two paths sit on opposite sides of the kink,
and the difference of their c1 c2 is of order one times the distance, not
small relative to it. The cross term then leaves an error of first order,
at those levels only. Reviewer's leading term, confirmed numerically:
error of L T -> z_ss/(2 z_s N) = 2.34/N for the ROMS stretching used.
Volume-weighted (L2) order: a first-order error on O(1) levels of N gives
order 1.5 (measured 1.44).

## M7. The biharmonic resolvent bound (PROVED; GATED by G11)

Let L be the exact operator, L_h the discrete one, T smooth, and
f = T + tB L^2 T. Solve (I + tB L_h^2) u = f. With e = u - T,
eps1 = L_h T - L T (first-pass truncation error) and
r = L_h(L T) - L(L T) (truncation error of L_h applied to the smooth field
L T):

    L_h L_h T - L L T = L_h eps1 + r,
    e + tB L_h^2 e = -tB L_h eps1 - tB r .

Take the V-inner product with e and use <L_h a, b>_V = <a, L_h b>_V:

    ||e||^2 + tB ||L_h e||^2 = -tB <eps1, L_h e> - tB <r, e>
                             <= tB ||L_h e||^2 + (tB/4) ||eps1||^2 + tB ||r|| ||e|| .

So ||e||^2 - tB ||r|| ||e|| - (tB/4)||eps1||^2 <= 0, and solving the
quadratic,

    ||e||_V <= tB ||r||_V + (sqrt(tB)/2) ||eps1||_V .

Both terms on the right are single-pass truncation errors of smooth fields
and converge. The composite truncation error L_h L_h T - L L T contains
L_h eps1, which does not converge pointwise (eps1 is O(h^2) but varies at
the grid scale and L_h divides by h^2); the proof never needs it, because
symmetry moves that L_h onto e. An operator that is not symmetric (the
legacy kernel) has no such bound. The bound is loose (review round 2:
4.5 times the actual error at tB = 1e-5, 224 times at tB = 1e-3).

## M8. Ill-conditioning in weak layers and the blend (PROVED algebra; GATED by G15)

d c1 / d rho_a = 1/(rho_b1 - rho_b2): the landing position moves by one
whole cell when the density changes by one layer step. As the step goes to
zero the operator's sensitivity to density grows like 1/step, although the
operator itself stays bounded, symmetric and dissipative.

Blend: phi = clip(|d rho/dz| / gstar, 0, 1) per centre interval,
theta = min of the two adjacent phi per node,

    neutral path weight:  w_p * theta_a * (c1 theta_b1 + c2 theta_b2),
    along-sigma pair at (face, k):  (1 - theta_L theta_R) kappa Hz_face/dx,
        residual T_R,k - T_L,k .

- Still one sum of squares, so M1 holds for any density profile.
- The path factor is at most phi of the landing bracket, i.e. at most
  (rho_b1 - rho_b2)/(gstar dz). So (weight) x (d c/d rho) is at most
  1/(gstar dz) however small the step: the sensitivity is bounded by
  C/(gstar dz), C about 5 measured.
- Identical flat columns: a path lands on its own level, the factor is
  theta_k^2, the sigma weight is 1 - theta_k^2, and the sum is the level
  Laplacian for every gstar.
- In general the two parts are not complements. A stratified cell can keep
  a full-weight neutral path into the stratified part of its neighbour and,
  at the same time, a full-weight sigma pair with a mixed cell at its own
  level. The eigenvalue can then approach the sum of the two parts
  (measured maximum 8.07; unblended 4.99).
- A product, not a mean, of the launch and landing thetas: with a mean, a
  well-stratified launch cell landing in a neighbour's mixed layer would
  keep half its weight on an ill-conditioned landing.

## M9. The end term (design reasoning; GATED by G7, G13, G14, G15)

The trapezoid rule on the merged node list covers the common density range
between the first and last merged nodes. The outer half-cell of the node at
each end of that range is not covered. The end node gets

    min( h_out, d_o, d_in, h_rec )   (not below zero):

    h_out  its own outer half-cell (what is missing from the quadrature);
    d_o    the other column's thickness beyond that density, to its
           surface or floor (lets two end nodes of equal density swap
           roles without a jump);
    d_in   the other column's thickness on the inner side of that density,
           to its last cell centre (the weight vanishes continuously when
           the two columns stop overlapping);
    h_rec  the quadrature thickness of the other column at the landing
           point (a thick end half-cell cannot load one thin receiving
           cell: this is the stiffness bound).

Four properties are required at once: continuity in rho, locality (depends
on rho only through the node's own landing bracket), a stiffness bound, and
exactness for identical flat columns (there h_out = d_o = h_rec and the
level Laplacian is recovered).

## M10. Three dimensions (continuum identity PROVED; discrete form is a HYPOTHESIS)

With slopes S_x, S_y, alpha = 1/(1 + S_x^2 + S_y^2), and the unit normal
n = alpha^(1/2) (-S_x, -S_y, 1), the projector P = I - n n^T gives

    grad T . P grad T = alpha [ (T_x + S_x T_z)^2 + (T_y + S_y T_z)^2
                               + (S_y T_x - S_x T_y)^2 ] .

Check: (1 + S^2)|g|^2 - (g_z - S_x g_x - S_y g_y)^2 expands to the same
polynomial as the three squares. Two independent 2D operators give
alpha_x (T_x + S_x T_z)^2 + alpha_y (T_y + S_y T_z)^2 with
alpha_x = 1/(1+S_x^2), alpha_y = 1/(1+S_y^2): the common alpha and the
third square are missing. Written in D_x T, D_y T (below), the difference
is the cross term -2 alpha S_x S_y (D_x T)(D_y T), second order in slope,
plus corrections S_x^2 S_y^2 alpha/(1+S_x^2) to the diagonal coefficients,
fourth order. It vanishes when S_x S_y = 0, i.e. when the isopycnals tilt
along one grid direction only.

Since S_y T_x - S_x T_y = S_y (T_x + S_x T_z) - S_x (T_y + S_y T_z), the
whole form is a quadratic form in the two along-surface derivatives
D_x T = T_x + S_x T_z, D_y T = T_y + S_y T_z:

    alpha [ (1 + S_y^2) (D_x T)^2 + (1 + S_x^2) (D_y T)^2
            - 2 S_x S_y (D_x T)(D_y T) ] ,

the inverse of the surface metric [[1+S_x^2, S_x S_y],[S_x S_y, 1+S_y^2]]
(determinant 1/alpha); its eigenvalues are 1 and alpha, so the form lies
between alpha and 1 times (D_x T)^2 + (D_y T)^2.

Three consequences, all PROVED algebra:
- Path residuals are discrete D_x T and D_y T, so any functional built from
  path residuals alone has a + b rho in its null space (not every f(rho):
  for T = rho^2 a residual is c1 c2 (rho_b1 - rho_b2)^2).
- The cross term cannot add stiffness: with positive weights a_x, a_y the
  block diag(sqrt a) G diag(sqrt a) lies between 0 and diag(a).
- Two independent 2D operators, L_x + L_y, have the quadratic form
  (D_x T)^2/(1+S_x^2) + (D_y T)^2/(1+S_y^2). It differs from the full form
  by the cross term -2 alpha S_x S_y (D_x T)(D_y T) and by fourth-order
  corrections to the diagonal: a relative deviation of order S_x S_y
  (1e-4 at S = 0.01, 1% at S = 0.1), zero when S_x S_y = 0.

What is NOT established: a discrete form of the cross term. The lead's
first proposal (pair the x- and y-path residuals of one launch cell per
quadrant, geometric-mean cross weight) was tested by both outside models
and fails: the operator jumps when two node densities cross (REPRODUCED;
the jump is about 0.026 S^2 in L dx^2), and it does not reduce to the 2D
operator where a partner is missing in one direction. See
`confer_synthesis.md` Section 3.

## M11. A grid-scale mode that an exactly neutral operator cannot damp (PROVED; shown in fig_null_mode)

Uniform grid, planar isopycnals, grid slope ratio r >= 1. The field
T_{i,k} = cos(pi i - pi k / r) is a function of rho alone
(rho is proportional to r i - k), so it is constant on isopycnals, and it
changes sign from each column to the next along every sigma level. At
integer r every path lands on a node and e_p = 0 exactly; at non-integer r
e_p is the linear-interpolation error of a cosine over one cell, small.
So the nonlocal biharmonic leaves a 2 dx pattern along sigma essentially
undamped whenever its vertical wavelength is 2r levels and its phase lines
follow the isopycnals. The continuum statement: the biharmonic's symbol is
-kappa^2 (k . P k)^2, which vanishes for wavevectors normal to the neutral
surface. For r < 1 the mode's vertical wavelength is below two levels and
it does not exist on the grid. The legacy operator with its limiter
(r clipped at 2) damps the same mode at the full along-sigma rate for
r >= 2.

Corollary (from M2): with a linear equation of state and one active
tracer, T = a + b rho, so L T = 0 wherever theta = 1. The operator applies
no dissipation to the active tracer in stratified water; with two active
tracers it damps their density-compensated combination only.
