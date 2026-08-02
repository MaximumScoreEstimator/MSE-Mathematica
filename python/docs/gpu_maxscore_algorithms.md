# Algorithms used by `gpu_maxscore.py` for k = 2

The exact path (`enumerate_exact`) is a stack of five algorithms plus a
reporting step, each with a specific job. In pipeline order:

## 1. Weighted deduplication — `_dedupe`

Bitwise `np.unique` over dataArray rows collapses identical inequalities into
unique rows with integer weights, and splits off constant rows (zero normal
`(a1, a2) = (0, 0)`). Lossless and exact; everything downstream works on the
L weighted constraint lines `{a0 + a1·b1 + a2·b2 = 0}`.

## 2. Line-arrangement sweep — `_sweep_pass` (default enumerator)

A computational-geometry plane sweep over the arrangement of the L lines,
run once **along each line**:

- parametrize line i by its closest-to-origin point and direction;
- compute the crossing parameter t_j = −α_j/β_j with every other line in one
  vectorized GPU batch;
- sort the crossings along the line;
- recover the score of every segment by a prefix sum of the ±w_j sign-flip
  deltas (crossing line j changes the count by exactly w_j);
- score each crossing — an arrangement **vertex** — as
  max(score-before, score-after).

Cost O(L² log L) total (the L sorts dominate), memory-chunked fp64 on the
GPU. This visits all C(L,2) vertices, which by the closed-half-plane lemma
(see `gpu_maxscore_certification.md`, section 1) is a *complete* search of
the continuum. Same idea as topological sweep of arrangements
(Edelsbrunner–Guibas), simplified because only vertex values are needed, not
the full cell complex.

## 3. Brute vertex enumeration — `_brute_pass` (independent cross-check)

Solve all C(L,2) 2×2 intersection systems by vectorized Cramer's rule and
score every vertex against all rows as batched GEMMs, with
tolerance-inclusive counting. O(L³) work, structurally unrelated to the
sweep — which is the point: the test suite requires the two methods to agree
on the maximum.

## 4. Exact rational verification — `_rational_best`

Every vertex within `margin` (default 5) of the fp64 best is re-scored in
exact arithmetic: the 2×2 solve and all N sign tests are done in Python
`Fraction`s, exploiting that every IEEE double is exactly a rational p/2^q.
This converts fp64 *estimates* into the certified integer maximum — zero
floating point in the final claim.

## 5. Rigorous floating-point filter — `_paranoid_bound_pass` (`--paranoid`)

The airtight upgrade uses the classic robust-computational-geometry design
of a **static filter with exact fallback** (the pattern behind Shewchuk's
adaptive predicates and CGAL's filtered kernels):

- division-free sign predicate: row c is satisfied at vertex(i,j) iff
  T_c·sign(D) ≥ 0, where T_c = o_c·D + nx_c·Nx + ny_c·Ny is a degree-3
  polynomial in the input doubles (D, Nx, Ny are the Cramer determinants);
- evaluated for **every** pair as batched GEMMs together with a *proved*
  forward-error bound from Higham-style γₖ rounding analysis (requirement
  ≈ 5.1u, implemented cushion 2⁻⁴⁷ = 64u, plus subnormal guard and overflow
  assertion);
- trichotomy per pair: provably ≤ incumbent / survivor → exact rational
  scoring / sign-unprovable → resolved exactly (D == 0 rationally means
  parallel, no vertex).

This removes the fp64 margin assumption entirely; see
`gpu_maxscore_certification.md`, section 4a.

## 6. Interior-point extraction — `_interior_point`

At an optimal vertex the two defining rows are tied at zero, so a float
re-score there is rounding noise. Solving n_i·u = n_j·u = 1 gives a
direction into the adjacent all-positive cell; a validated ε-step along it
yields a reportable β̂ in the **interior** of the optimal region whose plain
fp64 score reproduces the certified count.

## The theorem gluing it together

The score is upper-semicontinuous and piecewise constant on the cells of the
line arrangement, and because ties count as satisfied (closed half-planes),
the global maximum over all of R² is attained at an arrangement vertex.
Steps 2–5 are therefore a *complete* global optimization, not a heuristic.
This is the fixed-dimension polynomial algorithm for a problem that is
NP-hard in general dimension (maximum-agreement halfspace / maximum feasible
subsystem); the O(N^k)-cells idea is the same one used for exact
maximum-score computation in the econometrics literature (cf. the MIO
approaches of Florios–Skouras 2008 and Chen–Lee 2018 for general k).

## Dimension-generic stochastic methods (also run at k = 2)

- **Sobol quasi-random scan** — `sobol_scan`: scrambled Sobol points over the
  box, scored in fp32 via one batched GEMM per chunk, top set re-scored in
  fp64.
- **Differential evolution** — `de_maximize`: DE/rand/1/bin (Storn–Price)
  with fp32 GPU fitness and one plateau-friendly twist: trials with *equal*
  fitness replace their targets, letting the population drift across the
  flat cells of the step function instead of stalling.

Both found the true optimum on the reference data — now provably so, since
the exact path supplies the answer key.

## k = 3: plane-restriction recursion — `gpu_maxscore_k3.py`

For `noAttr == 4` (three free parameters) the same theorem holds in R³: the
maximum is attained at a vertex = intersection of 3 planes. Rather than
brute-force C(L,3) vertices (O(L⁴) scoring work), `enumerate_exact_k3`
recurses on dimension:

1. **Restrict to each plane** (`_restrict_to_plane`): in an orthonormal basis
   of plane i, every other row becomes a 2D linear constraint — offset
   o_j + n_j·p₀, normal (n_j·u, n_j·v).
2. **Reuse the k = 2 sweep verbatim** (`gpu_maxscore._sweep_pass`) on the
   induced 2D arrangement: its vertices are exactly the 3D vertices
   involving plane i. Every 3D vertex lies on 3 planes, so it is found three
   times; the (i, j, k) triples are deduplicated. Total O(L³ log L) instead
   of O(L⁴).
3. **Rational certification** (`_rational_best_k3`): 3×3 Cramer in exact
   `Fraction`s for every candidate triple within `margin` of the fp64 best.
4. **`--paranoid`** (`_paranoid_bound_pass_k3`): same static-filter design as
   k = 2, one degree higher — row r is satisfied at vertex(i,j,k) iff
   T_r·sign(D) ≥ 0 with T_r = o_r·D + n_r·(N₁,N₂,N₃), a sum of 24 degree-4
   monomials; proved error requirement ≈ 11u, implemented cushion
   2⁻⁴⁶ = 128u. Every C(L,3) triple is provably ≤ incumbent, a survivor
   (exactly verified), or sign-unprovable (exactly resolved).
5. **Interior β̂** (`_interior_point_k3`): solve the 3×3 system
   n_i·u = n_j·u = n_k·u = 1 and step into the (+,+,+) cell, validated by
   fp64 re-scoring.

Trust chain for the k = 3 fixtures (`build_dataarray.py`): the Python
dataArray builder is proven to reproduce the Mathematica export **bitwise**
on m1small (1225/1225 rows identical, including addition order), and the
4-attribute fixtures' first three columns must equal that export bitwise.

Beyond k = 3 the recursion idea extends (restrict to (k−2)-flats), but cost
grows as O(L^k log L); MILP (Florios–Skouras / Chen–Lee) becomes the
practical certified tool.

## Complexity summary

| step | algorithm | cost |
| --- | --- | --- |
| dedupe | `np.unique` | O(N log N) |
| sweep | per-line arrangement sweep | O(L² log L) |
| brute (check) | Cramer + batched scoring | O(L³) |
| rational verify | exact `Fraction` scoring of top candidates | O(#cands · L) exact ops |
| paranoid filter | error-bounded GEMM bound for all pairs | O(L³), GEMM-shaped |
| Sobol / DE | batched GEMM scoring | O(#evals · N) |
