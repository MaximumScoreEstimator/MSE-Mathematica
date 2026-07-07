# What "CERTIFIED" means in `gpu_maxscore.py enumerate_exact()`

The claim being certified, for `noAttr == 3` (k = 2 free parameters):

> `best_count` is the global maximum over all of R² of the score
> S(β) = Σ_c **1**[a_c0 + a_c1·β1 + a_c2·β2 ≥ 0],
> where the rows a_c are the dataArray rows and ties (dot product exactly 0)
> count as satisfied — exactly Mathematica's
> `objective[dataArray, b1, b2] = Total@UnitStep@(dataArray . {1, b1, b2})`.

The certificate has three legs: a theorem that makes the problem finite,
exhaustive enumeration of the finite set, and exact rational re-scoring.
There is one honest caveat, stated precisely in section 4.

## 1. The theorem: the maximum lives on a finite set

S(β) only changes when β crosses one of the N lines {a_c·(1,β) = 0}, so it is
piecewise constant on the faces of that line arrangement. The tie convention
(`UnitStep[0] = 1`, i.e. ≥) makes every constraint a *closed* half-plane,
which buys the key lemma:

> **Lemma.** Take any point x, and let v be any point in the closure of the
> arrangement face containing x. Every constraint satisfied at x is still
> satisfied at v — a weak inequality that holds on a face survives passage to
> the closure by continuity. Hence **S(v) ≥ S(x)**: moving onto a boundary
> never loses, and can only gain (rows that become exactly zero at v flip
> from violated to satisfied for free).

Every face of an arrangement is a convex polyhedron, and a convex polyhedron
in the plane has a vertex unless it contains a full line — impossible once
two constraint normals are linearly independent. Arrangement vertices are
exactly pairwise intersections of the constraint lines. Chaining the lemma
down from any point to a vertex of its face's closure:

> **max over all of R² of S = max of S over the C(L,2) pairwise line
> intersections.**

No box, no grid, no tolerance — the continuous problem *is* a finite problem.
(Degenerate case: if all lines are parallel and no vertex exists,
`enumerate_exact` raises an error rather than fabricating a certificate.)

This is also why the argmax is a *region*, not a point: at an optimal vertex
the two defining rows are exactly zero, and generically the adjacent cell in
which both are strictly positive attains the same count on an open set. The
reported β̂ is nudged into that cell (`interior beta: True`) so that a plain
fp64 re-score reproduces the certified count.

## 2. Enumeration: every vertex is visited

After collapsing bitwise-identical rows into weighted unique rows, the sweep
(`_sweep_pass`) walks each of the L lines, sorts its crossings with all other
lines, and computes the score at every crossing by prefix sums — every one of
the C(L,2) vertices is scored, in fp64, in O(L² log L) total. A structurally
independent second method (`_brute_pass`: Cramer solve of all pairs,
tolerance-inclusive counting) exists as a cross-check; the test suite
verifies the two agree on the market-1 dataset.

## 3. Exactness: rational arithmetic, zero floating point

Every IEEE double is exactly a rational p/2^q, so the CSV defines an exact
rational problem — and the `--golden` check proves those doubles are
bit-identical to what Mathematica's `objective` computes on (67/67 reference
points, integer-for-integer). For each top candidate pair (i, j),
`_rational_best` solves the 2×2 intersection system in Python `Fraction`s
(arbitrary precision, no rounding) and decides all N inequalities
a_c·(1, v) ≥ 0 in exact rational arithmetic. The reported count is therefore
the **exact value of S at an exactly-constructed point** — an unconditional
lower bound on the maximum that is genuinely attained. This half of the
certificate has no asterisk.

## 4. The one honest caveat: candidate selection is fp64

Rationally scoring all vertices is infeasible at scale (4.7×10⁸ vertices for
the 25-market dataset), so only candidates whose *fp64 estimate* is within
`margin` (default 5) of the fp64 best receive the exact treatment. An fp64
vertex estimate can only be wrong where some row's dot product at that vertex
is within ~10⁻¹² relative of zero, and it is off by at most the number of
such near-tie rows there. Therefore:

- **"`best_count` is attained"** — proven unconditionally (section 3).
- **"nothing beats `best_count`"** — proven *under the assumption that no
  vertex's fp64 score is underestimated by more than `margin`*, i.e. that no
  single vertex has `margin`+1 simultaneously near-degenerate rows all
  misrounded the same way. With continuous simulated distances this is
  essentially impossible.

Supporting evidence in the actual runs: the fp64 estimates matched the exact
rational recount perfectly on every verified candidate (272 on market 1, 753
on full25); two independent exact methods agree; no stochastic search (Sobol,
DE) ever exceeded the certified value; and the `--paranoid` pass (section 4a)
subsequently confirmed the default-mode results with zero survivors.

**This caveat applies to the default mode only.** The `--paranoid` flag
(section 4a) removes it entirely.

## 4a. `--paranoid`: the airtight certificate

`--paranoid` (API: `enumerate_exact(A, paranoid=True)`) replaces the fp64
margin assumption with a *proved* bound for every one of the C(L,2) vertices.

**Division-free sign test.** The vertex of lines i, j is v = (Nx/D, Ny/D)
with Cramer determinants D, Nx, Ny. Row c is satisfied at v iff
T_c·sign(D) ≥ 0, where

> T_c = o_c·D + nx_c·Nx + ny_c·Ny

is a sum of 6 monomials, each a product of 3 *input doubles* — a polynomial
in exactly-known rationals, no division anywhere.

**Rigorous error bound.** Computing T̂_c in fp64 (any accumulation order,
FMA included) satisfies the standard forward-error bound
|T̂_c − T_c| ≤ ~5.1u·S_c, where u = 2⁻⁵³ and S_c is the sum of the monomials'
absolute values (Higham-style γₖ analysis; the derivation is in the
`_paranoid_bound_pass` docstring). The implementation uses the cushion
2⁻⁴⁷ = 64u — more than 10× the requirement, absorbing the rounding of the
computed Ŝ_c and of the product Ŝ_c·2⁻⁴⁷ — plus an absolute term 10⁻²⁹⁰
guarding hypothetical subnormals, and asserts |entries| < 10⁸ so overflow is
impossible. Under IEEE-754 fp64 these bounds are theorems, not heuristics.

**The trichotomy.** Every pair (i, j) then lands in exactly one bucket:

1. sign(D) provable and U(i,j) = Σ_c w_c·**1**[T̂_c·sign(D) ≥ −E_c] ≤ incumbent
   → U is a *rigorous upper bound* on the exact score, so this vertex is
   **provably not better**;
2. sign(D) provable and U(i,j) > incumbent → **survivor**, sent to exact
   rational scoring (section 3);
3. |D̂| ≤ E_D → sign of D not provable in fp64 → resolved **exactly**
   (rationally D == 0 means parallel lines, no vertex; otherwise the vertex
   is scored exactly).

The certified maximum is then the largest exact rational score seen. Since
every non-verified vertex carries a proof that it cannot exceed the
incumbent, **both halves of the claim — attainment and maximality — are now
unconditional.** The counting itself is exact too: the mask-times-weights
reduction sums integers below 2²⁴ in fp32, which is error-free.

Observed on the reference data: market 1 — all 749,700 pairs bounded,
0 survivors, 0 uncertain-parallel, ~1 s of overhead; the synthetic test case
exercises the exactly-parallel bucket (D == 0). Cost is one extra
O(L²·L) GEMM sweep: seconds at L ≈ 10³, but **hours at L ≈ 3×10⁴ on a 6 GB
laptop GPU** (~10¹³ bounded elements, bandwidth-limited) — at that scale the
default margin-based certificate is the practical choice.

Remaining trust base (irreducible for any software certificate): IEEE-754
compliance of the GPU/CPU arithmetic, correctness of Python's exact
`Fraction` integer arithmetic, and the theorem of section 1.

## 4b. k = 3 (`gpu_maxscore_k3.py`)

The whole certificate structure carries over to three free parameters
(noAttr == 4): the theorem holds in R³ with vertices = intersections of 3
planes; enumeration is done by restricting to each plane and reusing the k=2
sweep on the induced 2D arrangement (O(L³ log L)); rational certification
solves 3×3 Cramer systems in `Fraction`s; and `--paranoid` bounds every
C(L,3) triple with the degree-4 predicate T_r = o_r·D + n_r·(N₁,N₂,N₃)
(24 monomials, proved requirement ≈ 11u, cushion 2⁻⁴⁶ = 128u). The
fixtures' trust chain is anchored by `build_dataarray.py`, which reproduces
the Mathematica dataArray export bitwise on m1small. See
`gpu_maxscore_algorithms.md` for the algorithm details.

## 5. Scope

The certificate is about the finite-sample objective defined by the exported
dataArray — the econometric estimand's sample criterion, bit-identical to
Mathematica's. It says nothing about sampling uncertainty (that is what the
subsampling / cube-root-bootstrap confidence regions are for), and it is
conditional on the dataArray itself being the intended one (which the golden
fixture ties to the Mathematica pipeline).

## Reference

Certified results as of 2026-07-07 (see `gpu_maxscore.md` for the full table):
market 1 of `round1m1-1`: **1203**/1225 (8 optimal vertices); all 25 markets:
**29966**/30625 (3 optimal vertices).
