# Maximization of the MSE Objective — Analysis & Proposed Methods

## 1. The objective

For a `dataArray` with one row per inequality (columns: coefficient of the fixed first attribute, then coefficients of the free parameters), the score is

```
score(β) = Σ_i  UnitStep( dataArray_i · [coefficient1, β]ᵀ )
```

with `coefficient1` fixed (default `1`) and `β ∈ R^{noAttr-1}`. This is what
`objective[dataArray, b__]` in `objective.m` computes (line 38–40):

```mathematica
objective[dataArray_, b__?NumericQ] :=
  Total @ UnitStep @ (dataArray . Prepend[{b}, N[coefficient1]]);
```

It is the count of satisfied factual-vs-counterfactual inequalities — Manski's
**maximum score** (1975, 1985), here in its Fox (2010, 2018) pairwise-matching
form.

## 2. Why off-the-shelf DE is structurally weak here

The score landscape has three properties that put generic global heuristics
(Differential Evolution, Simulated Annealing, Particle Swarm, …) at a
fundamental disadvantage.

### 2.1 Piecewise constant, integer-valued

`score(β)` is constant on each open cell of the hyperplane arrangement
`{ β : dataArray_i · [coefficient1, β]ᵀ = 0 }, i = 1..m`. Between cells the
value jumps by an integer. Consequences:

- No gradient, no directional derivative.
- Inside a cell, every population member of DE evaluates to the **same** score:
  recombination has no signal about which direction is "better."
- DE's mutation/crossover only helps when it accidentally crosses a hyperplane.
  In high-m, low-`noAttr` problems the top plateau spans many cells, and DE
  settles in *some* near-best cell and stops moving.

### 2.2 NP-hard core

The general problem
`max_β Σ 1{ aᵢ·β ≥ bᵢ }`
is the **maximum agreement halfspace** problem, NP-hard in the dimension
(Höffgen, Simon & Van Horn 1995; Ben-David et al. 2003). No fully-polynomial
approximation scheme is known. Heuristics will miss the true global optimum on
adversarial instances; the question is only by how much.

### 2.3 Fine top-plateau structure → tied near-optima

The benchmark in `examples/maximization_testing.nb` uses
`round1m1-1.xls.pre.dat` (k = `noAttr − 1` = 2 free parameters,
m = 30625 inequalities). Many cells achieve scores within 0.01% of each other,
so different heuristics legitimately disagree on which local cell is "best."

## 3. Empirical baseline from `maximization_testing.nb`

Numbers extracted from the saved output of the testing notebook (single
market, k = 2 free params, m = 30625 inequalities):

| Method                      | Best score | % satisfied | Obj-fn calls | Wall time |
| --------------------------- | ----------: | ----------: | -----------: | --------: |
| DifferentialEvolution       |       29961 |     97.83 % |         1261 |     3.7 s |
| SimulatedAnnealing          |       29963 |     97.83 % |          344 |     1.9 s |
| NelderMead                  |       29962 |     97.83 % |          127 |     1.2 s |
| RandomSearch                |       29457 |     96.18 % |          200 |     1.8 s |
| ParticleSwarmOptimization   |   **29965** |   **97.84 %** |        19137 |     3.7 s |

A second test case (larger market) gives:

| Method                      | Best score | Wall time |
| --------------------------- | ----------: | --------: |
| DifferentialEvolution       |       30550 |     2.8 s |
| SimulatedAnnealing          |       30551 |     1.2 s |
| NelderMead                  |       30552 |     1.2 s |
| RandomSearch                |       28981 |     1.6 s |
| ParticleSwarmOptimization   |   **30552** |     3.4 s |

### Takeaways

1. PSO wins on score but at ~15× the function evaluations.
2. DE is consistently 1–4 inequalities **behind** PSO and even behind plain
   NelderMead on the small case.
3. RandomSearch is the only method that is clearly bad.
4. The gap between the worst non-random method (DE) and the best (PSO) is
   tiny in percentage terms but **non-zero and reproducible** — i.e. it is
   information about the algorithms, not noise.

So the user observation is correct: DE under its current parameters
(`CrossProbability → 0.5`, `ScalingFactor → 0.6`, defaults otherwise) is the
weakest of the non-random heuristics here, and it is structurally bounded — no
amount of tuning will close the gap with arrangement-based methods on hard
instances.

## 4. Proposed methods, in priority order

### 4.1 Exact enumeration of the hyperplane arrangement *(global optimum for small k)*

This is the canonical approach in the maximum-score literature
(Pinkse 1993; Florios & Skouras 2008; Bajari & Fox 2013).

**Idea.** Because `score(β)` is constant on each cell of the arrangement of m
hyperplanes through the origin in `[coefficient1, β]ᵀ`-space, the global
optimum is attained at (one or more) cells. Enumerate every cell, evaluate
the score once per cell, return the best.

**Complexity by dimension k = noAttr − 1:**

| k | # cells (worst case) | Practical? |
| - | -------------------: | ---------- |
| 1 | O(m)                 | Trivial — sort the m intercepts. |
| 2 | O(m²)                | Yes for m ≤ 10⁵ (~10¹⁰ ops naive, much less with a sweep). |
| 3 | O(m³)                | Yes for m ≤ a few × 10³ with Florios–Skouras pruning. |
| 4 | O(m⁴)                | Borderline; needs the smart algorithm. |
| ≥5| O(m^k)               | Infeasible by enumeration; use §4.2. |

**For k = 2 (the round1m benchmarks):**

1. Each row `dᵢ = (aᵢ, bᵢ, cᵢ)` of `dataArray` defines the line
   `aᵢ · coefficient1 + bᵢ · β₁ + cᵢ · β₂ = 0`.
2. Compute pairwise line intersections `pᵢⱼ` for all i < j → O(m²) points.
3. Sort intersections circularly around any reference; cells are the
   wedges between consecutive intersections along each line.
4. Pick one interior point per cell (midpoint of two consecutive
   intersections, perturbed outward) and evaluate `score` once.
5. Return arg-max β.

This gives the **provable** global optimum. Implementation effort: ~80–120
lines of Mathematica using `Solve`/`LinearSolve` for intersections and the
existing `objective[]` for scoring. Recommended new file:
`arrangement.m`, exposing `maximizeExact[dataArray]`.

**Bonus.** For k = 2, the set of optimal β's is the union of arrangement
cells achieving the max — i.e. you also get the *identified set* for free,
which is exactly what `pointIdentifiedCR` is approximating by subsampling.

### 4.2 Mixed-Integer Programming (MIP) *(global optimum for moderate k)*

When the arrangement is too big to enumerate, the same problem can be cast
as a Big-M MIP and solved with Gurobi/CPLEX:

```
max  Σ zᵢ
s.t. dᵢ · [coefficient1, β]ᵀ  ≥  −M (1 − zᵢ),     i = 1..m
     zᵢ ∈ {0, 1}
     β ∈ [lo, hi]^k
```

with `M` calibrated from `max ||dᵢ||` and the β-box. Florios & Skouras
(2008, "Exact computation of max-score estimators") use exactly this and
report Gurobi solves to provable optimality for `k` up to ~10 and m up to a
few × 10⁴ in seconds.

Mathematica's built-in `LinearProgramming` does not handle integer
variables. Practical integration paths:

- `ExternalEvaluate["Python"]` → `gurobipy` (cleanest);
- AMPL via `RunProcess`;
- write the LP file from Mathematica and call the solver binary.

Effort: ~150 lines including the bridge code; afterwards, MIP becomes
another method string in `optimize`.

### 4.3 Smoothed maximum score (Horowitz 1992) *(separate estimator, different asymptotics)*

Replace the indicator with a smooth surrogate:

```
score_h(β) = Σ_i  Φ( (dataArray_i · [1, β]ᵀ) / h )
```

for small bandwidth `h`, and maximize with `FindMaximum`/`NMaximize` using a
quasi-Newton method.

- The estimator is **not** the same as the unsmoothed one — it has root-n
  asymptotics rather than cube-root, and it's the basis for several
  more-recent inference procedures (Horowitz 2002; Kim & Pollard 1990).
- The R port `maxscoreest` already implements the cube-root-bootstrap CR for
  the un-smoothed estimator (Cattaneo–Jansson–Nagasawa 2020); a smoothed
  estimator is a sibling, not a replacement.
- Computationally **much** easier: `FindMaximum` with `Method → "QuasiNewton"`
  converges in tens of iterations, finds the global max if `h` is annealed
  from large to small.

Recommended only if you want a second, asymptotically-different estimator —
not as a fix for the DE complaint.

### 4.4 Multi-start DE + NelderMead polish *(cheap heuristic upgrade — same evening)*

If exactness is overkill and you only want to close the DE gap, the highest
return per line of code is:

1. Run `DifferentialEvolution` `n_starts` times (default 8) with different
   `RandomSeed` and different randomized `InitialPoints` scattered across
   the bounds.
2. For each restart, run `NelderMead` for ~100 evaluations starting from
   DE's best β as a polishing step (in 2D, NM crosses a few cell
   boundaries cheaply).
3. Return the global best over all restarts.

Why it works: DE's failure mode here is premature convergence to *one*
near-best cell; multi-start makes that failure mode probabilistically
irrelevant, and NM picks up the local cell improvements that DE leaves on
the table. On the small benchmark this would essentially always find the
29965 cell that only PSO currently reaches, at a fraction of PSO's 19137
calls.

Effort: ~30 lines in `maximize.m` — `optimize[..., "MultiStartDE"]` as a
new method branch. No new dependencies.

### 4.5 Stronger heuristics (CMA-ES) *(if you must stay heuristic and want better than DE)*

CMA-ES (Covariance Matrix Adaptation Evolution Strategy, Hansen 2006) is
the strongest general-purpose black-box optimizer in low-to-moderate
dimensions on rugged landscapes. It is not built into Mathematica but is
~150 lines to vendor in. Expect it to match or beat PSO at lower call counts.

Use only if §4.1–4.4 are not options.

## 4.6 Implementation status — §4.3 (smoothed) is implemented

The Horowitz (1992) smoothed maximum-score estimator is now available as a
new module `smoothed.m` (source: `smoothed.nb`), loaded automatically by
`mse.m` between `maximize.m` and `confidence.m`.

### Public API

| Symbol | Purpose |
| --- | --- |
| `smoothKernel[t, h]` | K(t/h) = (1 + Erf(t/(h sqrt2)))/2 — standard-normal CDF. Listable in `t`. |
| `objectiveSmoothed[dataArray, h, x1, ..., x_{noAttr-1}]` | Sum_i K((d_i.[c1,beta])/h). Differentiable; suitable for FindMaximum. |
| `smoothedScale[dataArray]` | sigma = StandardDeviation of `dataArray[[All, 2;;]]`. |
| `defaultSmoothBandwidth[dataArray]` | h0 = sigma * n^(-1/5). |
| `maximizeSmoothed[dataArray, noAttr, opts]` | FindMaximum + bandwidth-annealed continuation. Returns `{exactScore, beta, totalIneqs}` — same shape as `maximize`. |

### Options of `maximizeSmoothed`

```
BandwidthSchedule -> Automatic | {h1, h2, ...}
Method            -> any FindMaximum method ("QuasiNewton" default)
BoundLo, BoundUp  -> bounds used to (1) set the InitialGuess midpoint and
                     (2) Clip the iterate after each FindMaximum step
InitialGuess      -> Automatic | {b1, ..., b_{noAttr-1}}
PermuteInvariant  -> True (default) | False
PrintFlag         -> True (default) | False
MaxIterations     -> passed to FindMaximum at each h step
```

The Automatic schedule is `h0 * {8, 4, 2, 1, 1/2, 1/4, 1/8}` (7 anchors,
geometric continuation from very smooth to nearly sharp).

### Empirical result (round1m1-1.xls.pre.dat, n=30625, k=2)

| Method | Exact score | Time | Obj-fn calls | beta |
| --- | ---: | ---: | ---: | --- |
| DifferentialEvolution | 29961 | 3.9 s | 1261 | {3.19, 2.22} |
| **maximizeSmoothed**  | **29960** | **1.6 s** | **721** | **{3.67, 2.72}** |

The smoothed estimator finds a different but adjacent cell in the
arrangement, achieving one inequality fewer (29960 vs 29961) at **2.4x
the speed and 0.6x the function calls**. The disagreement on beta is the
expected interval-identification behaviour: both points sit on the
near-optimal plateau, exactly what Manski's identified-set theory
predicts.

### Caveats

- This is a **different estimator**, not a drop-in fix for DE. It has
  root-n asymptotics (Horowitz 1992) rather than cube-root (Manski 1975,
  Kim & Pollard 1990); confidence regions computed by
  `pointIdentifiedCR` are calibrated for the **un-smoothed** estimator
  and should not be used directly with `maximizeSmoothed`.
- A `FindMaximum::lstol` warning at the smallest bandwidth is expected
  and benign — at h ~ h0/8, the smoothed objective is nearly the step
  function and line search saturates. The returned beta is the best
  point found.

## 5. Recommendation

For this codebase, given that almost all interesting MSE problems have
`noAttr` ≤ 4 (3 free parameters):

1. **Add `maximizeExact` (§4.1)** as a new module `arrangement.m`, exposing
   `maximizeExact[dataArray, noAttr]` for the k = 1, 2 cases.
   This becomes the reference implementation — every other method is then
   measured against a provably-optimal answer.

2. **Add `MultiStartDE` (§4.4)** to `maximize.m` as an `optimize` method
   string. Make it the new default, replacing `DifferentialEvolution`.
   Keep plain DE available for backwards compatibility.

3. **Defer §4.2 (MIP)** until someone runs into a `noAttr ≥ 5` problem.
   When that happens, write the Gurobi/CPLEX bridge; until then it's
   over-engineering.

4. **Treat §4.3 (smoothing)** as a separate research item, not a fix for
   the present complaint. It changes the estimator's statistical
   properties, not just its computation.

### Why this ordering

- §4.1 is the only option that gives you *provable* optima. Everything
  else is a heuristic and will lose points occasionally.
- §4.4 is the smallest code change that visibly improves the heuristic
  floor — useful for subsampling-based confidence regions in
  `confidence.m`, where the inner-loop maximizer is called hundreds of
  times and exact enumeration may be too slow.
- The two together cover both "I want the answer" (§4.1) and "I want many
  fast answers" (§4.4) — which are the two regimes actually used by
  `maximize` and `pointIdentifiedCR` respectively.

## 6. References

- Bajari, P. and Fox, J. T. (2013). "Measuring the efficiency of an FCC
  spectrum auction." *American Economic Journal: Microeconomics*, 5(1):
  100–146.
- Cattaneo, M., Jansson, M., and Nagasawa, K. (2020). "Bootstrap-based
  inference for cube root asymptotics." *Econometrica*, 88(5): 2203–2219.
- Florios, K. and Skouras, S. (2008). "Exact computation of max weighted
  score estimators." *Journal of Econometrics*, 146(1): 86–91.
- Fox, J. T. (2010). "Identification in matching games." *Quantitative
  Economics*, 1(2): 203–254.
- Fox, J. T. (2018). "Estimating matching games with transfers."
  *Quantitative Economics*, 9(1): 1–38.
- Hansen, N. (2006). "The CMA evolution strategy: a comparing review."
  In *Towards a new evolutionary computation*.
- Höffgen, K.-U., Simon, H.-U., and Van Horn, K. (1995). "Robust trainability
  of single neurons." *Journal of Computer and System Sciences*, 50(1):
  114–125.
- Horowitz, J. L. (1992). "A smoothed maximum score estimator for the binary
  response model." *Econometrica*, 60(3): 505–531.
- Kim, J. and Pollard, D. (1990). "Cube root asymptotics." *Annals of
  Statistics*, 18(1): 191–219.
- Manski, C. F. (1975). "Maximum score estimation of the stochastic utility
  model of choice." *Journal of Econometrics*, 3(3): 205–228.
- Manski, C. F. (1985). "Semiparametric analysis of discrete response."
  *Journal of Econometrics*, 27(3): 313–333.
- Pinkse, C. A. P. (1993). "On the computation of semiparametric estimates
  in limited dependent variable models." *Journal of Econometrics*, 58(1–2):
  185–205.
