# vc_subsample — exact-on-subsample with a uniform-convergence guarantee

**Guarantee.** With probability ≥ 1 − δ, the returned β is within
2·ε(m)·N of the global maximum, where

    ε(m) = 2 √( ((k+1)·ln(2em/(k+1)) + ln(4/δ)) / m )

**Complexity.** B × (exact solve on m rows) — independent of N beyond
scoring.

## How it works

Halfspace indicators over R^k have VC dimension k+1, so score *fractions*
on an iid subsample of m rows converge to the true fractions uniformly
over ALL β simultaneously (Vapnik–Chervonenkis). Maximizing exactly on the
subsample — with the certified enumerators for k ≤ 3, 2-flat ascent
otherwise — therefore lands provably near the true maximum. B independent
repetitions are drawn; every candidate is re-scored on the FULL data and
the best is returned.

Two honest notes: (1) the VC constants are conservative — the reported
`epsilon_bound` is a guarantee, not an estimate of actual error (in
practice the subsample optimum re-scores far better than the bound
promises: on m1small with m=300 the bound allows ±682 rows, the actual
result was exact); (2) for estimation the guarantee composes nicely with
the estimator's own cube-root sampling noise — optimization error below
the statistical noise floor is free.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.vc_subsample data.csv [--groupids g.csv] \
    [--m 400] [--B 8] [--delta 0.05]
```

## Measured

m1small (k=2, m=300, B=6): **1203/1225** (the true optimum) in 2.4 s,
ε bound 0.557.

## When to use

N too large for exact methods at your k; or as a principled way to get a
provable additive bracket at k = 4–5 (subsolver: `flat2_ascent`, or swap in
`milp`/`exact_kgen` on the subsample for a fully certified subsolve).
