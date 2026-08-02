# milp — big-M mixed-integer formulation (HiGHS), any k

**Guarantee.** Certified maximum *within the box* when the solver reports
optimality — subject to MIP feasibility tolerances (see caveat).
**Complexity.** Branch-and-bound: exponential worst case, but scales
gracefully in k (continuous variables) and adaptively in N (one binary per
active unique row).

## Formulation (Florios–Skouras 2008 / Chen–Lee 2018, correct bookkeeping)

After deduplicating rows into weighted unique rows and fixing a box:

- rows always satisfied in the box (min over box ≥ eps) → fixed
  `base_score`;
- rows never satisfiable (max over box < eps) → dropped, reported;
- each remaining row gets a binary z_c with objective weight w_c and the
  constraint  n_c·b − M_c·z_c ≥ eps − o_c − M_c, with the per-row-tight
  M_c = eps − (min over box of the row value).

maximize base + Σ w_c z_c, b ∈ box, z binary. Warm-started from a quick DE
run (binary vector = which rows the DE point satisfies).

## The honesty caveat

MIP solvers accept constraints at ~1e-6 slack, so the *claimed* objective
can count rows whose true dot product is slightly negative. This module
therefore always reports `best_count` as the exact fp64 re-score of the
returned β, with `claimed_count` alongside; a discrepancy > 1 signals
tolerance artifacts (use `--eps 1e-6` to make the claim conservative).
This bookkeeping discrepancy is exactly what afflicted the earlier
`exportMaxScoreMPS` (claimed 28874 vs true 29965 on the full 25-market
data).

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.milp data.csv [--groupids g.csv] \
    [--box -10 10] [--time-limit 60] [--eps 0] [--write-mps out.mps]
```

## Measured

m1small (1225×3, 1196 binaries): **1203** in 1.6 s, claim == rescore, gap 0.
m12s4 (66×4): **45** in 4.2 s. For N in the tens of thousands, switch to
Gurobi (free academic) — HiGHS big-M trees grow quickly.

## When to use

k ≥ 4 (beyond the exact enumerators) with N up to a few thousand; or as an
independent certified cross-check at any k. Remember the certificate is
box-relative — the exact enumerators are box-free.
