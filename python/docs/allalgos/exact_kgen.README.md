# exact_kgen — certified optimum for generic k by brute vertex enumeration

**Guarantee.** Certified global maximum over all of R^k (exact rational
verification of the top candidates; tolerance-inclusive fp64 screening
cannot silently drop the winner within `--margin`). **Complexity.**
O(C(L,k) · L) — refuses instances beyond `--max-candidates` (default 2e8).

## How it works

The maximum is attained at a vertex = intersection of k hyperplanes with
independent normals (ties count → closed half-spaces → every face of the
arrangement is a polyhedron with a vertex). So:

1. Stream all C(L,k) k-subsets of the (deduplicated, weighted) hyperplanes
   in chunks; solve each k×k system batched on the GPU
   (`torch.linalg.solve`); score every vertex against all rows with
   tolerance-inclusive counting (one GEMM per chunk).
2. Keep every subset scoring within `--margin` of the running fp64 best.
3. Re-verify all kept candidates in exact rational arithmetic — Gaussian
   elimination over `Fraction`s (every IEEE double is an exact rational).
4. Return an interior β validated by fp64 re-scoring.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.exact_kgen data.csv [--groupids g.csv] \
    [--margin 3] [--max-candidates 2e8]
```

## Measured

m1small (k=2, 750k vertices): **1203** in 4.1 s. m12s4 (k=3, 46k
vertices): **45** in 1.0 s. Rough feasibility: C(L,k)·L ≲ 10¹²
(e.g. L=500 at k=4, L=120 at k=5).

## When to use

k ≥ 4 with small L (or as an independent cross-check at k ≤ 3). The
specialized sweeps dominate it at k ≤ 3; MILP/B&B dominate when C(L,k)
explodes.
