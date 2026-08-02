# exact_k2 — certified optimum for two free parameters (noAttr == 3)

Thin driver over `gpu_maxscore.enumerate_exact` (see
`../gpu_maxscore_certification.md` for the full proof and
`../gpu_maxscore_algorithms.md` for the algorithm stack).

**Guarantee.** Certified global maximum over all of R² — no box. With
`--paranoid`, mathematically airtight (every one of the C(L,2) arrangement
vertices carries a rigorous error-bounded upper bound; survivors are
exactly verified). **Complexity.** O(N² log N) sweep; `--paranoid` adds an
O(N³) GEMM-shaped pass.

## How it works

1. Dedupe rows into weighted unique lines.
2. Sweep every line of the arrangement: sorted crossings + prefix sums give
   the exact score at every vertex (the maximum is attained at a vertex
   because ties count — closed half-planes).
3. Vertices within `--margin` of the fp64 best are re-scored in exact
   rational arithmetic (2×2 Cramer in `Fraction`s).
4. The returned β is nudged into the interior of the optimal cell so plain
   fp64 scoring reproduces the certified count.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.exact_k2 data.csv [--groupids g.csv] \
    [--margin 5] [--paranoid]
```

## Measured

m1small (1225×3): **1203/1225** in ~3–5 s; `--paranoid` +1 s (749,700 pairs
bounded, 0 survivors). At N ≈ 30k the sweep takes ~3 min; `--paranoid`
becomes hours (see the runtime notes in `../gpu_maxscore.md`).

## When to use

Always, when noAttr == 3. `--paranoid` only when you need the
assumption-free certificate.
