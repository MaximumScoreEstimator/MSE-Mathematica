# exact_k3 — certified optimum for three free parameters (noAttr == 4)

Thin driver over `gpu_maxscore_k3.enumerate_exact_k3` (recursion on
dimension; see `../gpu_maxscore_algorithms.md`, k = 3 section).

**Guarantee.** Certified global maximum over all of R³ — no box. With
`--paranoid`, airtight (every C(L,3) triple rigorously bounded via the
degree-4 division-free predicate, cushion 2⁻⁴⁶ against a proved ~11u
requirement). **Complexity.** O(L³ log L) via plane restriction (vs brute
O(L⁴)); `--paranoid` adds an O(L⁴) GEMM-shaped pass.

## How it works

1. For each plane i, restrict all rows to it: in an orthonormal basis of
   the plane every row becomes a 2D linear constraint.
2. Run the k = 2 sweep on that induced 2D arrangement — its vertices are
   exactly the 3D vertices involving plane i. Each 3D vertex is found via
   its 3 planes; triples are deduplicated.
3. Candidates within `--margin` of the fp64 best are exactly re-scored
   (3×3 Cramer in `Fraction`s); interior β returned.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.exact_k3 data.csv [--groupids g.csv] \
    [--margin 5] [--paranoid]
```

## Measured

m12s4 (66×4): **45/66** in ~4–5 s, `--paranoid` confirms with 0 survivors.
m1s4 (1225×4): the full plane sweep takes ~25 s; the paranoid pass a few
minutes solo.

## When to use

Always, when noAttr == 4 and L ≲ a few thousand. Beyond that, `milp.py` or
`bnb.py`.
