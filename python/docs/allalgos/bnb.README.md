# bnb — geometric branch-and-bound in β-space, any k

**Guarantee.** If the tree closes (`closed=True`): certified maximum within
the box, up to fp64 rounding of rows exactly on cell boundaries. If the
node budget runs out first: *anytime* result — incumbent + a valid
`upper_bound`, i.e. a certified gap. **Complexity.** Data-dependent;
practical to k ≈ 6–8.

## How it works

For a box with center `mid` and half-widths `half`, a row can be satisfied
somewhere in the box iff its maximum over the box,
o_c + n_c·mid + |n_c|·half, is ≥ 0 — exact for linear rows. The sum of
satisfiable weights is a valid upper bound for the whole box.

Best-first search: take the highest-bound boxes (in GPU batches), split
each along its widest dimension, bound the children and score their
centers (incumbent updates), prune every box whose bound ≤ incumbent.
Boxes reaching the width floor are resolved by their center and their
bound is folded into the reported `upper_bound` (never silently dropped).
Warm-started with a quick DE run, so the incumbent usually starts optimal
and the tree only has to *prove* it — the classic B&B regime where the
piecewise-constant landscape helps pruning.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.bnb data.csv [--groupids g.csv] \
    [--box -10 10] [--max-nodes 1000000] [--batch 2048]
```

## Measured

m1small (k=2): **1203**, tree closed in 1.6 s. m12s4 (k=3): **45**, tree
closed after 804 nodes, 2.1 s.

## When to use

k = 4–8 when you want a certificate without a MIP solver, or an anytime
certified gap on problems too big to close. Solver-free, fully on-GPU.

Reference: the bound-and-split idea for direct 0–1-loss optimization is
Nguyen & Sanner (ICML 2013).
