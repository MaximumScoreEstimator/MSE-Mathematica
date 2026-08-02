# exact_k1 — certified optimum for one free parameter (noAttr == 2)

**Guarantee.** Certified global maximum over all of R (exact rational
verification of the top breakpoints). **Complexity.** O(N log N).

## How it works

Each row reads o_c + a_c·b ≥ 0. Rows with a_c = 0 are constants (satisfied
iff o_c ≥ 0). Every other row has a single breakpoint t_c = −o_c/a_c and is
satisfied on a closed half-line (b ≥ t_c if a_c > 0, b ≤ t_c if a_c < 0 —
inclusive, because ties count). The score is therefore a step function of b
whose maximum is attained AT a breakpoint (moving onto a boundary never
loses when constraints are closed). Sort the N breakpoints, prefix-sum the
±w sign flips, take the best — then re-verify every breakpoint within
`--margin` of the fp64 best in exact rational arithmetic (`Fraction`s), so
the reported count carries no floating-point trust.

The returned β is chosen (breakpoint or adjacent-segment midpoint) so that
a plain fp64 re-score reproduces the certified count.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.exact_k1 data.csv [--groupids g.csv] [--margin 3]
```

Output fields: `certified` (always True), `fp64_best`,
`n_optimal_breakpoints` (size of the argmax set among breakpoints).

## When to use

Always, when noAttr == 2 — nothing else is worth running.
