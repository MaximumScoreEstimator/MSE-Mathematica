# line_ascent — exact line-search ascent, any k

**Guarantee.** None globally; but every accepted move is the exact global
maximum of the score along its line, and moves never regress.
**Complexity.** O(N log N) per move.

## How it works

Along β + t·d the score is a step function of t: row c flips at
t_c = −(o_c + n_c·β)/(n_c·d). Sorting the breakpoints and prefix-summing
the ±1 flips finds the best breakpoint exactly; the move candidates (best
breakpoint, its adjacent segment midpoints, ±ε nudges) are re-scored with
the true objective and the best is taken. Directions cycle through the k
coordinates and random unit vectors; a start terminates after `--rounds`
consecutive non-improving directions; `--starts` random restarts.

This is the plateau-proof replacement for gradient/pattern search: the
piecewise-constant landscape that defeats local methods is *solved exactly*
one line at a time.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.line_ascent data.csv [--groupids g.csv] \
    [--starts 16] [--rounds 40] [--box -10 10]
```

(The box only seeds the starts — moves are unconstrained.)

## Measured

m1small (k=2): **1203** in 4.6 s. m12s4 (k=3): **45** in 4.3 s — the true
optimum on both, from 16 multistarts.

## When to use

Any k, any N: as a cheap strong baseline, and as the standard polish step
after DE / smoothing / MCMC. For a strictly stronger move at similar cost
see `flat2_ascent.py`.
