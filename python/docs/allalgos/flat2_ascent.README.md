# flat2_ascent — exact 2-flat block ascent, any k

**Guarantee.** At k = 2 a single move IS the certified-machinery exact
solve of the whole plane (no rational verification — the returned count is
fp64-validated). For k > 2: no global certificate, but each move is the
*exact global maximum within its 2D flat*, so moves never regress and each
one searches a continuum, not a line. **Complexity.** O(N² log N) per move.

## How it works

Pick a 2-flat through the incumbent β: orthonormal directions (u, v)
(coordinate pairs cycled first, then random QR pairs). Restricted to the
flat, row c becomes the 2D constraint

    (o_c + n_c·β)  +  s·(n_c·u)  +  t·(n_c·v)  ≥  0,

exactly the input of the validated k = 2 arrangement sweep
(`gpu_maxscore._sweep_pass`). The sweep returns the optimal vertices of the
flat; their (s, t) solutions map back to β-candidates (plus interior
nudges), which are re-scored with the true objective. The within-flat
optimum is ≥ S(β) by the vertex lemma applied inside the flat, so
improvement is monotone. A start terminates after `--flats` consecutive
non-improving flats.

This is block-coordinate ascent where every block solve is *global* — the
recommended production heuristic for k = 4–10.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.flat2_ascent data.csv [--groupids g.csv] \
    [--starts 8] [--flats 30] [--box -10 10]
```

## Measured

m1small (k=2): **1203** in 0.1 s (single exact move). m12s4 (k=3): **45**
in 9.8 s from 8 multistarts.

## When to use

k ≥ 3 as the strongest certificate-free method here; also the subsolver
`vc_subsample.py` uses at k > 3. At k = 2 it is simply the fast exact
solve.
