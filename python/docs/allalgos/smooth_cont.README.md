# smooth_cont — smoothing continuation (Horowitz-style), any k

**Guarantee.** None; the smoothed surrogate is a different objective — the
final answer is always re-scored with the true step objective.
**Complexity.** O(starts · steps · |ladder| · N), fully batched autograd.

## How it works

Replace the indicator 1[dot ≥ 0] by Φ(dot/h) (normal CDF — the same
smoothing as the repo's `maximizeSmoothed` / Horowitz 1992) on
ℓ2-normalized rows (the score is invariant to positive row scaling, so one
bandwidth is meaningful for all rows). Then *continuation*: optimize with
Adam at a ladder of shrinking bandwidths (3 → 0.03), warm-starting each
stage from the last — large h gives a smooth, almost-concave landscape
that global-positions the iterates; small h sharpens toward the true
combinatorial objective. All `--starts` points are optimized as one batched
tensor. Finally the best point is polished with exact coordinate line
searches (`line_ascent` moves) and fp64 re-scored.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.smooth_cont data.csv [--groupids g.csv] \
    [--starts 64] [--steps 250] [--box -10 10]
```

## Measured

m1small (k=2): **1203** in 2.5 s. m12s4 (k=3): **45** in 1.3 s — the true
optimum on both.

## When to use

Moderate-to-high k where gradients help; also the natural companion when
you are already computing the smoothed estimator (`smoothed.m`) — same
surrogate, plus continuation and an exact polish. Related: Horowitz (1992);
the smoothed estimator in `../../smoothed.m`.
