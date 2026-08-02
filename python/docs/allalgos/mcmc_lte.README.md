# mcmc_lte — parallel-tempered MCMC on the quasi-posterior, any k

**Guarantee.** None; asymptotically explores exp(τ·S(β)) (Chernozhukov &
Hong 2003, Laplace-type estimators). **Complexity.** O(iters · temps ·
chains · N) — one batched GEMM per sweep.

## How it works

Random-walk Metropolis at a geometric ladder of temperatures τ (all
temperature × chain states proposed and accepted in a single GPU batch),
with periodic replica swaps between adjacent temperatures — hot chains
cross the flat plateaus and score valleys, cold chains refine. Step sizes
adapt toward ~25% acceptance during burn-in. The best state ever visited
is returned, fp64 re-scored.

## The inference caveat

Draws at the coldest temperature approximate the quasi-posterior
∝ exp(τ·S), which CH2003 use for Laplace-type estimation. For the maximum
score estimator, however, cube-root asymptotics mean naive quasi-Bayes
credible intervals are NOT valid confidence sets — use the repo's
subsampling / smoothed CRs for inference. Treat this module as a global
maximizer with a bonus exploration trace.

## Usage

```sh
../examples/.venv/bin/python -m msegpu.allalgos.mcmc_lte data.csv [--groupids g.csv] \
    [--box -10 10] [--chains 32] [--temps 8] [--iters 1500]
```

## Measured

m1small (k=2): **1203** (the true optimum) in ~19 s
(1500 × 8 × 32 ≈ 384k evaluations).

## When to use

High k where population methods stall on plateaus, or when you want an
exploration record of near-optimal regions alongside the point answer.
