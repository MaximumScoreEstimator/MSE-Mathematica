# batched_cr — GPU-batched confidence regions for the MSE

All B replications are maximized **simultaneously**: one GEMM scores every
candidate of every replication against the full dataArray, a segment GEMM
collapses rows to per-market counts, and each replication's objective is a
market-weight dot product. No per-replication evaluation loop exists —
subsampling CRs that take hours in Mathematica run in seconds-to-minutes.

## The three methods (semantics mirrored from the existing code)

| function / `--method` | mirrors | resampling | normalization |
| --- | --- | --- | --- |
| `subsampling_cr` / `subsampling` | `pointIdentifiedCR` (confidence.m) | ssSize markets w/o replacement | b^(1/3) ("nests") or b^(1/2) ("coalitions"); intervals from type-1 quantiles, symmetric + asymmetric |
| `smoothed_subsampling_cr` / `smoothed` | `smoothedSubsamplingCR` (smoothed.m) | same | √(m·h_m) per subsample, √(n·h_n) full; per-subsample h_m = σ_m·m^(−1/5), single bandwidth (no annealing), Horowitz asymptotics |
| `cjn_bootstrap_cr` / `cjn` | `cubeRootBootstrapCR` (MSE-R) | M markets WITH replacement | none — per replication maximize c·S_sample(β) − S_full(β) − ½(β−β̂)′H(β−β̂), CR = type-1 quantiles of centered estimates |

Shared conventions: quantiles are type-1 / inverted CDF (the default of both
Mathematica's `Quantile` and the R code's `type=1`); the point estimate is
computed with the certified exact solver when k ≤ 3 (pass `--point-beta` to
reuse a known one); market membership comes from the groupIDs file.

## Per-replication solvers

- **subsampling**: batched DE (plateau-friendly, one population per
  replication), fp64-rescored, plus **exact spot-checks**: `--spot-checks N`
  random replications are re-solved with the certified k ≤ 3 sweep and must
  match; if the exact solver ever beats DE, the exact value replaces it and
  the miss is reported.
- **smoothed**: batched multi-start Adam on Φ(dot/h) per replication (the
  point estimate additionally anneals 8h₀ → h₀/8, mirroring
  `maximizeSmoothed`).
- **cjn**: batched DE on the bootstrap criterion (piecewise-constant + the
  quadratic recentering term; one population member is seeded at β̂). H by
  `--hest plugin` (kernel K′(u) = −uφ(u)) or `numder` (4-point second
  differences of the normalized score); `--bw` scalar or matrix
  (`"rot"` not ported — compute it with MSE-R/R/rot.R if needed);
  `--make-pos-def` applies the eigenvalue correction.

## Usage

```sh
cd MSE-Mathematica/python
../examples/.venv/bin/python -m msegpu.batched_cr ../examples/full25.dataArray.csv ../examples/full25.groupIDs.csv \
    --method all --ss-size 12 --B 200 --level 0.95 --make-pos-def --out full25cr
```

Outputs: intervals per coefficient printed per method;
`<out>.subsampling.estimates.csv`, `<out>.smoothed.estimates.csv`,
`<out>.cjn.estimates.csv` hold the raw per-replication betas plus
normalized/centered deviations for plotting (e.g. back in Mathematica).

Key options: `--asymptotics nests|coalitions`, `--pop/--gens` (DE),
`--spot-checks N`, `--point-beta b1 b2 ...`, `--hest`, `--bw`, `--seed`.

## Validation

`test_batched_cr.py` (15 checks): type-1 quantiles against hand values;
deterministic subsample masks; **all spot-checked replications match the
certified exact subsample optima**; interval shapes/normalizations mirror
the Mathematica formulas; bandwidth formula matches
`defaultSmoothBandwidth`; H plugin symmetric and consistent with numder;
PSD correction; CJN resampling semantics (M markets with replacement).

## Measured results (full25: 30625 ineqs, 25 markets, k=2; B=200, b=12, 95%)

Point estimate (certified exact): β̂ = (3.8335, 2.9240), score 29966/30625.

| method | b₁ interval | b₂ interval | runtime |
| --- | --- | --- | --- |
| subsampling, symmetric | [3.110, 4.557] | [2.147, 3.701] | ~18 min incl. 10 exact spot-checks (9/10 matched, 1 corrected); ~1 min with `--spot-checks 0` |
| subsampling, asymmetric | [3.048, 4.509] | [2.097, 3.686] | (same run) |
| smoothed, symmetric | [1.804, 5.526] | [1.747, 3.688] | **27 s** for all 200 replications |
| smoothed, asymmetric | [1.430, 2.794] | [1.657, 2.547] | (same run; see skew note below) |
| CJN bootstrap (bw=1, plugin, PSD) | [−0.364, 4.288] | [0.078, 3.475] | **7.8 s** for all 200 replications |

Observations worth knowing:

- **The exact spot-checks matter**: in the B=200 run one audited replication
  had a DE optimum below the certified exact subsample optimum; it was
  detected and replaced before the quantiles were computed (reported as
  9/10). On ~15k-row subsamples DE alone is not infallible.
- **Smoothed asymmetric skew**: the smoothed subsample estimates sit
  systematically above the full-sample smoothed point (per-subsample
  bandwidths h_m are larger since m < n, so subsample estimates carry more
  smoothing bias). The asymmetric interval then lies below the point — a
  faithful mirror of the smoothedSubsamplingCR formula, not a bug; prefer
  the symmetric summary here.
- **CJN width tracks the H bandwidth**: with the R-default bw=1 the
  quadratic is weak (H entries ~1e-3) and intervals are wide —
  sensitivity-check across bw values.

## Notes and caveats

- Market-level subsampling needs multi-market data (full25: 25 markets ✓;
  m1small has a single market and cannot be subsampled this way — same
  restriction as the Mathematica code).
- The smoothed point estimate maximizes the *smoothed* objective (like
  `maximizeSmoothed`) — it lands near, not at, the raw-score optimum by
  construction.
- CJN quasi-intervals depend on the H bandwidth; `bw=1` mirrors the R
  default but is arbitrary — sensitivity-check with a few values, or port
  ROT later.
- Naive quasi-posterior intervals from MCMC are NOT a substitute here;
  these three methods are the ones with cube-root-valid theory
  (Romano–Shaikh subsampling; Horowitz smoothing; CJN bootstrap).
