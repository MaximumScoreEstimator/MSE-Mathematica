# Bundled datasets — k = 1 … 5

Ready-to-run inputs for every algorithm in this folder, one pair per k:

    k<k>.dataArray.csv     numIneqs x (k+1), full float64 precision
    k<k>.groupIDs.csv      market id per inequality row

Regenerate everything deterministically with

```sh
../examples/.venv/bin/python -m msegpu.allalgos.make_datasets
```

which also writes the source `.dat` files (`import/synth_k<k>.dat`, precomp
format, readable by the Mathematica importer and by
`../../msegpu/build_dataarray.py`).

## How they are built

Match-structured, like the real MSE data: each market has n upstreams x n
downstreams with noAttr = k+1 pairwise distances ~ U[50, 150], identity
matching, and one factual-vs-swap inequality per upstream pair
(C(n,2) per market). A signal **β\*** is planted by boosting the matched
(diagonal) pairs' first distance — the coefficient-1 attribute — by
|N(μ, μ/2.5)| with μ tuned per k so β\* scores well above chance while the
certified optimum stays strictly below 100% (saturated fixtures are
trivial; these are not).

## The fixtures (certified by `exact_kgen`, cross-checked by the
specialized enumerators at k ≤ 3)

| k | file | ineqs | markets | planted β* | score at β* | certified optimum |
|---|---|---|---|---|---|---|
| 1 | `k1.*` | 210 | 2 × 15 up | (2.0) | 127 (60.5%) | **198** (94.3%) |
| 2 | `k2.*` | 210 | 2 × 15 up | (2.0, −1.0) | 160 (76.2%) | **209** (99.5%) |
| 3 | `k3.*` | 132 | 2 × 12 up | (1.5, −1.0, 0.5) | 94 (71.2%) | **131** (99.2%) |
| 4 | `k4.*` | 132 | 2 × 12 up | (2.0, −1.0, 0.5, −0.25) | 87 (65.9%) | **127** (96.2%) |
| 5 | `k5.*` | 90 | 2 × 10 up | (1.5, −1.0, 0.75, −0.5, 0.25) | 69 (76.7%) | **85** (94.4%) |

Note the gap between the β\* score and the optimum: with few inequalities
and k free parameters the empirical maximizer overfits well beyond the
planted signal — a faithful miniature of the maximum-score estimator's
finite-sample behavior.

k5 is the first fixture that separates the methods (30 s budgets, seed 7):
kgen certifies **85**; flat2_ascent and bnb reach 85, DE 84, MILP 83.

## Validation

```sh
../examples/.venv/bin/python tests/test_fixtures.py
```

checks, per k: files/shapes/groupIDs, planted signal present (> 55% at β\*),
certified optimum ≥ β\* score and < 100%, specialized exact == generic exact
(k ≤ 3), and DE / flat2 / bnb / milp all ≤ the certified optimum with
rescore-consistent betas.

## Example runs

```sh
../examples/.venv/bin/python -m msegpu.allalgos.exact_k1    tests/data/k1.dataArray.csv --groupids tests/data/k1.groupIDs.csv
../examples/.venv/bin/python -m msegpu.allalgos.exact_kgen  tests/data/k4.dataArray.csv --groupids tests/data/k4.groupIDs.csv
../examples/.venv/bin/python -m msegpu.allalgos.flat2_ascent tests/data/k5.dataArray.csv --groupids tests/data/k5.groupIDs.csv
```
