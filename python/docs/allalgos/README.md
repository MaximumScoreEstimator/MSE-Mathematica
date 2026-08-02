# allalgos — Maximum Score maximization algorithms

One module + one README per algorithm, all sharing the same input contract
and CLI. The objective everywhere is the MSE score

    S(β) = #{ rows c : rowᶜ · (1, β₁, …, β_k) ≥ 0 }        (ties count)

maximized over β ∈ R^k, exactly matching Mathematica's
`objective[dataArray, b1, …, bk]` (verified integer-for-integer via the
golden fixtures).

## Input contract

- **dataArray CSV** — `numIneqs × noAttr` full-precision floats; column 1 is
  the attribute whose coefficient is fixed to 1. Produced by
  `../../../examples/export_dataArray.wls` (Mathematica) or
  `../../msegpu/build_dataarray.py`
  (pure Python, proven bitwise-equal to the Mathematica export).
- **groupIDs CSV** (optional) — market id per row, for per-market stats.

## Common CLI

```sh
cd MSE-Mathematica/python
../examples/.venv/bin/python -m msegpu.allalgos.<algo> <dataArray.csv> [--groupids g.csv] [options]
```

Every module also exposes `solve(A, **options) -> dict(best_count,
best_beta, …)` for programmatic use; `best_beta` always reproduces
`best_count` under plain fp64 scoring (`common.rescore`).

## The algorithms, by guarantee

| module | guarantee | k | scaling limit |
| --- | --- | --- | --- |
| `exact_k1.py` | certified global optimum | 1 | none (O(N log N)) |
| `exact_k2.py` | certified (+ airtight `--paranoid`) | 2 | N ~ 10⁵ |
| `exact_k3.py` | certified (+ airtight `--paranoid`) | 3 | N ~ 10³–10⁴ |
| `exact_kgen.py` | certified global optimum | any | C(L,k) ≲ 10⁸ vertices |
| `milp.py` | certified within box (solver-tolerance caveat) | any | N ~ 10³–10⁴ binaries |
| `bnb.py` | certified within box, anytime gap | any | k ≲ 6–8, data-dependent |
| `vc_subsample.py` | additive ε·N guarantee (whp) | any | none |
| `flat2_ascent.py` | exact at k=2; within-flat exact moves | any | none |
| `line_ascent.py` | exact 1D moves, no global certificate | any | none |
| `de.py` | heuristic | any | none |
| `sobol.py` | heuristic | any | none |
| `smooth_cont.py` | heuristic (Horowitz continuation) | any | none |
| `mcmc_lte.py` | heuristic (+ quasi-posterior draws) | any | none |

## Which to use

- **k ≤ 3** → the specialized exact enumerators; `--paranoid` if you need an
  assumption-free certificate.
- **k = 4–5, N ≲ 2000** → `milp.py` (certified) or `exact_kgen.py` when
  C(L,k) is small enough; `bnb.py` as a solver-free alternative.
- **k = 4–10, large N** → `de.py` + `flat2_ascent.py` as the production
  answer; `vc_subsample.py` or `milp.py` on subsamples for a guaranteed
  bracket.
- **k ≥ 10** → heuristics only (`de`, `smooth_cont`, `mcmc_lte`, polished by
  `line_ascent`/`flat2_ascent`); certificates are out of reach in principle
  (maximum-agreement halfspace is NP-hard, even to approximate).

## Measured results (reference fixtures, RTX 3060 Laptop 6 GB)

Fixtures: `../../../examples/m1small.dataArray.csv` (1225×3, k=2, certified
optimum **1203**, airtight) and `../../../examples/m12s4.dataArray.csv`
(66×4, k=3, certified optimum **45**, airtight). Every algorithm below
reached the true optimum on both applicable fixtures — the differences are
guarantees and time.

| module | m1small (k=2) | m12s4 (k=3) |
| --- | --- | --- |
| exact_k2 | **1203** certified, 3–5 s | — |
| exact_k3 | — | **45** certified, 3.7 s |
| exact_kgen | **1203**, 4.1 s (750k vertices) | **45**, 1.0 s (46k vertices) |
| milp | **1203**, 1.6 s (claim == rescore) | **45**, 4.2 s |
| bnb | **1203**, 1.6 s, tree CLOSED | **45**, 2.1 s, tree CLOSED (804 nodes) |
| sobol | **1203**, 0.1 s | — |
| de | **1203**, 2.9 s | **45**, 2.9 s |
| line_ascent | **1203**, 4.6 s | **45**, 4.3 s |
| flat2_ascent | **1203**, 0.1 s (exact at k=2) | **45**, 9.8 s |
| mcmc_lte | **1203**, 19 s | — |
| smooth_cont | **1203**, 2.5 s | **45**, 1.3 s |
| vc_subsample | **1203**, 2.4 s (ε bound reported) | — |

## Bundled datasets (k = 1 … 5)

`k1.dataArray.csv` + `k1.groupIDs.csv` through `k5.*` — match-structured
synthetic markets with a planted β\* per k, certified optima documented in
`DATA.README.md`, regenerable with `make_datasets.py` (sources in
`import/synth_k<k>.dat`). Every algorithm here runs on them out of the box.

## Testing

```sh
../examples/.venv/bin/python tests/test_allalgos.py    # 32 checks vs certified anchors
../examples/.venv/bin/python tests/test_fixtures.py    # 48 checks on the k=1..5 datasets
```

The suites pin every algorithm against certified optima, verify
`best_beta` rescoring consistency, MILP claim-vs-rescore honesty, B&B bound
validity, cross-method agreement per k, and per-market reporting.
