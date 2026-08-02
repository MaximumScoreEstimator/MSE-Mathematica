# GPU maximization of the (unsmoothed) Maximum Score objective

Python/PyTorch port of the Mathematica objective

```mathematica
objective[dataArray_, b__] := Total@UnitStep@(dataArray . Prepend[{b}, coefficient1])
```

The score (number of satisfied inequalities, ties `>= 0` count as satisfied) is
**maximized**. The workflow is: export `dataArray` from Mathematica to CSV
(full float64 round-trip precision, verified bit-exact), then search / certify
on the GPU in Python.

For `noAttr == 3` (two free parameters) the tool computes the **certified
global optimum**: the score is piecewise constant on the cells of the line
arrangement `{a0 + a1 b1 + a2 b2 = 0}`, the maximum is attained at an
arrangement vertex, every vertex is swept on the GPU in fp64, and all
near-optimal candidates are re-verified in exact rational arithmetic.
See `gpu_maxscore_certification.md` for exactly what the certificate proves,
the proof sketch, and its one explicitly-stated numerical assumption (removed
entirely by `--paranoid`); see `gpu_maxscore_algorithms.md` for the algorithm
stack used at k = 2, step by step with code locations and complexity.

## Files (paths relative to `MSE-Mathematica/`)

| file | role |
| --- | --- |
| `examples/export_dataArray.wls` | Mathematica → CSV exporter (dataArray, groupIDs, golden reference counts) |
| `python/msegpu/gpu_maxscore.py` | GPU maximizer, k = 2 exact: batch scorer, Sobol scan, differential evolution, certified enumeration |
| `python/msegpu/gpu_maxscore_k3.py` | k = 3 exact (noAttr == 4): plane-restriction recursion onto the k = 2 sweep, rational certification, `--paranoid` |
| `python/msegpu/build_dataarray.py` | Python dataArray builder from a precomp `.dat` (proven bitwise-equal to the Mathematica export on m1small) |
| `python/tests/test_gpu_maxscore.py` | k = 2 validation suite (19 checks) |
| `python/tests/test_gpu_maxscore_k3.py` | k = 3 validation suite (12 checks) |
| `examples/m12s4.*`, `examples/m1s4.*` | k = 3 fixtures: `import/synth4attr.m12.dat` (66 ineqs) and `import/round1m1-1.small.4attr.dat` (1225 ineqs, market-1 data + seeded 4th distance) |
| `python/msegpu/allalgos/` | one-module-per-algorithm library for ANY k — exact enumerators (k1/k2/k3/generic), MILP (HiGHS), geometric branch-and-bound, VC subsample-exact, line/2-flat exact ascent, DE, Sobol, tempered MCMC, smoothing continuation — each with its own README; see `python/docs/allalgos/README.md` |
| `examples/m1small.dataArray.csv`, `examples/m1small.golden.csv`, `examples/m1small.groupIDs.csv` | fixtures: `import/round1m1-1.small.xls.pre.dat` (market 1 only, 1225 inequalities) |
| `examples/full25.dataArray.csv`, `examples/full25.golden.csv`, `examples/full25.groupIDs.csv` | fixtures: `import/round1m1-1.xls.pre.dat` (25 markets, 30625 inequalities) |

## Prerequisites

- Python venv at `examples/.venv` with `numpy` and `torch` (CUDA wheel —
  already installed; torch bundles its own CUDA runtime, no system toolkit
  needed). Falls back to CPU automatically if no GPU is present.
- `wolframscript` on the PATH (only needed to export new datasets).

Always use the venv interpreter: `../examples/.venv/bin/python` (run from
`python/`), not system `python3`.

## Running

```sh
cd /home/tchr/ApparentServices/MSE/MSE-Mathematica/python

# validation suite (~30 s, must print ALL TESTS PASSED)
../examples/.venv/bin/python tests/test_gpu_maxscore.py

# market 1: golden check + Sobol + DE + certified exact optimum (~4 s)
../examples/.venv/bin/python -m msegpu.gpu_maxscore ../examples/m1small.dataArray.csv \
    --golden ../examples/m1small.golden.csv --groupids ../examples/m1small.groupIDs.csv

# k = 3 (noAttr == 4 dataArray): certified + airtight exact optimum
../examples/.venv/bin/python tests/test_gpu_maxscore_k3.py               # k=3 suite (~1 min)
../examples/.venv/bin/python -m msegpu.gpu_maxscore_k3 ../examples/m12s4.dataArray.csv --paranoid
../examples/.venv/bin/python -m msegpu.gpu_maxscore_k3 ../examples/m1s4.dataArray.csv --paranoid --progress

# full 25 markets (~3.5 min, of which ~200 s is the exact sweep)
../examples/.venv/bin/python -m msegpu.gpu_maxscore ../examples/full25.dataArray.csv \
    --golden ../examples/full25.golden.csv --groupids ../examples/full25.groupIDs.csv
```

### CLI options

| option | meaning |
| --- | --- |
| `--golden g.csv` | first prove the Python scorer reproduces Mathematica's `objective` exactly on the 67 reference points (recommended; aborts on mismatch) |
| `--groupids g.csv` | print per-market satisfied/total at the best β (the `objectiveV` equivalent) |
| `--skip-exact` | only the fast stochastic passes (Sobol + DE), skip the certified sweep |
| `--paranoid` | mathematically airtight certificate: a rigorous error-bounded pass proves an upper bound for EVERY arrangement vertex, so each pair is either provably ≤ the optimum or exactly verified — no fp64 margin assumption. Adds ~1 s at 1225 inequalities; at 30625 it must bound 4.7×10⁸ pairs × 30625 rows (~10¹³ elements) — **hours on a 6 GB laptop GPU**, so reserve it for when airtightness is genuinely needed (the default margin-based certificate already stands) |
| `--sobol N` | number of Sobol points (default 131072) |
| `--de-pop P --de-gens G` | DE population / generations (default 128 / 300) |
| `--box lo hi` | search box for Sobol and DE (default −10 10); the exact method ignores it — the sweep is unbounded by construction |
| `--seed N` | seed for the stochastic searches |

### Reading the output

- `sobol` / `DE` — heuristic scores; fp32 search, best point re-scored in fp64.
- `exact ... CERTIFIED` — the true global maximum. Supporting fields:
  - `fp64 sweep estimate` — best vertex score from the fp64 sweep (should equal the certified count);
  - `N candidates rationally verified` — vertices within the safety margin that were re-scored in exact rational arithmetic;
  - `M optimal vertices` — how many arrangement vertices attain the maximum (the argmax is a region; this hints at its extent);
  - `interior beta: True` — the reported β̂ was nudged off the vertex into the optimal cell, so a plain fp64 re-score reproduces the certified count exactly.

## Exporting a new dataset

```sh
cd /home/tchr/ApparentServices/MSE/MSE-Mathematica
wolframscript -file examples/export_dataArray.wls import/round1m5-1.xls.pre.dat examples/m5
cd python
../examples/.venv/bin/python -m msegpu.gpu_maxscore ../examples/m5.dataArray.csv \
    --golden ../examples/m5.golden.csv --groupids ../examples/m5.groupIDs.csv
```

(Pure-Python alternative, no Mathematica kernel needed: `../examples/.venv/bin/python
-m msegpu.build_dataarray ../import/round1m5-1.xls.pre.dat ../examples/m5`, run from
`python/` — proven bitwise-equal to the Mathematica export on m1small.)

The exporter runs the canonical pipeline headless — `import[..., "precomp"]` →
`Cineqmembers[mate]` → `CpayoffMatrix[payoffDM]` → `CdataArray[payoffMatrix,
Cx[noAttr-1]]` — and writes three CSVs. Note the `CpayoffMatrix` step:
`CdataArray`'s first argument must be the `payoffMatrix` array itself (it
Part-indexes it internally); passing `payoffDM[##]&` silently yields a
symbolic, non-numeric dataArray.

## Conventions (must match Mathematica)

- `dataArray` rows = inequalities, columns = attributes (transpose of the R package).
- Extended vector = `(coefficient1, b1, ..., bk)` with `coefficient1 = 1`.
- Ties count as satisfied: `UnitStep[0] == 1` → `dot >= 0`.
- CSV precision: Mathematica's CSV export writes shortest-round-trip decimals,
  so float64 values survive exactly. This matters because the objective is a
  step function — a truncated export could flip counts of near-tie rows.

## Reference results (2026-07-07, RTX 3060 Laptop 6 GB)

| dataset | Sobol 2¹⁷ | DE | certified exact | β̂ (certified, interior) |
| --- | --- | --- | --- | --- |
| market 1 (1225) | 1203 (0.08 s) | 1203 (0.26 s) | **1203** (2.9 s, 8 optimal vertices) | (5.112, 3.527) |
| full 25 markets (30625) | 29963 (0.45 s) | 29966 (0.36 s) | **29966** (198 s, 3 optimal vertices) | (3.833, 2.924) |

Known discrepancy: the earlier HiGHS MILP (`round1m1-1_maxscore.mps`,
`exportMaxScoreMPS`) reported "certified full score" 28874, but its own
solution β = (3.85104, 2.93907) truly scores 29965/30625 on the full
dataArray — near-optimal β, inconsistent MPS weight/BaseScore bookkeeping.
`exportMaxScoreMPS` needs review before trusting its objective values.
