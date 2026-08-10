# Usage guide — GPU Maximum Score toolkit

A task-oriented walkthrough: from a raw data file to a certified maximum-score
estimate and confidence regions, from either a **Mathematica notebook** or the
**command line**. Reference docs live in `python/README.md` (commands, bridge
spec) and `python/docs/` (algorithms, certification math, CR methods).

## 0. Prerequisites

- Python venv with numpy / torch / highspy — the repo's historical venv is
  `examples/.venv`; to create a fresh one see `python/README.md` (Setup).
  A CUDA GPU helps but is not required (automatic CPU fallback).
- For the notebook bridge: Mathematica (tested on 11.3) with the `directory`
  global set as usual for this library.
- All command-line examples below run **from the `python/` directory**:

```sh
cd MSE-Mathematica/python
```

## 1. Five-minute sanity check

From a notebook:

```mathematica
directory = "/absolute/path/to/MSE-Mathematica/";
Get["mse.m", Path -> directory];       (* the usual library, optional here *)
Get["gpumax.m", Path -> directory];    (* the Python bridge *)
gpuSelfTest[]                          (* runs exact + DE on a tiny problem *)
```

`gpuSelfTest[]` printing `OK` proves the whole chain: venv found → bridge
runs → JSON comes back. From the shell, the equivalent is:

```sh
../examples/.venv/bin/python tests/test_bridge.py     # 11 checks
```

## 2. Getting a dataArray from your data

The toolkit's one input is the **dataArray**: a `numIneqs × noAttr` CSV of
attribute differences, one row per inequality. Row `r` is *satisfied* at
parameter vector β when `r · (1, β₁, …, β_k) ≥ 0` (ties count; the first
coefficient is fixed to 1, so β has length `noAttr − 1`). The optional
**groupIDs** CSV gives the market id of each row, needed for per-market
stats and for all confidence regions.

Three ways to produce these files:

**a) Pure Python, from a `.dat` file** (no Mathematica needed):

```sh
../examples/.venv/bin/python -m msegpu.build_dataarray \
    ../import/round1m5-1.xls.pre.dat ../examples/m5
# -> ../examples/m5.dataArray.csv, ../examples/m5.groupIDs.csv
```

**b) Via Mathematica, headless** (also exports golden objective samples for
cross-checking; needs a free kernel — close notebook windows first):

```sh
cd .. && wolframscript -file examples/export_dataArray.wls \
    import/round1m5-1.xls.pre.dat examples/m5 && cd python
```

**c) Directly from a notebook session** — skip files entirely: if you already
ran the classic pipeline (`import[...]; Cineqmembers[mate];
CpayoffMatrix[payoffDM]; CdataArray[payoffMatrix, Cx[noAttr-1]]`), pass the
`dataArray` global straight to the bridge (it does a bit-exact CSV handoff
under the hood):

```mathematica
res = gpuMaximize[dataArray, "exact"]
```

Bundled data you can practice on: `examples/m1small.*` (1 market, 1225
inequalities, k=2), `examples/full25.*` (25 markets, 30625 inequalities,
k=2), and synthetic k=1..5 fixtures in `python/tests/data/`.

## 3. Maximizing the score

### Which algorithm?

| Situation | Algorithm | Guarantee |
| --- | --- | --- |
| k ≤ 3 free coefficients | `"exact"` (auto-picks k1/k2/k3) | certified global optimum |
| k = 4–5, moderate size | `"exactKgen"` | certified, slower (vertex enumeration) |
| any k, want a certificate | `"milp"` (HiGHS) or `"bnb"` | certified when solved/closed |
| larger k, fast answer | `"de"` (plateau-aware DE), `"flat2Ascent"` | heuristic — compare seeds |
| quick scan / warm start | `"sobol"`, `"lineAscent"` | heuristic |
| audit-grade k ≤ 3 | `"exact"` with `"paranoid" -> True` | airtight fp bound + rational certificate (slow) |

`gpuAlgorithms[]` lists everything the bridge accepts.

### From a notebook

```mathematica
res = gpuMaximize[dataArray, "exact"];
res["bestCount"]    (* e.g. 29966 *)
res["total"]        (* e.g. 30625 *)
res["bestBeta"]     (* {3.833..., 2.924...} *)
res["certified"]    (* True for the exact family / closed BnB *)

(* heuristics take options; per-market stats come from a groupIDs vector *)
gpuMaximize[dataArray, "de", "gens" -> 600, "seed" -> 7]
gpuMaximize[dataArray, groupIDs, "milp", "timeLimit" -> 60]
```

Options are camelCase on the Mathematica side and translated automatically
(`"timeLimit"` → `time_limit`); ALL-CAPS names (`"B"`, `"F"`, `"CR"`) pass
through unchanged. On any Python-side failure you get `$Failed` plus a
`gpuMaximize::pyerr` message carrying the real error text — never a silent
wrong answer.

### From the command line

```sh
# certified exact, per-market breakdown, expected 1203/1225:
../examples/.venv/bin/python -m msegpu.gpu_maxscore ../examples/m1small.dataArray.csv \
    --golden ../examples/m1small.golden.csv --groupids ../examples/m1small.groupIDs.csv

# any single algorithm, same data contract:
../examples/.venv/bin/python -m msegpu.allalgos.de  ../examples/full25.dataArray.csv --gens 600
../examples/.venv/bin/python -m msegpu.allalgos.milp ../examples/full25.dataArray.csv --time-limit 60
```

Every algorithm reports the **fp64-rescored** count at its β — the number
printed is always the plain objective, never an internal claim. Expected
optima for all bundled datasets are listed in `python/README.md`.

### Reading the result

- `bestCount / total` — inequalities satisfied at the optimum (the maximum
  score). `certified -> True` means this is the proven global maximum.
- `bestBeta` — the free coefficients; the full parameter vector is
  `(1, bestBeta…)`. Any positive rescaling is equivalent (that's why the
  first coefficient is pinned).
- The exact solvers return an *interior* point of the optimal cell, so
  rescoring `bestBeta` in Mathematica (`objective[dataArray, β…]`)
  reproduces `bestCount` exactly.

## 4. Confidence regions

All three methods need **multi-market data** (a groupIDs file with several
markets — `full25` works, `m1small` cannot be subsampled). All replications
run in one GPU batch, so B = 200 takes seconds-to-minutes, not hours.

| Method | Mirrors | Use when |
| --- | --- | --- |
| `"subsampling"` | `pointIdentifiedCR` (confidence.m) | the standard choice; Romano–Shaikh subsampling of the raw estimator |
| `"smoothed"` | `smoothedSubsamplingCR` (smoothed.m) | you want Horowitz smoothed-score inference (different, smoothed point estimate) |
| `"cjn"` | `cubeRootBootstrapCR` (MSE-R) | Cattaneo–Jansson–Nagasawa cube-root bootstrap; sensitivity-check `bw` |

### From a notebook

```mathematica
cr = gpuCR[dataArray, groupIDs, "subsampling",
      "B" -> 200, "ssSize" -> 12, "level" -> 0.95];
cr["pointBeta"]        (* the estimate the region centers on *)
cr["symmetricCi"]      (* {k, 2} matrix: prefer this summary *)
cr["asymmetricCi"]     (* reflected/basic form *)
cr["estimates"]        (* B × k per-replication betas, ready to plot *)

gpuCR[dataArray, groupIDs, "cjn", "B" -> 200, "bw" -> 1.0,
  "makePosDef" -> True, "pointBeta" -> res["bestBeta"]]   (* key: "cr" *)
```

Passing `"pointBeta"` (from a §3 run) skips recomputing the point estimate.

### From the command line

```sh
../examples/.venv/bin/python -m msegpu.batched_cr \
    ../examples/full25.dataArray.csv ../examples/full25.groupIDs.csv \
    --method all --ss-size 12 --B 200 --level 0.95 --make-pos-def --out full25cr
```

Prints the intervals per method and writes
`full25cr.{subsampling,smoothed,cjn}.estimates.csv` (per-replication betas)
for plotting. Useful flags: `--spot-checks N` (re-solve N random
replications with the certified exact sweep and reconcile — the honesty
check; default 10, `0` for speed), `--asymptotics nests|coalitions`,
`--hest plugin|numder`, `--bw`, `--seed`.

### Caveats worth knowing

- The three methods are **not** statistically interchangeable: subsampling
  and CJN target the raw max-score estimator (cube-root asymptotics); the
  smoothed CR targets the *smoothed* estimator, whose point estimate lands
  near, not at, the raw optimum, and its asymmetric interval can sit
  skewed — prefer the symmetric summary there.
- CJN width tracks the `bw` bandwidth (default 1.0 mirrors the R default
  but is arbitrary) — try a few values before trusting the width.

## 5. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `gpuMaximize` returns `$Failed` with a `pyerr` message | Read the message — it is the Python error (bad option name, missing venv, malformed data). `gpuAlgorithms[]` shows valid names; option keys are validated, never silently dropped. |
| `$Failed` with "no JSON produced — is the venv set up?" | The bridge could not run Python at all. Set `gpuPythonExecutable = "/path/to/python"` or create the venv per `python/README.md`. |
| `wolframscript` hangs / empty output | The Mathematica 11.3 kernel license is held by an open front end. Close a notebook window; preflight with `timeout 20 wolframscript -code 'Print[7*6]'` (must print 42). |
| `free(): double free detected in tcache 2` on stderr | Harmless CUDA teardown noise *after* results are written (documented in `python/README.md` Cautions). Results and exit codes are unaffected. |
| Out-of-memory on GPU | Another process holds VRAM (check `nvidia-smi`). Chunk sizes adapt automatically, but don't run two `--paranoid` jobs at once. |
| `--paranoid` on big data takes forever | Expected — hours-scale on `full25`; it rigorously bounds ~5×10⁸ vertex pairs. Run once, in the background. |
| Suspicious results after edits | Run the test suites (`python/README.md` Tests, 137 checks total) — they pin every algorithm against certified optima. |

## 6. Where everything lives

| Path | What |
| --- | --- |
| `gpumax.m` | the Mathematica bridge (hand-maintained; load with `Get`) |
| `python/msegpu/` | the package: core, `allalgos/` (13 algorithms), `bridge` |
| `python/README.md` | setup, every runnable command, bridge JSON spec, old→new path table |
| `python/docs/` | algorithm survey, certification math, CR methods, per-algorithm READMEs |
| `python/tests/` | 6 suites, runnable directly with the venv python |
| `testing/t_gpumax.wls` | headless end-to-end bridge test |
| `RELEASE.md` | publishing checklist (force-push after the history rewrite) |
