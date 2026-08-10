# msegpu — GPU Maximum Score toolkit

GPU maximization + confidence regions for the MSE. Callable from Mathematica
via `gpumax.m` (repo root) or directly from the command line. New here?
The task-oriented walkthrough is `../USAGE.md`; this file is the reference.

## Setup

    python3 -m venv .venv          # or reuse ../examples/.venv (its historical home)
    .venv/bin/pip install -r requirements.txt

No install step is needed to run: every command below is executed from this
`python/` directory, which puts `msegpu` on the import path. Note that
`pip install torch` pulls the CUDA-enabled Linux wheel by default (~2.5 GB
download); the toolkit runs fine on CPU-only torch too, falling back
automatically when no GPU is present.

## Tests

    ../examples/.venv/bin/python tests/test_gpu_maxscore.py      # 19 checks
    ../examples/.venv/bin/python tests/test_gpu_maxscore_k3.py   # 12 checks
    ../examples/.venv/bin/python tests/test_allalgos.py          # 32 checks
    ../examples/.venv/bin/python tests/test_fixtures.py          # 48 checks
    ../examples/.venv/bin/python tests/test_batched_cr.py        # 15 checks
    ../examples/.venv/bin/python tests/test_bridge.py            # 11 checks (bridge JSON contract)

## Command reference

All commands below are run from this `python/` directory. Data fixtures
(`m1small*`, `full25*`, `m1s4*`, `m12s4*`) live in `../examples/`, unchanged;
the k=1..5 synthetic fixtures live in `tests/data/`. Interpreter throughout:
`../examples/.venv/bin/python` (its historical home; a fresh `.venv` here
works identically).

### Algorithms (`msegpu.allalgos`, 13 modules, shared CLI)

Expected certified/measured optimum in the comment (see
`python/docs/allalgos/DATA.README.md`).

```sh
# exact / certified
../examples/.venv/bin/python -m msegpu.allalgos.exact_k1   tests/data/k1.dataArray.csv --groupids tests/data/k1.groupIDs.csv   # 198/210, <1 s
../examples/.venv/bin/python -m msegpu.allalgos.exact_k2   tests/data/k2.dataArray.csv --groupids tests/data/k2.groupIDs.csv   # 209/210
../examples/.venv/bin/python -m msegpu.allalgos.exact_k3   tests/data/k3.dataArray.csv --groupids tests/data/k3.groupIDs.csv   # 131/132
../examples/.venv/bin/python -m msegpu.allalgos.exact_kgen tests/data/k4.dataArray.csv --groupids tests/data/k4.groupIDs.csv   # 127/132
../examples/.venv/bin/python -m msegpu.allalgos.exact_kgen tests/data/k5.dataArray.csv --groupids tests/data/k5.groupIDs.csv   # 85/90

# certified general-purpose
../examples/.venv/bin/python -m msegpu.allalgos.milp tests/data/k4.dataArray.csv --time-limit 60    # claim vs rescore printed
../examples/.venv/bin/python -m msegpu.allalgos.bnb  tests/data/k5.dataArray.csv                    # 85, closed=True

# guaranteed-approximate
../examples/.venv/bin/python -m msegpu.allalgos.vc_subsample tests/data/k2.dataArray.csv --m 100 --B 6   # eps bound printed

# heuristics (compare against the certified numbers above)
../examples/.venv/bin/python -m msegpu.allalgos.de           tests/data/k5.dataArray.csv            # 84-85
../examples/.venv/bin/python -m msegpu.allalgos.sobol        tests/data/k2.dataArray.csv
../examples/.venv/bin/python -m msegpu.allalgos.line_ascent  tests/data/k3.dataArray.csv
../examples/.venv/bin/python -m msegpu.allalgos.flat2_ascent tests/data/k5.dataArray.csv            # 85 — best heuristic here
../examples/.venv/bin/python -m msegpu.allalgos.mcmc_lte     tests/data/k2.dataArray.csv
../examples/.venv/bin/python -m msegpu.allalgos.smooth_cont  tests/data/k4.dataArray.csv
```

### Core CLIs (`msegpu.gpu_maxscore`, `msegpu.gpu_maxscore_k3`)

Real data, certified answers 1203/1225 (market 1) and 29966/30625 (all 25
markets); k=3 fixture 45/66 airtight:

```sh
../examples/.venv/bin/python -m msegpu.gpu_maxscore    ../examples/m1small.dataArray.csv --golden ../examples/m1small.golden.csv --groupids ../examples/m1small.groupIDs.csv   # 1203/1225, ~4 s
../examples/.venv/bin/python -m msegpu.gpu_maxscore    ../examples/m1small.dataArray.csv --golden ../examples/m1small.golden.csv --paranoid                                    # airtight, ~5 s
../examples/.venv/bin/python -m msegpu.gpu_maxscore    ../examples/full25.dataArray.csv  --golden ../examples/full25.golden.csv  --groupids ../examples/full25.groupIDs.csv    # 29966/30625, ~3.5 min
../examples/.venv/bin/python -m msegpu.gpu_maxscore_k3 ../examples/m1s4.dataArray.csv  --groupids ../examples/m1s4.groupIDs.csv --progress                                     # k=3, ~1 min
../examples/.venv/bin/python -m msegpu.gpu_maxscore_k3 ../examples/m12s4.dataArray.csv --paranoid                                                                               # 45/66 airtight, ~5 s
```

### CR pipeline (`msegpu.batched_cr`)

All B replications maximized simultaneously on the GPU (subsampling /
smoothed / CJN cube-root bootstrap). Needs multi-market data (use `full25`,
not `m1small`); see `python/docs/batched_cr.README.md`.

```sh
../examples/.venv/bin/python -m msegpu.batched_cr ../examples/full25.dataArray.csv ../examples/full25.groupIDs.csv \
    --method all --ss-size 12 --B 200 --make-pos-def --out full25cr            # all three CRs
../examples/.venv/bin/python -m msegpu.batched_cr ../examples/full25.dataArray.csv ../examples/full25.groupIDs.csv \
    --method subsampling --B 500 --spot-checks 0                               # fast, no exact spot-checks
```

### Regenerating data

```sh
../examples/.venv/bin/python -m msegpu.allalgos.make_datasets                              # k=1..5 datasets (seeded, deterministic) -> tests/data/, ../import/
../examples/.venv/bin/python -m msegpu.build_dataarray ../import/round1m5-1.xls.pre.dat ../examples/m5  # any .dat -> CSVs, pure Python
```

Same export via Mathematica (adds true golden reference counts), run from the
repo root:

```sh
cd .. && wolframscript -file examples/export_dataArray.wls import/round1m5-1.xls.pre.dat examples/m5
```

### Cautions

- The `wolframscript` exporter needs a free kernel — the Mathematica 11.3
  license kernel limit means open front-end sessions block it (it falls
  into an activation prompt). Close a Mathematica window first, or use
  `msegpu.build_dataarray` (pure Python, proven bitwise-equal on m1small).
- `msegpu.gpu_maxscore` on `full25` with `--paranoid` needs **hours** on a
  6 GB laptop GPU (it rigorously bounds 4.7×10⁸ vertex pairs × 30625 rows).
  Run it once, in the background, and don't start a second copy — two
  paranoid runs fight for VRAM.
- Every command accepts `--groupids` for per-market stats and `--seed N`
  to vary the stochastic methods. Full option lists: each
  `python/docs/allalgos/<algo>.README.md`; concepts: `python/docs/gpu_maxscore.md`,
  `python/docs/gpu_maxscore_algorithms.md`, `python/docs/gpu_maxscore_certification.md`,
  `python/docs/allalgos/README.md`, `python/docs/allalgos/DATA.README.md`.
- **Known environment quirk.** On some CUDA setups (observed: RTX 3060
  laptop, torch 2.12.1), the `msegpu.bridge` subprocess can print
  `free(): double free detected in tcache 2` to stderr during Python
  interpreter/CUDA-context teardown, *after* the result JSON has already
  been written. Results and exit codes are unaffected; `gpumax.m`'s
  `gpuRun` reads the JSON before this message can matter, so it's safe to
  ignore.

## Bridge spec (`msegpu.bridge` / `msegpu.bridge_cr`)

The machine-facing JSON entry point — the ONE interface `gpumax.m` calls
(never invoke the algorithm/CR modules directly from Mathematica):

    python -m msegpu.bridge --task maximize --algo exact_k2 \
        --data dA.csv [--groupids g.csv] --out res.json \
        [--options '{"gens": 600}']
    python -m msegpu.bridge --task cr --method subsampling \
        --data dA.csv --groupids g.csv --out res.json \
        [--options '{"B": 200, "ss_size": 12}']
    python -m msegpu.bridge --list

Success and failure both write JSON to `--out` (and print it to stdout):
`{"ok": true, ...}` or `{"ok": false, "error": "...", "traceback": "..."}`
with exit code 1 — the caller always has a JSON file to read. Option keys
are validated against the target `solve()` / CR-function signature; unknown
keys are an error, never silently dropped.

**`--task maximize` result** (`algo` omitted/`"exact"` auto-picks
`exact_k1`/`exact_k2`/`exact_k3`/`exact_kgen` by `noAttr`):

    {
      "ok": true, "task": "maximize", "algo": "exact_k2",
      "best_count": 1203, "total": 1225, "best_beta": [5.112, 3.527],
      "certified": true, "elapsed_s": 2.9,
      "per_market": [...] | null,   // present iff --groupids given
      "extras": {...}               // algo-specific fields (closed, margin, ...)
    }

**`--task cr` result** (`method` one of `subsampling` / `smoothed` / `cjn`):

    {
      "ok": true, "task": "cr", "method": "subsampling", "elapsed_s": 27.4,
      ...method-specific interval/point-estimate fields...,
      "estimates_csv": "/abs/path/full25cr.subsampling.estimates.csv"
    }

**`--list`**: `{"ok": true, "algos": ["exact", <13 module names>],
"cr_methods": ["cjn", "smoothed", "subsampling"]}`.

## Calling from Mathematica

    directory = "/absolute/path/to/MSE-Mathematica/";
    Get["gpumax.m", Path -> directory];
    gpuSelfTest[]
    res = gpuMaximize[dataArray, "exact"];      (* res["bestCount"], res["bestBeta"] *)
    cr = gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12];

`gpuMaximize`/`gpuCR` shell out to `python -m msegpu.bridge` via
`RunProcess`, so the venv above (or one at `../examples/.venv`) must exist.

## Was → is: old `examples/` invocations vs the new layout

| old (examples/) | new (run from python/) |
| --- | --- |
| `./.venv/bin/python gpu_maxscore.py ...` | `../examples/.venv/bin/python -m msegpu.gpu_maxscore ...` |
| `./.venv/bin/python gpu_maxscore_k3.py ...` | `... -m msegpu.gpu_maxscore_k3 ...` |
| `./.venv/bin/python batched_cr.py ...` | `... -m msegpu.batched_cr ...` |
| `./.venv/bin/python build_dataarray.py ...` | `... -m msegpu.build_dataarray ...` |
| `./.venv/bin/python allalgos/<algo>.py ...` | `... -m msegpu.allalgos.<algo> ...` |
| `./.venv/bin/python allalgos/make_datasets.py` | `... -m msegpu.allalgos.make_datasets` |
| `./.venv/bin/python test_*.py`, `allalgos/test_*.py` | `... tests/test_*.py` |
| data `m1small*/full25*/m1s4*/m12s4*` | unchanged, still in `examples/` |
| fixtures `allalgos/k{1..5}.*.csv` | `python/tests/data/` |
| docs `examples/*.md`, `allalgos/*.README.md` | `python/docs/` |
