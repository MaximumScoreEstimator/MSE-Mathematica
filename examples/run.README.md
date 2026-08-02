# Ready-to-run commands — GPU Maximum Score toolkit

All commands assume you start from the examples directory:

```sh
cd /home/tchr/ApparentServices/MSE/MSE-Mathematica/examples
```

## Test suites (prove everything works; ~1–2 min each)

```sh
./.venv/bin/python test_gpu_maxscore.py          # k=2 core: 19 checks -> ALL TESTS PASSED
./.venv/bin/python test_gpu_maxscore_k3.py       # k=3 core: 12 checks
./.venv/bin/python allalgos/test_allalgos.py     # all 13 algorithms: 32 checks
./.venv/bin/python allalgos/test_fixtures.py     # k=1..5 datasets: 45 checks
```

## Each algorithm on its natural bundled dataset

Expected certified optimum in the comment (see `allalgos/DATA.README.md`).

```sh
# exact / certified
./.venv/bin/python allalgos/exact_k1.py   allalgos/k1.dataArray.csv --groupids allalgos/k1.groupIDs.csv   # 198/210, <1 s
./.venv/bin/python allalgos/exact_k2.py   allalgos/k2.dataArray.csv --groupids allalgos/k2.groupIDs.csv   # 209/210
./.venv/bin/python allalgos/exact_k3.py   allalgos/k3.dataArray.csv --groupids allalgos/k3.groupIDs.csv   # 131/132
./.venv/bin/python allalgos/exact_kgen.py allalgos/k4.dataArray.csv --groupids allalgos/k4.groupIDs.csv   # 127/132
./.venv/bin/python allalgos/exact_kgen.py allalgos/k5.dataArray.csv --groupids allalgos/k5.groupIDs.csv   # 85/90

# certified general-purpose
./.venv/bin/python allalgos/milp.py allalgos/k4.dataArray.csv --time-limit 60    # claim vs rescore printed
./.venv/bin/python allalgos/bnb.py  allalgos/k5.dataArray.csv                    # 85, closed=True

# guaranteed-approximate
./.venv/bin/python allalgos/vc_subsample.py allalgos/k2.dataArray.csv --m 100 --B 6   # eps bound printed

# heuristics (compare against the certified numbers above)
./.venv/bin/python allalgos/de.py           allalgos/k5.dataArray.csv            # 84-85
./.venv/bin/python allalgos/sobol.py        allalgos/k2.dataArray.csv
./.venv/bin/python allalgos/line_ascent.py  allalgos/k3.dataArray.csv
./.venv/bin/python allalgos/flat2_ascent.py allalgos/k5.dataArray.csv            # 85 — best heuristic here
./.venv/bin/python allalgos/mcmc_lte.py     allalgos/k2.dataArray.csv
./.venv/bin/python allalgos/smooth_cont.py  allalgos/k4.dataArray.csv
```

## Real data (certified answers: 1203/1225 and 29966/30625)

```sh
./.venv/bin/python gpu_maxscore.py m1small.dataArray.csv --golden m1small.golden.csv --groupids m1small.groupIDs.csv   # ~4 s
./.venv/bin/python gpu_maxscore.py m1small.dataArray.csv --golden m1small.golden.csv --paranoid                        # airtight, ~5 s
./.venv/bin/python gpu_maxscore.py full25.dataArray.csv  --golden full25.golden.csv  --groupids full25.groupIDs.csv    # ~3.5 min
./.venv/bin/python gpu_maxscore_k3.py m1s4.dataArray.csv --groupids m1s4.groupIDs.csv --progress                       # k=3, ~1 min
./.venv/bin/python gpu_maxscore_k3.py m12s4.dataArray.csv --paranoid                                                   # 45/66 airtight, ~5 s
```

## Batched confidence regions (subsampling / smoothed / CJN bootstrap)

```sh
./.venv/bin/python test_batched_cr.py                                          # 12 checks, ~3 min
./.venv/bin/python batched_cr.py full25.dataArray.csv full25.groupIDs.csv \
    --method all --ss-size 12 --B 200 --make-pos-def --out full25cr            # all three CRs
./.venv/bin/python batched_cr.py full25.dataArray.csv full25.groupIDs.csv \
    --method subsampling --B 500 --spot-checks 0                               # fast, no exact spot-checks
```

Needs multi-market data (use full25, not m1small). See `batched_cr.README.md`.

## Regenerating data

```sh
./.venv/bin/python allalgos/make_datasets.py                                  # k=1..5 datasets (seeded, deterministic)
./.venv/bin/python build_dataarray.py ../import/round1m5-1.xls.pre.dat m5     # any .dat -> CSVs, pure Python
wolframscript -file export_dataArray.wls ../import/round1m5-1.xls.pre.dat m5  # same via Mathematica + golden counts
```

## Cautions

- The `wolframscript` exporter needs a free kernel — the Mathematica 11.3
  license kernel limit means open front-end sessions block it (it falls
  into an activation prompt). Close a Mathematica window first, or use
  `build_dataarray.py` (pure Python, proven bitwise-equal on m1small).
- `gpu_maxscore.py full25... --paranoid` needs **hours** on a 6 GB laptop
  GPU (it rigorously bounds 4.7×10⁸ vertex pairs × 30625 rows). Run it once,
  in the background, and don't start a second copy — two paranoid runs
  fight for VRAM.
- Every command accepts `--groupids` for per-market stats and `--seed N`
  to vary the stochastic methods. Full option lists: each
  `allalgos/<algo>.README.md`; concepts: `gpu_maxscore.md`,
  `gpu_maxscore_algorithms.md`, `gpu_maxscore_certification.md`,
  `allalgos/README.md`, `allalgos/DATA.README.md`.
