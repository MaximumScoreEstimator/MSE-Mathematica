# Recommendations — what could further improve the maximization

Status as of 2026-07-07: for the actual point-estimation problem (k = 2–3,
N up to ~30k) the maximization is *solved* — certified optima in seconds to
minutes (`gpu_maxscore.py`, `gpu_maxscore_k3.py`, `allalgos/`). What remains
falls into three directions: making **inference** fast (hundreds of
re-solves), making **certificates** fast, and improving **what is reported**
as the estimate. In priority order:

## 1. Batch the confidence-region pipeline — biggest end-to-end win

The real workload is not one maximization: `pointIdentifiedCR` /
`smoothedCR` / the cube-root bootstrap re-solve the same problem on
hundreds of subsamples or bootstrap draws. Every replication is a row-mask
of the same dataArray, so the whole pipeline batches on GPU:

- heuristic route: run DE/flat2 for ALL B replications simultaneously
  (one population tensor per replication, one giant GEMM per generation);
- exact route (k ≤ 3): the sweep per replication is independent —
  replications stream through the GPU back-to-back, and subsample problems
  are *smaller* than the original.

A subsampling CR that takes hours in Mathematica becomes minutes, with
exact per-replication optima if desired. Everything needed already exists
in the toolkit; this is the improvement that changes day-to-day research.

## 2. fp32 prescreen for the sweeps and the paranoid filter

Everything exact currently runs fp64, which GeForce cards execute at 1/32
rate. A rigorous two-stage design — fp32 first pass with a *provable* fp32
error cushion (same γₖ analysis with u = 2⁻²⁴, cushions ~10⁻⁷ relative;
anything inside the cushion escalates to fp64/rational) — keeps the
certificate airtight while running ~10–30× faster:

- full25 k=2 exact: ~200 s → ~20 s;
- full25 `--paranoid`: hours → plausibly 10–20 min on the RTX 3060;
- k = 3 at larger N comes into reach.

Zero-code alternative: a datacenter GPU (A100/H100, ~30–60× the fp64
throughput) runs the existing code on full25 `--paranoid` in minutes.

## 3. Report the argmax REGION, not a vertex

The exact methods already count optimal vertices (8 on m1small, 25 on
m12s4). Next step: enumerate the optimal *cells* and report the maximizing
polygon — its vertices, area/diameter, and a canonical interior point
(centroid or Chebyshev center) as β̂. Better-behaved than an arbitrary
optimal vertex (the k=1 analog — midpoint of the maximizing interval — is
standard), and it connects directly to the set-identification framing of
`pointIdentifiedCR`. Cheap at k=2, moderate at k=3.

## 4. Per-market decomposition bound — certified brackets at any scale

The objective is a sum over markets, so Σₘ (exact per-market maximum) is a
rigorous upper bound, and each market is tiny (1225 rows at k=2 →
milliseconds). Combined with any incumbent this yields a certified gap in
~a second even where joint exact methods are infeasible (large N, k ≥ 4).
About 50 lines reusing the enumerators — the best value-per-effort item
here.

## 5. Usability: portfolio driver and auto-benchmark

- `auto.py`: one command that picks methods by (k, N) per the regime table
  — sobol warm-up → DE → flat2 polish → exact/certified if feasible →
  best answer + certificate status. Turns `allalgos/` into a tool instead
  of a menu.
- `bench.py`: regenerates the results tables in the READMEs from live
  runs, so documentation cannot drift from reality.

## 6. Smaller, situational items

- **Gurobi** (free academic license) if MILP at N in the tens of thousands
  matters — typically 10–100× over HiGHS on weak-relaxation big-M models,
  plus indicator constraints.
- **OOM auto-backoff** (halve chunk and retry) plus
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — removes the last
  VRAM-contention sharp edges.
- **Exact k = 4** by double recursion (fix pairs of hyperplanes → sweep
  each 2-flat): O(N⁴ log N), a GPU-day at N ≈ 1200 — build only if a
  5-attribute dataset shows up.
- **Mathematica-native wrapper**: `ExternalEvaluate`-based
  `maximizeGPU[dataArray]` so notebooks call the Python toolkit without
  the CSV round-trip.
- **Pending loose end**: with a free Mathematica kernel (close one
  front-end session), one `wolframscript -file export_dataArray.wls`
  run per fixture adds true Mathematica golden counts for the k=1…5
  datasets (`import/synth_k<k>.dat` are already importer-readable).

## Recommended next build

**#1 (batched subsampling/bootstrap CRs)** upgrades the actual research
pipeline; **#2 or #4** are the quickest wins for sharpening the
maximization machinery itself.
