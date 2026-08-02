# Design: releasable Python GPU toolkit + Mathematica bridge

Date: 2026-08-02 · Branch: `maximization-impro` · Status: approved by user

## Goal

Turn the Python GPU maximization + confidence-region toolkit (currently ~20
flat scripts in `examples/`) into a maintainable, releasable part of
MSE-Mathematica, and make every maximization algorithm and CR method callable
from a Mathematica notebook.

## Decisions (agreed via Q&A)

| Question | Decision |
| --- | --- |
| Repo hygiene | Untrack venv/`__pycache__` **and** rewrite history with `git filter-repo` to drop the 2.47 GiB of venv blobs |
| Git flow | **Local only** — nothing is pushed; a `RELEASE.md` documents the force-push steps for the user to run later |
| Layout | Top-level `python/` directory holding a proper `msegpu` package + tests + docs |
| Bridge mechanism | `RunProcess` + file handoff (CSV in, JSON out); no `ExternalEvaluate` (fragile on Mathematica 11.3) |
| Bridge contract | One machine-facing CLI, `python -m msegpu.bridge`, writing a single JSON result file |
| Mathematica module | Hand-maintained `gpumax.m` (clear "hand-written, no .nb pair" header), **opt-in** `Get` — `mse.m` is not modified |
| API scope | All 13+ maximization algorithms **and** the three CR methods (subsampling / smoothed / CJN) |

## Repo layout after restructure

```
MSE-Mathematica/
├── *.m / *.nb                  Mathematica modules (unchanged)
├── gpumax.m                    NEW hand-maintained bridge module (opt-in Get)
├── python/
│   ├── requirements.txt        numpy, torch, highspy (pinned to working venv versions)
│   ├── pyproject.toml          minimal metadata: name "msegpu"; no console scripts
│   ├── README.md               entry-point doc; absorbs run.README.md; "was → is" path table
│   ├── msegpu/
│   │   ├── __init__.py
│   │   ├── gpu_maxscore.py     moved from examples/ (same basename)
│   │   ├── gpu_maxscore_k3.py
│   │   ├── batched_cr.py
│   │   ├── build_dataarray.py
│   │   ├── bridge.py           NEW: the single JSON entry point
│   │   └── allalgos/           13 algorithm modules + common.py + make_datasets.py
│   ├── tests/                  the 5 existing test files + new test_bridge.py
│   │   └── data/               k1..k5 dataArray/groupIDs fixtures (regenerable)
│   └── docs/                   gpu_maxscore.md, *_certification.md, *_algorithms.md,
│                               batched_cr.README.md, per-algorithm READMEs,
│                               recommendations.README.md
├── examples/                   notebooks + REAL data only:
│                               m1small/full25/m1s4/m12s4 CSVs, golden CSVs,
│                               export_dataArray.wls
│                               (full25cr.*.estimates.csv deleted — regenerable)
├── testing/t_gpumax.wls        NEW headless Mathematica smoke test
├── RELEASE.md                  NEW push checklist (re-add origin, force-push, tag)
└── docs/superpowers/specs/     this document
```

- The venv **stays physically at `examples/.venv`** (moving breaks shebangs;
  recreating re-downloads the ~2.5 GB CUDA torch wheel). It is untracked and
  ignored. `gpumax.m` and docs probe `python/.venv` first, then
  `examples/.venv`, so the venv can be recreated at the new location later.
- All `sys.path.insert` hacks (6 files) are replaced by `msegpu.` package
  imports. Per-algorithm CLIs remain runnable as
  `python -m msegpu.allalgos.<name>`.

## Bridge contract (`python -m msegpu.bridge`)

```sh
python -m msegpu.bridge --task maximize --algo exact_k2 \
    --data <dataArray.csv> [--groupids <groupIDs.csv>] \
    --out <result.json> [--options '{"gens": 600, "seed": 7}']

python -m msegpu.bridge --task cr --method subsampling \
    --data ... --groupids ... --out ... \
    [--options '{"B": 200, "ssSize": 12, "level": 0.95}']

python -m msegpu.bridge --list        # JSON list of algos + CR methods
```

- `--task maximize` dispatches by `--algo` to the existing `solve(A, **kw)`
  contract of the 13 modules, plus `algo = "exact"` which auto-selects
  k1/k2/k3/kgen by dataArray width and honors `"paranoid": true`.
- `--options` is one JSON object; keys are validated against the target
  `solve` signature (reuse the inspect-filtering in `allalgos/common.py`).
  Unknown keys are an error (`ok: false`), not silently dropped.
- Maximize result JSON:
  `{"ok": true, "task", "algo", "best_count", "total", "best_beta",
    "certified": bool, "elapsed_s", "per_market": [...]|null, "extras": {…}}`
  where `extras` carries algorithm-specific fields (MILP claimed vs rescored,
  BnB `closed`, exact vertex count, spot-check tallies…).
- CR result JSON:
  `{"ok": true, "task", "method", "point_beta", "symmetric_ci",
    "asymmetric_ci"|"cr", method-specific fields (normalizations, H, taus),
    "estimates_csv": "<path>"}` — per-replication estimates go to CSV next to
  `--out`; Mathematica re-imports them for plotting.
- **Any exception** is caught and written to `--out` as
  `{"ok": false, "error": "...", "traceback": "..."}` with exit code 1 —
  Mathematica always finds a JSON file.

## Mathematica API (`gpumax.m`)

Loaded after `mse.m` with the same convention: `Get["gpumax.m", Path -> directory]`.

```mathematica
gpuMaximize[dataArray, "exact"]
gpuMaximize[dataArray, "de", "gens" -> 600, "seed" -> 7]
gpuMaximize[dataArray, groupIDs, "milp", "timeLimit" -> 60]
gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12, "level" -> 0.95]
gpuAlgorithms[]     (* bridge --list, always in sync *)
gpuSelfTest[]       (* tiny built-in problem via exact + DE; verifies venv/GPU/bridge *)
```

- Returns an `Association` mirroring the JSON with camelCase keys
  (`"bestCount"`, `"bestBeta"`, `"certified"`, `"elapsed"`, …); `gpuCR` also
  auto-imports the estimates CSV as `"estimates"`.
- Mechanics: `Export` dataArray/groupIDs to `$TemporaryDirectory` (CSV
  round-trip is bit-exact float64 — verified earlier on m1small),
  `RunProcess[{gpuPython[], "-m", "msegpu.bridge", …}]` with the working
  directory set to `python/`, `Import[out, "RawJSON"]`. Temp files deleted
  unless `gpuKeepTempFiles = True`.
- Python resolution order: `gpuPythonExecutable` global override →
  `directory <> "python/.venv/bin/python"` → `directory <>
  "examples/.venv/bin/python"` → `"python3"` from PATH.
- Errors: nonzero exit or `"ok" -> False` ⇒
  `Message[gpuMaximize::pyerr, …]` / `Message[gpuCR::pyerr, …]` with the
  Python error text, return `$Failed`. Never a silent wrong answer.
- Option names are camelCase on the Mathematica side and translated in
  `gpumax.m` to the Python snake_case (`"ssSize" -> ss_size`, `"timeLimit"
  -> time_limit`); the translation table lives in one place in `gpumax.m`.

## Git surgery (order matters; ALL LOCAL, NOTHING PUSHED)

1. **Backup**: `git bundle create ../MSE-Mathematica-backup.bundle --all`.
2. **Restructure commits** on `maximization-impro` (normal commits):
   `git rm -r --cached` `examples/.venv`, all `__pycache__`, the
   `full25cr.*.estimates.csv`; harden `.gitignore`
   (`__pycache__/`, `*.pyc`, `.venv/`); `git mv` into the new layout;
   import conversion; new code, tests, docs.
3. **History rewrite last**:
   `git filter-repo --invert-paths --path examples/.venv --path-glob '*/__pycache__/*'`.
   filter-repo drops the `origin` remote as a safety measure — it stays
   dropped; `RELEASE.md` documents `git remote add origin …`,
   `git push --force --all`, `git push --force --tags`, and tagging, for the
   user to run when they decide to publish.
4. **Verify**: repo size after `git gc` (expect: dominated by .nb history,
   venv gone), `git log` intact, full test suite green post-rewrite.

## Testing

- TDD: `python/tests/test_bridge.py` written failing-first — covers the JSON
  contract (maximize exact + DE on the k2 fixture, error-JSON on bad input,
  `--list`, options validation, CR smoke on multi-market data with tiny B).
  CR tests locate `examples/full25.*.csv` via a helper and skip with a
  message if absent.
- The 5 existing suites (19 + 12 + 32 + 45 + 13 = 121 checks) must pass
  unchanged in the new layout (only import/path lines may change).
- `testing/t_gpumax.wls`: headless end-to-end — builds a small dataArray in
  Mathematica, calls `gpuMaximize` + `gpuCR`, checks against known counts;
  detects the Mathematica 11.3 kernel-license conflict (open front end) and
  skips with a clear message instead of hanging.
- `requirements.txt` pinned from the working venv (`pip freeze` subset).

## Docs

- `python/README.md`: install (venv creation, torch CUDA wheel note), one
  command per test suite, algorithm table, bridge spec, "was → is" path
  table for old `examples/` commands.
- Top-level `README.md`: new section — GPU toolkit + `gpumax.m` usage.
- `/home/tchr/ApparentServices/MSE/CLAUDE.md`: update MSE-Mathematica section
  (new `python/` layout, bridge, `gpumax.m` opt-in load).
- `RELEASE.md`: push checklist (see Git surgery §3).

## Non-goals (YAGNI)

- No PyPI publishing, console scripts, or CI config.
- No `ExternalEvaluate` variant.
- No ROT bandwidth port for CJN; no changes to algorithm internals.
- No `.nb` pair for `gpumax.m` (documented as hand-maintained).
- No pushing to GitHub — user does that via `RELEASE.md` when ready.

## Risks

- **History rewrite is destructive**: mitigated by the bundle backup and by
  not touching the remote; old clones become incompatible once the user
  force-pushes (documented in `RELEASE.md`).
- **Path breakage**: every doc referencing `examples/*.py` is updated; the
  "was → is" table covers muscle memory.
- **Kernel license**: the Mathematica-side smoke test may be blocked by an
  open front end; it skips gracefully and can be re-run later.
