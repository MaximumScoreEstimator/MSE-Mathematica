# Python GPU Toolkit Release + Mathematica Bridge — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the flat `examples/*.py` GPU toolkit into a `python/msegpu` package with a single JSON bridge CLI, expose it from Mathematica via a hand-maintained `gpumax.m`, and shrink the repo by untracking + history-rewriting the accidentally committed venv — all local, nothing pushed.

**Architecture:** `python/msegpu/` package (core modules + `allalgos` subpackage, relative imports, per-module CLIs via `python -m`), one machine-facing entry point `python -m msegpu.bridge` that reads CSVs and writes a JSON result file, and `gpumax.m` which exports temp CSVs, calls the bridge via `RunProcess`, and returns Associations. Git surgery happens in two phases: untrack first (normal commit), `git filter-repo` history rewrite **last**.

**Tech Stack:** Python 3.12 venv at `examples/.venv` (numpy 2.4.6, torch 2.12.1 CUDA, highspy 1.14.0), Mathematica 11.3 / wolframscript 1.2, git-filter-repo (to be pip-installed).

**Spec:** `docs/superpowers/specs/2026-08-02-python-gpu-release-design.md`

## Global Constraints

- Repo root: `/home/tchr/ApparentServices/MSE/MSE-Mathematica`. All commands below run from there unless a `cd` is shown.
- Python interpreter: `examples/.venv/bin/python` (the venv does NOT move; it stays untracked at `examples/.venv`).
- **NOTHING is pushed to any remote.** The history rewrite drops the `origin` remote; leave it dropped. `RELEASE.md` documents the push steps for the user.
- Never edit `.nb` files or the auto-generated module `.m` files (`mse.m`, `maximize.m`, …). The only new Mathematica files are the hand-maintained `gpumax.m` and `testing/t_gpumax.wls`.
- Tests are standalone scripts in the existing house style: a `check(name, cond, detail)` helper printing `[PASS]`/`[FAIL]`, `sys.exit(1)` on failures, run directly with the venv python — NOT pytest.
- Certified anchor numbers (do not re-derive): k2 fixture optimum **209/210**; k4 fixture **127/132**; m1small **1203/1225**; full25 **29966/30625** at β̂ = (3.83345894927859, 2.9240294824446744).
- Every commit message ends with:
  `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`
- Mathematica 11.3 kernel-license caveat: `wolframscript` silently blocks when a front-end session holds the kernel. Preflight any wolframscript step with `timeout 20 wolframscript -code 'Print[7*6]'`; if it does not print `42`, defer that verification step (report honestly, do not hang).

---

### Task 1: Git hygiene — backup, untrack venv/pycache, harden .gitignore

**Files:**
- Modify: `.gitignore`
- Delete (from index only): `examples/.venv/**` (23,049 files), `examples/__pycache__/`, `examples/allalgos/__pycache__/`
- Delete (index + disk): `examples/full25cr.cjn.estimates.csv`, `examples/full25cr.smoothed.estimates.csv`, `examples/full25cr.subsampling.estimates.csv`

**Interfaces:**
- Consumes: nothing.
- Produces: a clean index (no venv/pycache/result CSVs tracked) and `../MSE-Mathematica-backup.bundle`; later tasks assume `git status` is clean.

- [ ] **Step 1: Create the safety backup bundle**

```bash
git bundle create ../MSE-Mathematica-backup.bundle --all
git bundle verify ../MSE-Mathematica-backup.bundle
```

Expected: `... is okay`.

- [ ] **Step 2: Untrack the venv, pycache, and result CSVs**

```bash
git rm -r -q --cached examples/.venv examples/__pycache__ examples/allalgos/__pycache__
git rm -q examples/full25cr.cjn.estimates.csv examples/full25cr.smoothed.estimates.csv examples/full25cr.subsampling.estimates.csv
rm -rf examples/__pycache__ examples/allalgos/__pycache__
```

(`git rm --cached` keeps the venv on disk; the plain `git rm` deletes the regenerable result CSVs from disk too.)

- [ ] **Step 3: Rewrite .gitignore**

Replace the full contents of `.gitignore` with:

```
projects/*
.venv/
__pycache__/
*.pyc
.superpowers/
```

- [ ] **Step 4: Verify the index is clean**

```bash
git ls-files | grep -c "\.venv/"        # expect 0
git ls-files | grep -c "__pycache__"    # expect 0
git status --short | grep -v "^D \|^M " # expect no untracked venv noise
```

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore: untrack venv, __pycache__, and regenerable CR result CSVs

The venv (23k files, ~2.4 GiB of blobs) was committed by accident; it stays
on disk at examples/.venv but is no longer tracked. History rewrite to drop
the blobs happens in a later commit (see RELEASE.md).

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: Move core modules into `python/msegpu`, port their 3 test suites

**Files:**
- Create: `python/msegpu/__init__.py`, `python/tests/_data.py`
- Move (git mv): `examples/gpu_maxscore.py` → `python/msegpu/gpu_maxscore.py`; `examples/gpu_maxscore_k3.py` → `python/msegpu/gpu_maxscore_k3.py`; `examples/batched_cr.py` → `python/msegpu/batched_cr.py`; `examples/build_dataarray.py` → `python/msegpu/build_dataarray.py`; `examples/test_gpu_maxscore.py` → `python/tests/test_gpu_maxscore.py`; `examples/test_gpu_maxscore_k3.py` → `python/tests/test_gpu_maxscore_k3.py`; `examples/test_batched_cr.py` → `python/tests/test_batched_cr.py`
- Modify: import lines and data paths in the moved files (details below).

**Interfaces:**
- Consumes: the existing module contents (unchanged except imports/paths).
- Produces: importable package `msegpu` with `msegpu.gpu_maxscore` (`load_dataarray(path) -> np.ndarray`, `scores(A, B, ...) -> np.ndarray`, `get_device()`, `enumerate_exact(...)`, `per_market_stats(A, gids, beta)`), `msegpu.gpu_maxscore_k3` (`enumerate_exact_k3(...)`), `msegpu.batched_cr` (`subsampling_cr(A, gids, ss_size=12, B=200, ...)`, `smoothed_subsampling_cr(...)`, `cjn_bootstrap_cr(A, gids, B=200, ...)`, `make_H(...)`, `quantile1(x, q)`), `msegpu.build_dataarray` (`build_dataarray(path)`). Test helper `python/tests/_data.py` with `fixture(name)`, `example(name)` (exits with SKIP if missing), `EXAMPLES`, `FIXTURES`.

- [ ] **Step 1: Create the skeleton and move files**

```bash
mkdir -p python/msegpu python/tests/data python/docs
git mv examples/gpu_maxscore.py examples/gpu_maxscore_k3.py examples/batched_cr.py examples/build_dataarray.py python/msegpu/
git mv examples/test_gpu_maxscore.py examples/test_gpu_maxscore_k3.py examples/test_batched_cr.py python/tests/
```

- [ ] **Step 2: Write `python/msegpu/__init__.py`**

```python
"""msegpu — GPU maximization + confidence regions for the Maximum Score Estimator.

Modules: gpu_maxscore (k<=2 core + certified exact), gpu_maxscore_k3,
batched_cr (subsampling / smoothed / CJN CRs), build_dataarray,
allalgos (13 maximization algorithms), bridge (JSON CLI for gpumax.m).
"""
```

- [ ] **Step 3: Fix intra-package imports in the moved modules**

In `python/msegpu/gpu_maxscore_k3.py` and `python/msegpu/batched_cr.py`, replace the line `import gpu_maxscore as gm` with:

```python
from msegpu import gpu_maxscore as gm
```

**Also the indented local import**: `batched_cr.py`'s `_point_estimate` (around line 105) contains `import gpu_maxscore_k3 as g3` *inside* the function body — replace it with `from msegpu import gpu_maxscore_k3 as g3`. Verify nothing is missed with a non-anchored grep:

```bash
grep -n "import gpu_maxscore\|import common\|import build_dataarray" python/msegpu/*.py | grep -v msegpu
```

Expected after conversion: no output. (`gpu_maxscore.py` and `build_dataarray.py` have no local imports.) Use the absolute `from msegpu import …` form (not `from .`) so the modules also work when `python/` is on `sys.path` without installation, and `python -m msegpu.batched_cr` still works with `cwd=python/`.

- [ ] **Step 4: Write `python/tests/_data.py`**

```python
"""Locate test data: bundled fixtures vs real datasets kept in examples/."""
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
PY_DIR = os.path.dirname(TESTS)                     # python/
REPO = os.path.dirname(PY_DIR)                      # MSE-Mathematica/
FIXTURES = os.path.join(TESTS, "data")
EXAMPLES = os.path.join(REPO, "examples")

if PY_DIR not in sys.path:
    sys.path.insert(0, PY_DIR)                      # makes `import msegpu` work


def fixture(name):
    return os.path.join(FIXTURES, name)


def example(name):
    """Real-data file; the whole suite SKIPs (exit 0) when it is absent."""
    p = os.path.join(EXAMPLES, name)
    if not os.path.exists(p):
        print(f"SKIP: {p} not found")
        sys.exit(0)
    return p
```

- [ ] **Step 5: Update the three test-file headers**

Each moved test currently starts with a `HERE = …; sys.path.insert(0, HERE)` block and loads data via `os.path.join(HERE, "<file>.csv")`. Replace the header of `python/tests/test_batched_cr.py` (lines ~16–31) with exactly:

```python
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402  (adds python/ to sys.path)

from msegpu import gpu_maxscore as gm  # noqa: E402
from msegpu import batched_cr as bc  # noqa: E402

A = gm.load_dataarray(_data.example("full25.dataArray.csv"))
GIDS = np.loadtxt(_data.example("full25.groupIDs.csv"),
                  delimiter=",", dtype=np.int64)
```

Apply the same transformation to `test_gpu_maxscore.py` and `test_gpu_maxscore_k3.py`: same first six lines (`import os` … `import _data`), then convert every `import gpu_maxscore as gm` / `import gpu_maxscore_k3 as g3` / `import build_dataarray` to the `from msegpu import …` form, and every data path `os.path.join(HERE, "<name>")` to `_data.example("<name>")` — all data these two suites use (m1small*, full25*, m1s4*, m12s4*, and any `../import/*.dat` via `os.path.join(_data.REPO, "import", "<name>")`) lives outside `python/`. Grep first to enumerate:

```bash
grep -n "HERE\|\.csv\|\.dat" python/tests/test_gpu_maxscore.py python/tests/test_gpu_maxscore_k3.py
```

- [ ] **Step 6: Run the three suites — must all pass**

```bash
examples/.venv/bin/python python/tests/test_gpu_maxscore.py
examples/.venv/bin/python python/tests/test_gpu_maxscore_k3.py
examples/.venv/bin/python python/tests/test_batched_cr.py
```

Expected: `ALL TESTS PASSED` three times (19 + 12 + 13 checks). If an import fails, fix the module — do not weaken a test.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor: move core GPU modules into python/msegpu package

gpu_maxscore, gpu_maxscore_k3, batched_cr, build_dataarray and their three
test suites; sys.path hacks replaced by the msegpu package + tests/_data.py
helper. All 44 checks pass unchanged.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Move `allalgos` into the package + fixtures into `tests/data`

**Files:**
- Create: `python/msegpu/allalgos/__init__.py`
- Move: `examples/allalgos/{sobol,de,exact_k1,exact_k2,exact_k3,exact_kgen,line_ascent,flat2_ascent,milp,bnb,mcmc_lte,smooth_cont,vc_subsample,common,make_datasets}.py` → `python/msegpu/allalgos/`; `examples/allalgos/test_allalgos.py`, `test_fixtures.py` → `python/tests/`; `examples/allalgos/k{1..5}.{dataArray,groupIDs}.csv` → `python/tests/data/`; `examples/allalgos/*.README.md` + `README.md` + `DATA.README.md` → `python/docs/allalgos/`
- Modify: import lines in all moved modules; output paths in `make_datasets.py`; headers of the two test suites.

**Interfaces:**
- Consumes: `msegpu.gpu_maxscore`, `msegpu.gpu_maxscore_k3`, `msegpu.build_dataarray` (Task 2).
- Produces: `msegpu.allalgos.common` (`load(dataarray, groupids=None) -> (A, gids)`, `rescore(A, beta) -> int`, `market_table(A, gids, beta)`, `dedupe`, `box_arrays`, `standard_cli`), and 13 algorithm modules each exposing `solve(A, **options) -> dict(best_count=int, best_beta=list, ...)`, runnable as `python -m msegpu.allalgos.<name> <dataArray.csv>`. Fixtures at `python/tests/data/k{1..5}.*.csv`.

- [ ] **Step 1: Move everything**

```bash
mkdir -p python/docs/allalgos
git mv examples/allalgos/*.py python/msegpu/allalgos/
git mv python/msegpu/allalgos/test_allalgos.py python/msegpu/allalgos/test_fixtures.py python/tests/
git mv examples/allalgos/k1.dataArray.csv examples/allalgos/k1.groupIDs.csv examples/allalgos/k2.dataArray.csv examples/allalgos/k2.groupIDs.csv examples/allalgos/k3.dataArray.csv examples/allalgos/k3.groupIDs.csv examples/allalgos/k4.dataArray.csv examples/allalgos/k4.groupIDs.csv examples/allalgos/k5.dataArray.csv examples/allalgos/k5.groupIDs.csv python/tests/data/
git mv examples/allalgos/*.README.md examples/allalgos/README.md python/docs/allalgos/
rmdir examples/allalgos
```

- [ ] **Step 2: Write `python/msegpu/allalgos/__init__.py`**

```python
"""13 maximization algorithms, one module each; shared contract in common.py:
solve(A, **options) -> dict(best_count=int, best_beta=list, ...)."""
```

- [ ] **Step 3: Convert imports in the algorithm modules**

In `python/msegpu/allalgos/common.py`: delete the `HERE = …` / `EX = …` / `for _p in … sys.path.insert` block entirely, and replace `import gpu_maxscore as gm` with `from msegpu import gpu_maxscore as gm`. Then across all modules in `python/msegpu/allalgos/`:

| old line | new line |
| --- | --- |
| `import common` (any `# noqa` suffix) | `from msegpu.allalgos import common` |
| `import gpu_maxscore as gm` | `from msegpu import gpu_maxscore as gm` |
| `import gpu_maxscore_k3 as g3` | `from msegpu import gpu_maxscore_k3 as g3` |
| `import exact_k1` … `import vc_subsample` (cross-algo imports) | `from msegpu.allalgos import exact_k1` etc., keeping the same local name (`from msegpu.allalgos import milp` gives name `milp`) |
| `from gpu_maxscore import (…)` | `from msegpu.gpu_maxscore import (…)` |
| `from build_dataarray import build_dataarray` | `from msegpu.build_dataarray import build_dataarray` |

Enumerate every occurrence first; nothing may be left:

```bash
grep -n "^import \|^from \|sys.path" python/msegpu/allalgos/*.py | grep -v "numpy\|torch\|highspy\|argparse\|inspect\|itertools\|fractions\|math\|^.*:import os\|^.*:import sys\|^.*:import time\|msegpu"
```

Expected after conversion: no output.

- [ ] **Step 4: Fix `make_datasets.py` output paths**

Delete its `sys.path.insert` lines; replace its output-directory constants (currently based on `HERE`/`EX`) with:

```python
HERE = os.path.dirname(os.path.abspath(__file__))            # msegpu/allalgos
PY_DIR = os.path.dirname(os.path.dirname(HERE))              # python/
REPO = os.path.dirname(PY_DIR)                               # repo root
DATA_DIR = os.path.join(PY_DIR, "tests", "data")             # k*.csv output
IMPORT_DIR = os.path.join(REPO, "import")                    # synth_k*.dat output
```

and route every CSV write through `DATA_DIR`, every `.dat` write through `IMPORT_DIR` (read the file to see the exact write sites — they currently join on the old constants).

- [ ] **Step 5: Update the two test-suite headers**

Same pattern as Task 2 Step 5: first six lines `import os` … `import _data`, then `from msegpu.allalgos import common` / `from msegpu.allalgos import de` (etc. for every algorithm imported), `from msegpu.allalgos.make_datasets import SPECS`, `from msegpu import gpu_maxscore as gm`. Data paths: `k*.csv` → `_data.fixture("k1.dataArray.csv")` etc.; real data (m1small/m12s4) → `_data.example(...)`.

- [ ] **Step 6: Run both suites + determinism check on make_datasets**

```bash
examples/.venv/bin/python python/tests/test_allalgos.py     # 32 checks
examples/.venv/bin/python python/tests/test_fixtures.py     # 45 checks
examples/.venv/bin/python -m msegpu.allalgos.make_datasets  # run from python/
git status --short python/tests/data import/                # expect: no changes
```

For the `-m` invocation, run with `cwd=python/`: `cd python && ../examples/.venv/bin/python -m msegpu.allalgos.make_datasets && cd ..`. The seeded generator must reproduce the moved fixtures byte-for-byte; if `git status` shows modified CSV/dat files, the path conversion broke something — fix it, `git checkout -- python/tests/data import`, retry.

- [ ] **Step 7: Spot-check one per-algorithm CLI**

```bash
cd python && ../examples/.venv/bin/python -m msegpu.allalgos.exact_k2 tests/data/k2.dataArray.csv --groupids tests/data/k2.groupIDs.csv && cd ..
```

Expected: `exact_k2: 209/210 at [...]`.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "refactor: allalgos -> msegpu.allalgos subpackage; fixtures -> python/tests/data

All 13 algorithm modules use package imports (no sys.path hacks); CLIs run
via python -m msegpu.allalgos.<name>. make_datasets reproduces the moved
fixtures byte-for-byte. 77 checks pass.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Packaging metadata

**Files:**
- Create: `python/requirements.txt`, `python/pyproject.toml`, `python/README.md` (skeleton — completed in Task 8)

**Interfaces:**
- Consumes: nothing.
- Produces: installability metadata; Task 8 extends `python/README.md`.

- [ ] **Step 1: Write `python/requirements.txt`**

```
# Tested versions (examples/.venv, Python 3.12, CUDA torch wheel):
numpy==2.4.6
torch==2.12.1
highspy==1.14.0
```

- [ ] **Step 2: Write `python/pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "msegpu"
version = "1.0.0"
description = "GPU maximization + confidence regions for the Maximum Score Estimator (Fox pairwise matching games)"
requires-python = ">=3.10"
dependencies = ["numpy", "torch", "highspy"]

[tool.setuptools.packages.find]
include = ["msegpu*"]
```

- [ ] **Step 3: Write the `python/README.md` skeleton**

```markdown
# msegpu — GPU Maximum Score toolkit

GPU maximization + confidence regions for the MSE. Callable from Mathematica
via `gpumax.m` (repo root) or directly from the command line.

## Setup

    python3 -m venv .venv          # or reuse ../examples/.venv (its historical home)
    .venv/bin/pip install -r requirements.txt

No install step is needed to run: every command below is executed from this
`python/` directory, which puts `msegpu` on the import path.

## Tests

    ../examples/.venv/bin/python tests/test_gpu_maxscore.py      # 19 checks
    ../examples/.venv/bin/python tests/test_gpu_maxscore_k3.py   # 12 checks
    ../examples/.venv/bin/python tests/test_allalgos.py          # 32 checks
    ../examples/.venv/bin/python tests/test_fixtures.py          # 45 checks
    ../examples/.venv/bin/python tests/test_batched_cr.py        # 13 checks
    ../examples/.venv/bin/python tests/test_bridge.py            # bridge JSON contract

(Completed in a later task: algorithm table, bridge spec, was→is path table.)
```

- [ ] **Step 4: Commit**

```bash
git add python/requirements.txt python/pyproject.toml python/README.md
git commit -m "chore: packaging metadata for msegpu (requirements, pyproject, README skeleton)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: `msegpu.bridge` — `--list` + `--task maximize` (TDD)

**Files:**
- Create: `python/msegpu/bridge.py`, `python/tests/test_bridge.py`

**Interfaces:**
- Consumes: `msegpu.allalgos.common.load/rescore/market_table`, the 13 `solve()` modules.
- Produces: `msegpu.bridge.main(argv=None) -> int` and the CLI `python -m msegpu.bridge`. JSON contract (maximize): `{"ok": true, "task": "maximize", "algo": "<resolved>", "best_count": int, "total": int, "best_beta": [float], "certified": bool, "elapsed_s": float, "per_market": [[m, sat, tot], ...] | null, "extras": {...}}`. Errors: `{"ok": false, "error": "...", "traceback": "..."}` + exit 1, always written to `--out`. `--list` → `{"ok": true, "algos": [...], "cr_methods": ["cjn", "smoothed", "subsampling"]}`. Task 7's `gpumax.m` depends on these exact key names.

- [ ] **Step 1: Write the failing test `python/tests/test_bridge.py`**

```python
"""Tests for msegpu.bridge — the JSON contract consumed by gpumax.m.

Run:  ../examples/.venv/bin/python tests/test_bridge.py   (from python/)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _data  # noqa: E402

from msegpu import bridge  # noqa: E402

TMP = tempfile.mkdtemp(prefix="msegpu_bridge_test_")
K2 = _data.fixture("k2.dataArray.csv")
K2G = _data.fixture("k2.groupIDs.csv")

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def run(args):
    """Invoke the bridge in-process; return (exit_code, parsed JSON)."""
    out = os.path.join(TMP, f"r{len(os.listdir(TMP))}.json")
    code = bridge.main(args + ["--out", out])
    with open(out) as f:
        return code, json.load(f)


def test_list():
    code, res = run(["--list"])
    check("--list: ok, 14 algos, 3 CR methods",
          code == 0 and res["ok"] is True and "exact" in res["algos"]
          and "de" in res["algos"] and len(res["algos"]) == 14
          and sorted(res["cr_methods"]) == ["cjn", "smoothed", "subsampling"],
          f"(algos={res.get('algos')})")


def test_maximize_exact():
    code, res = run(["--task", "maximize", "--algo", "exact", "--data", K2])
    check("maximize exact on k2: certified 209/210, algo resolved to exact_k2",
          code == 0 and res["ok"] is True and res["best_count"] == 209
          and res["total"] == 210 and res["certified"] is True
          and res["algo"] == "exact_k2" and len(res["best_beta"]) == 1
          and res["per_market"] is None,
          f"(count={res.get('best_count')}, algo={res.get('algo')})")


def test_maximize_de_with_options_and_groupids():
    code, res = run(["--task", "maximize", "--algo", "DE", "--data", K2,
                     "--groupids", K2G,
                     "--options", '{"gens": 80, "pop": 48, "seed": 1}'])
    pm = res.get("per_market")
    check("maximize de: options honored, per-market sums to best_count",
          code == 0 and res["ok"] is True and 200 <= res["best_count"] <= 209
          and res["certified"] is False and pm is not None
          and sum(row[1] for row in pm) == res["best_count"],
          f"(count={res.get('best_count')}, markets={len(pm or [])})")


def test_unknown_algo_is_error_json():
    code, res = run(["--task", "maximize", "--algo", "nope", "--data", K2])
    check("unknown algo -> ok:false, exit 1, message names it",
          code == 1 and res["ok"] is False and "nope" in res["error"])


def test_unknown_option_is_error_json():
    code, res = run(["--task", "maximize", "--algo", "de", "--data", K2,
                     "--options", '{"bogus": 1}'])
    check("unknown option -> ok:false, error lists allowed keys",
          code == 1 and res["ok"] is False and "bogus" in res["error"]
          and "gens" in res["error"])


def test_module_invocation():
    out = os.path.join(TMP, "modinv.json")
    r = subprocess.run([sys.executable, "-m", "msegpu.bridge", "--list",
                        "--out", out],
                       cwd=_data.PY_DIR, capture_output=True, text=True)
    with open(out) as f:
        res = json.load(f)
    check("python -m msegpu.bridge works with cwd=python/",
          r.returncode == 0 and res["ok"] is True, r.stderr[-200:])


if __name__ == "__main__":
    test_list()
    test_maximize_exact()
    test_maximize_de_with_options_and_groupids()
    test_unknown_algo_is_error_json()
    test_unknown_option_is_error_json()
    test_module_invocation()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
```

- [ ] **Step 2: Run it — must fail with ImportError**

```bash
cd python && ../examples/.venv/bin/python tests/test_bridge.py; cd ..
```

Expected: `ImportError: cannot import name 'bridge' from 'msegpu'` (or ModuleNotFoundError).

- [ ] **Step 3: Write `python/msegpu/bridge.py`**

```python
"""Machine-facing JSON entry point — the ONE interface gpumax.m calls.

    python -m msegpu.bridge --task maximize --algo exact_k2 \
        --data dA.csv [--groupids g.csv] --out res.json \
        [--options '{"gens": 600}']
    python -m msegpu.bridge --task cr --method subsampling ...   (Task 6)
    python -m msegpu.bridge --list

Success and failure both write JSON to --out: {"ok": true, ...} or
{"ok": false, "error", "traceback"} with exit code 1 — the caller always
has a JSON file to read. Option keys are validated against the target
solve() signature; unknown keys are an error, never silently dropped.
"""
import argparse
import importlib
import inspect
import json
import os
import sys
import time
import traceback

import numpy as np

_ALGO_MODULES = {name: f"msegpu.allalgos.{name}" for name in (
    "sobol", "de", "exact_k1", "exact_k2", "exact_k3", "exact_kgen",
    "line_ascent", "flat2_ascent", "milp", "bnb", "mcmc_lte",
    "smooth_cont", "vc_subsample")}
_CR_METHODS = ("subsampling", "smoothed", "cjn")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _validated(options, fn, label):
    sig = inspect.signature(fn).parameters
    unknown = [k for k in options if k not in sig]
    if unknown:
        allowed = sorted(set(sig) - {"A", "gids"})
        raise ValueError(f"unknown option(s) for {label}: {unknown}; "
                         f"allowed: {allowed}")
    return options


def _pick_exact(k):
    return {1: "exact_k1", 2: "exact_k2", 3: "exact_k3"}.get(k, "exact_kgen")


def run_maximize(args, options):
    from msegpu.allalgos import common
    A, gids = common.load(args.data, args.groupids)
    algo = (args.algo or "exact").lower()
    if algo == "exact":
        algo = _pick_exact(A.shape[1] - 1)
    if algo not in _ALGO_MODULES:
        raise ValueError(f"unknown algo {args.algo!r}; see --list")
    mod = importlib.import_module(_ALGO_MODULES[algo])
    _validated(options, mod.solve, algo)
    t0 = time.time()
    res = mod.solve(A, **options)
    elapsed = time.time() - t0
    count = common.rescore(A, res["best_beta"])   # fp64 arbiter
    certified = algo.startswith("exact") or \
        (algo == "bnb" and bool(res.get("closed")))
    return {
        "ok": True, "task": "maximize", "algo": algo,
        "best_count": count, "total": int(A.shape[0]),
        "best_beta": res["best_beta"], "certified": certified,
        "elapsed_s": elapsed,
        "per_market": (common.market_table(A, gids, res["best_beta"])
                       if gids is not None else None),
        "extras": {k: v for k, v in res.items()
                   if k not in ("best_count", "best_beta")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msegpu.bridge")
    ap.add_argument("--task", choices=["maximize", "cr"])
    ap.add_argument("--algo")
    ap.add_argument("--method")
    ap.add_argument("--data")
    ap.add_argument("--groupids")
    ap.add_argument("--out")
    ap.add_argument("--options", default="{}")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    def emit(obj, code):
        text = json.dumps(_jsonable(obj), indent=1)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text)
        print(text)
        return code

    try:
        if args.list:
            return emit({"ok": True,
                         "algos": ["exact"] + sorted(_ALGO_MODULES),
                         "cr_methods": sorted(_CR_METHODS)}, 0)
        options = json.loads(args.options)
        if not isinstance(options, dict):
            raise ValueError("--options must be a JSON object")
        if not args.data:
            raise ValueError("--data is required")
        if args.task == "maximize":
            return emit(run_maximize(args, options), 0)
        if args.task == "cr":
            from msegpu.bridge_cr import run_cr   # Task 6
            return emit(run_cr(args, options), 0)
        raise ValueError("--task must be 'maximize' or 'cr' (or use --list)")
    except Exception as e:  # noqa: BLE001 — contract: errors become JSON
        return emit({"ok": False, "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()}, 1)


if __name__ == "__main__":
    sys.exit(main())
```

Note: the `from msegpu.bridge_cr import run_cr` import sits inside the `cr` branch so Task 5 is complete and testable before Task 6 exists.

- [ ] **Step 4: Run the test — must pass**

```bash
cd python && ../examples/.venv/bin/python tests/test_bridge.py; cd ..
```

Expected: `ALL TESTS PASSED` (6 checks).

- [ ] **Step 5: Commit**

```bash
git add python/msegpu/bridge.py python/tests/test_bridge.py
git commit -m "feat: msegpu.bridge JSON CLI (--list, --task maximize)

One machine-facing entry point for gpumax.m: CSV in, JSON out, errors as
{ok:false} JSON with exit 1, options validated against solve() signatures,
fp64 rescore as the reported count.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: `msegpu.bridge` — `--task cr` (TDD)

**Files:**
- Create: `python/msegpu/bridge_cr.py`
- Modify: `python/tests/test_bridge.py` (append CR tests)

**Interfaces:**
- Consumes: `msegpu.batched_cr.subsampling_cr / smoothed_subsampling_cr / cjn_bootstrap_cr`, `msegpu.allalgos.common.load`.
- Produces: `run_cr(args, options) -> dict` — JSON contract (cr): `{"ok": true, "task": "cr", "method": "...", "elapsed_s": float, "estimates_csv": "<abs path>", ...all method-specific keys from the *_cr functions (point_beta, symmetric_ci, asymmetric_ci or cr, normalizations, H, taus, weights, ...) except "estimates"}`.

- [ ] **Step 1: Append failing CR tests to `python/tests/test_bridge.py`**

Add these functions before the `__main__` block, and add their calls to the `__main__` list after `test_module_invocation()`:

```python
K4 = _data.fixture("k4.dataArray.csv")
K4G = _data.fixture("k4.groupIDs.csv")


def test_cr_requires_groupids():
    code, res = run(["--task", "cr", "--method", "subsampling", "--data", K4])
    check("cr without --groupids -> ok:false",
          code == 1 and res["ok"] is False and "groupids" in res["error"])


def test_cr_subsampling_contract():
    code, res = run(["--task", "cr", "--method", "subsampling",
                     "--data", K4, "--groupids", K4G,
                     "--options",
                     '{"ss_size": 1, "B": 4, "gens": 40,'
                     ' "spot_checks": 0, "seed": 3}'])
    k = 4
    sym = np.asarray(res.get("symmetric_ci", []))
    check("cr subsampling on k4: intervals kx2 finite, estimates CSV written",
          code == 0 and res["ok"] is True and sym.shape == (k, 2)
          and np.all(np.isfinite(sym)) and "estimates" not in res
          and os.path.exists(res["estimates_csv"]),
          f"(sym shape={sym.shape})")


def test_cr_smoothed_contract():
    code, res = run(["--task", "cr", "--method", "smoothed",
                     "--data", K4, "--groupids", K4G,
                     "--options",
                     '{"ss_size": 1, "B": 3, "starts": 4, "steps": 40,'
                     ' "seed": 3}'])
    sym = np.asarray(res.get("symmetric_ci", []))
    check("cr smoothed on k4: intervals kx2 finite",
          code == 0 and res["ok"] is True and sym.shape == (4, 2)
          and np.all(np.isfinite(sym)))


def test_cr_cjn_contract():
    code, res = run(["--task", "cr", "--method", "cjn",
                     "--data", K4, "--groupids", K4G,
                     "--options",
                     '{"B": 4, "bw": 1.0, "make_pos_def": true, "seed": 3}'])
    cr = np.asarray(res.get("cr", []))
    check("cr cjn on k4: cr kx2 finite, H present",
          code == 0 and res["ok"] is True and cr.shape == (4, 2)
          and np.all(np.isfinite(cr))
          and np.asarray(res["H"]).shape == (4, 4))


def test_cr_full25_smoke():
    dpath = os.path.join(_data.EXAMPLES, "full25.dataArray.csv")
    gpath = os.path.join(_data.EXAMPLES, "full25.groupIDs.csv")
    if not (os.path.exists(dpath) and os.path.exists(gpath)):
        print("[SKIP] full25 CSVs not found — cjn smoke skipped")
        return
    code, res = run(["--task", "cr", "--method", "cjn",
                     "--data", dpath, "--groupids", gpath,
                     "--options",
                     '{"B": 8, "bw": 1.0, "make_pos_def": true,'
                     ' "point_beta": [3.83345894927859, 2.9240294824446744]}'])
    cr = np.asarray(res.get("cr", []))
    check("cr cjn full25 smoke: 2x2 finite intervals",
          code == 0 and res["ok"] is True and cr.shape == (2, 2)
          and np.all(np.isfinite(cr)))
```

Add all four calls (`test_cr_requires_groupids`, `test_cr_subsampling_contract`, `test_cr_smoothed_contract`, `test_cr_cjn_contract`, `test_cr_full25_smoke`) to the `__main__` list. Signatures verified against `batched_cr.py`: all three `*_cr` functions take `(A, gids, ...)` and accept `out_prefix`; on k=4 they fall back to a DE point estimate (`_point_estimate` is exact only for k=2/3) — fast on the 132-row fixture and fine for a contract test.

- [ ] **Step 2: Run — the three non-skip CR tests must fail**

```bash
cd python && ../examples/.venv/bin/python tests/test_bridge.py; cd ..
```

Expected: the earlier 6 checks PASS; CR checks FAIL (bridge returns `ok:false` with `ModuleNotFoundError: msegpu.bridge_cr`).

- [ ] **Step 3: Write `python/msegpu/bridge_cr.py`**

```python
"""--task cr implementation for msegpu.bridge: dispatch to the three
batched CR methods and normalize their results to the JSON contract."""
import inspect
import os
import time

import numpy as np


def run_cr(args, options):
    from msegpu import batched_cr as bc
    from msegpu.allalgos import common
    if not args.groupids:
        raise ValueError("--task cr requires --groupids "
                         "(market id per inequality row)")
    fns = {"subsampling": bc.subsampling_cr,
           "smoothed": bc.smoothed_subsampling_cr,
           "cjn": bc.cjn_bootstrap_cr}
    method = (args.method or "").lower()
    if method not in fns:
        raise ValueError(f"unknown CR method {args.method!r}; "
                         f"choose from {sorted(fns)}")
    fn = fns[method]
    sig = inspect.signature(fn).parameters
    unknown = [k for k in options if k not in sig]
    if unknown:
        allowed = sorted(set(sig) - {"A", "gids"})
        raise ValueError(f"unknown option(s) for {method}: {unknown}; "
                         f"allowed: {allowed}")
    A, gids = common.load(args.data, args.groupids)
    prefix = os.path.splitext(args.out)[0] if args.out else "msegpu_cr"
    kw = dict(options)
    if "out_prefix" in sig:
        kw["out_prefix"] = prefix
    t0 = time.time()
    res = fn(A, gids, **kw)
    elapsed = time.time() - t0
    est_csv = f"{prefix}.{method}.estimates.csv"
    if not os.path.exists(est_csv) and "estimates" in res:
        np.savetxt(est_csv, np.asarray(res["estimates"], dtype=np.float64),
                   delimiter=",",
                   header=",".join(f"b{i + 1}" for i in
                                   range(np.asarray(res["estimates"]).shape[1])),
                   comments="")
    out = {k: v for k, v in res.items() if k != "estimates"}
    out.update(ok=True, task="cr", method=method, elapsed_s=elapsed)
    if os.path.exists(est_csv):
        out["estimates_csv"] = os.path.abspath(est_csv)
    return out
```

Before finalizing, check which of the three `*_cr` functions accept `out_prefix` (read their signatures at `python/msegpu/batched_cr.py:286,363,489`) and what filename each writes — the `est_csv` pattern above must match the actual `<prefix>.<method>.estimates.csv` names the functions produce (the session's B=200 run produced `full25cr.subsampling.estimates.csv`, `full25cr.smoothed.estimates.csv`, `full25cr.cjn.estimates.csv`, so the pattern is believed right — verify, adjust if a function differs).

- [ ] **Step 4: Run the full bridge suite — all pass**

```bash
cd python && ../examples/.venv/bin/python tests/test_bridge.py; cd ..
```

Expected: `ALL TESTS PASSED` (11 checks, or 10 + `[SKIP]` if the full25 CSVs are absent).

- [ ] **Step 5: Commit**

```bash
git add python/msegpu/bridge_cr.py python/tests/test_bridge.py
git commit -m "feat: msegpu.bridge --task cr (subsampling / smoothed / cjn)

Dispatches to the batched CR engines, validates options against their
signatures, exports per-replication estimates CSV, returns intervals in
the JSON contract.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: `gpumax.m` + headless smoke test

**Files:**
- Create: `gpumax.m` (repo root), `testing/t_gpumax.wls`

**Interfaces:**
- Consumes: `python -m msegpu.bridge` JSON contract (Tasks 5–6), the `directory` global convention from `mse.m`.
- Produces: `gpuMaximize[dataArray, algo, opts]`, `gpuMaximize[dataArray, groupIDs, algo, opts]`, `gpuCR[dataArray, groupIDs, method, opts]`, `gpuAlgorithms[]`, `gpuSelfTest[]`, config globals `gpuPythonExecutable`, `gpuKeepTempFiles`, `gpuBridgeDirectory`. Return keys are camelCased top-level JSON keys (`bestCount`, `bestBeta`, `certified`, `elapsedS`, `perMarket`, `symmetricCi`, `estimatesCsv`, plus `estimates` matrix in `gpuCR`).

- [ ] **Step 1: Write the failing test `testing/t_gpumax.wls`**

```mathematica
(* t_gpumax.wls — headless smoke test for gpumax.m.
   Run:  wolframscript -file testing/t_gpumax.wls
   CAUTION (Mathematica 11.3 license): close front-end sessions first, or
   wolframscript blocks on an activation prompt. Preflight:
     timeout 20 wolframscript -code 'Print[7*6]'   -> must print 42 *)

script = ExpandFileName[First[$ScriptCommandLine]];
directory = ParentDirectory[DirectoryName[script]] <> "/";
Get["gpumax.m", Path -> directory];

fails = 0;
check[name_, cond_] := (Print[If[TrueQ[cond], "[PASS] ", "[FAIL] "], name];
  If[!TrueQ[cond], fails++]);

check["gpuSelfTest (exact + DE on built-in 4-row problem)",
  gpuSelfTest[] === True];

dataArray = Import[directory <> "examples/m1small.dataArray.csv"];
res = gpuMaximize[dataArray, "exactK2"];
check["m1small exact_k2: bestCount == 1203, certified",
  AssociationQ[res] && res["bestCount"] === 1203 &&
    res["certified"] === True];

algos = gpuAlgorithms[];
check["gpuAlgorithms lists 14 algos + 3 CR methods",
  AssociationQ[algos] && Length[algos["algos"]] === 14 &&
    Length[algos["crMethods"]] === 3];

fullD = directory <> "examples/full25.dataArray.csv";
If[FileExistsQ[fullD],
  fA = Import[fullD];
  gids = Flatten[Import[directory <> "examples/full25.groupIDs.csv"]];
  cr = gpuCR[fA, gids, "cjn", "B" -> 8, "bw" -> 1.0,
    "makePosDef" -> True,
    "pointBeta" -> {3.83345894927859, 2.9240294824446744}];
  check["gpuCR cjn full25: 2x2 finite intervals + estimates matrix",
    AssociationQ[cr] && MatrixQ[cr["cr"]] &&
      Dimensions[cr["cr"]] === {2, 2} && MatrixQ[cr["estimates"]]],
  Print["[SKIP] full25 CSVs not found"]];

Print[If[fails === 0, "ALL TESTS PASSED",
  ToString[fails] <> " FAILED"]];
Exit[If[fails === 0, 0, 1]];
```

- [ ] **Step 2: Preflight wolframscript, then run — must fail**

```bash
pgrep -c WolframKernel; timeout 20 wolframscript -code 'Print[7*6]'
```

If `42` is NOT printed: a front end holds the kernel license. Continue building (Steps 3–4), skip Step 5's live run, and follow the deferred-verification note there. If `42` prints:

```bash
timeout 600 wolframscript -file testing/t_gpumax.wls
```

Expected: FAIL/messages — `Get::noopen: Cannot open gpumax.m` and `[FAIL]` lines, exit 1.

- [ ] **Step 3: Write `gpumax.m`**

```mathematica
(* ::Package:: *)

(* gpumax.m — bridge from Mathematica to the Python GPU toolkit (python/msegpu).

   HAND-MAINTAINED FILE. Unlike every other module in this repo there is NO
   .nb pair: edit this file directly. It is loaded opt-in (mse.m does not
   load it):

       directory = "/absolute/path/to/MSE-Mathematica/";   (* same global as mse.m *)
       Get["gpumax.m", Path -> directory]

   Requires the Python venv described in python/README.md.

       gpuMaximize[dataArray, "exact"]                    certified exact (k auto)
       gpuMaximize[dataArray, "de", "gens" -> 600]        any of gpuAlgorithms[]
       gpuMaximize[dataArray, groupIDs, "milp", "timeLimit" -> 60]
       gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12]
       gpuAlgorithms[]    gpuSelfTest[]

   Option names are camelCase here and translated to Python snake_case
   ("ssSize" -> ss_size); ALL-CAPS names ("B", "F", "CR") pass unchanged.
   Results come back as Associations with camelCased keys ("bestCount",
   "bestBeta", "certified", "perMarket", "symmetricCi", ...). Failures
   issue Message[...::pyerr, ...] and return $Failed. *)

gpuMaximize::usage = "gpuMaximize[dataArray, algo, opts___Rule] maximizes the score via the Python GPU toolkit; gpuMaximize[dataArray, groupIDs, algo, opts] adds per-market stats. Algorithms: gpuAlgorithms[].";
gpuCR::usage = "gpuCR[dataArray, groupIDs, method, opts___Rule] computes a confidence region; method: \"subsampling\" | \"smoothed\" | \"cjn\".";
gpuAlgorithms::usage = "gpuAlgorithms[] lists the bridge's algorithms and CR methods.";
gpuSelfTest::usage = "gpuSelfTest[] checks venv + bridge with a tiny problem (certified optimum 3/4).";
gpuPythonExecutable::usage = "Set to a python path string to override auto-detection (python/.venv, then examples/.venv, then python3).";
gpuKeepTempFiles::usage = "Set True to keep the temp CSV/JSON handoff files for debugging.";
gpuBridgeDirectory::usage = "Directory containing the msegpu package (default: directory <> \"python\").";

gpuMaximize::pyerr = "Python bridge failed: `1`";
gpuCR::pyerr = "Python bridge failed: `1`";
gpuAlgorithms::pyerr = "Python bridge failed: `1`";

If[!StringQ[gpuBridgeDirectory],
  gpuBridgeDirectory = FileNameJoin[{directory, "python"}]];
If[!ValueQ[gpuPythonExecutable], gpuPythonExecutable = Automatic];
If[!ValueQ[gpuKeepTempFiles], gpuKeepTempFiles = False];

gpuPython[] := If[StringQ[gpuPythonExecutable], gpuPythonExecutable,
  SelectFirst[
    FileNameJoin[{directory, #}] & /@
      {"python/.venv/bin/python", "examples/.venv/bin/python"},
    FileExistsQ, "python3"]];

(* "ssSize" -> "ss_size"; ALL-CAPS keys ("B","F","CR") pass unchanged *)
gpuToSnake[s_String] := If[UpperCaseQ[s], s,
  ToLowerCase[StringReplace[s, {
    StartOfString ~~ u : RegularExpression["[A-Z]"] :> u,
    u : RegularExpression["[A-Z]"] :> "_" <> u}]]];
gpuToCamel[s_String] :=
  StringReplace[s, "_" ~~ u_ :> ToUpperCase[u]];

gpuTempFile[ext_String] := FileNameJoin[{$TemporaryDirectory,
  "msegpu_" <> ToString[$ProcessID] <> "_" <>
    ToString[RandomInteger[10^9]] <> ext}];

gpuNumericMatrixQ = MatrixQ[#, NumericQ] &;

gpuRun[cmdArgs_List, opts_List, head_Symbol] := Module[
  {outFile = gpuTempFile[".json"], optJson, proc, res, err},
  optJson = ExportString[
    Association[(gpuToSnake[ToString[First[#]]] -> Last[#]) & /@ opts],
    "JSON", "Compact" -> True];
  proc = RunProcess[
    Join[{gpuPython[], "-m", "msegpu.bridge"}, cmdArgs,
      {"--out", outFile, "--options", optJson}],
    ProcessDirectory -> gpuBridgeDirectory];
  res = If[FileExistsQ[outFile], Quiet@Import[outFile, "RawJSON"], $Failed];
  If[!TrueQ[gpuKeepTempFiles], Quiet@DeleteFile[outFile]];
  If[proc["ExitCode"] =!= 0 || !AssociationQ[res] || res["ok"] =!= True,
    err = Which[
      AssociationQ[res] && KeyExistsQ[res, "error"], res["error"],
      StringQ[proc["StandardError"]] && proc["StandardError"] =!= "",
        proc["StandardError"],
      True, "no JSON produced — is the venv set up? (python/README.md)"];
    Message[head::pyerr, err]; Return[$Failed]];
  res];

gpuExportData[dA_] := Module[{f = gpuTempFile[".dataArray.csv"]},
  Export[f, dA, "CSV"]; f];
gpuExportGids[gids_] := Module[{f = gpuTempFile[".groupIDs.csv"]},
  Export[f, List /@ gids, "CSV"]; f];

gpuMaximize[dA_?gpuNumericMatrixQ, algo_String : "exact", opts___Rule] :=
  gpuMaximizeImpl[dA, None, algo, {opts}];
gpuMaximize[dA_?gpuNumericMatrixQ, gids_ /; VectorQ[gids, IntegerQ],
    algo_String : "exact", opts___Rule] :=
  gpuMaximizeImpl[dA, gids, algo, {opts}];

gpuMaximizeImpl[dA_, gids_, algo_, opts_List] := Module[
  {dataF = gpuExportData[dA], gidF = None, args, res},
  args = {"--task", "maximize", "--algo", gpuToSnake[algo],
    "--data", dataF};
  If[gids =!= None, gidF = gpuExportGids[gids];
    args = Join[args, {"--groupids", gidF}]];
  res = gpuRun[args, opts, gpuMaximize];
  If[!TrueQ[gpuKeepTempFiles],
    Quiet[DeleteFile /@ DeleteCases[{dataF, gidF}, None]]];
  If[res === $Failed, $Failed, KeyMap[gpuToCamel, res]]];

gpuCR[dA_?gpuNumericMatrixQ, gids_ /; VectorQ[gids, IntegerQ],
    method_String, opts___Rule] := Module[
  {dataF = gpuExportData[dA], gidF = gpuExportGids[gids], res, est},
  res = gpuRun[{"--task", "cr", "--method", gpuToSnake[method],
      "--data", dataF, "--groupids", gidF}, {opts}, gpuCR];
  If[!TrueQ[gpuKeepTempFiles], Quiet[DeleteFile /@ {dataF, gidF}]];
  If[res === $Failed, Return[$Failed]];
  If[KeyExistsQ[res, "estimates_csv"] && FileExistsQ[res["estimates_csv"]],
    est = Rest@Import[res["estimates_csv"], "CSV"];   (* drop header row *)
    If[!TrueQ[gpuKeepTempFiles], Quiet@DeleteFile[res["estimates_csv"]]];
    res = Append[res, "estimates" -> est]];
  KeyMap[gpuToCamel, res]];

gpuAlgorithms[] := Module[{res = gpuRun[{"--list"}, {}, gpuAlgorithms]},
  If[res === $Failed, $Failed, KeyMap[gpuToCamel, res]]];

(* 4-row k=1 problem; rows satisfied iff a + b*c >= 0; certified max = 3 *)
gpuSelfTest[] := Module[
  {a = {{1., 2.}, {1., -1.}, {-1., 0.5}, {2., 1.}}, r1, r2},
  r1 = gpuMaximize[a, "exact"];
  r2 = gpuMaximize[a, "de", "gens" -> 60, "pop" -> 32];
  Which[
    r1 === $Failed || r2 === $Failed, $Failed,
    r1["bestCount"] === 3 && r2["bestCount"] === 3,
      Print["gpuSelfTest: OK (exact & DE both 3/4; exact beta = ",
        r1["bestBeta"], ")"]; True,
    True,
      Print["gpuSelfTest: MISMATCH exact=", r1["bestCount"],
        " de=", r2["bestCount"]]; False]];
```

- [ ] **Step 4: Bridge-level dry run of the exact selftest payload (no kernel needed)**

```bash
cd python && printf '1.,2.\n1.,-1.\n-1.,0.5\n2.,1.\n' > /tmp/claude-1000/-home-tchr-ApparentServices-MSE-MSE-Mathematica/68aafe4b-7f2e-4e73-b6b2-f430eab24b0b/scratchpad/selftest.csv 2>/dev/null || printf '1.,2.\n1.,-1.\n-1.,0.5\n2.,1.\n' > /tmp/selftest.csv
../examples/.venv/bin/python -m msegpu.bridge --task maximize --algo exact --data /tmp/selftest.csv --out /tmp/selftest.json; cat /tmp/selftest.json; cd ..
```

(Use the scratchpad path if writable, else /tmp.) Expected JSON: `"best_count": 3, "total": 4, "algo": "exact_k1", "certified": true`.

- [ ] **Step 5: Run the wolframscript test — must pass (or defer honestly)**

```bash
timeout 20 wolframscript -code 'Print[7*6]' && timeout 900 wolframscript -file testing/t_gpumax.wls
```

Expected: `ALL TESTS PASSED`, exit 0. **If the preflight fails** (kernel license held by a front end): do NOT hang or loop; note in the commit message and final report that `t_gpumax.wls` is written but its live run is deferred until the user closes a Mathematica window, and that the bridge layer beneath it is fully tested (Step 4 + test_bridge.py).

- [ ] **Step 6: Commit**

```bash
git add gpumax.m testing/t_gpumax.wls
git commit -m "feat: gpumax.m — call the Python GPU toolkit from Mathematica

RunProcess + CSV/JSON handoff to python -m msegpu.bridge. gpuMaximize /
gpuCR / gpuAlgorithms / gpuSelfTest; camelCase<->snake_case option
translation; \$Failed + Message on any bridge error. Hand-maintained .m
(no .nb pair), opt-in load. Headless test: testing/t_gpumax.wls.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: Documentation consolidation

**Files:**
- Move: `examples/gpu_maxscore.md`, `examples/gpu_maxscore_certification.md`, `examples/gpu_maxscore_algorithms.md`, `examples/batched_cr.README.md`, `examples/recommendations.README.md` → `python/docs/`
- Modify: `python/README.md` (complete it), `README.md` (repo root, append section), `/home/tchr/ApparentServices/MSE/CLAUDE.md`
- Delete: `examples/run.README.md` (content absorbed into `python/README.md`)
- Create: `RELEASE.md`

**Interfaces:**
- Consumes: everything built in Tasks 1–7.
- Produces: docs matching the new layout; `RELEASE.md` push checklist consumed by the user after Task 9.

- [ ] **Step 1: Move the doc files and delete run.README.md**

```bash
git mv examples/gpu_maxscore.md examples/gpu_maxscore_certification.md examples/gpu_maxscore_algorithms.md examples/batched_cr.README.md examples/recommendations.README.md python/docs/
git rm examples/run.README.md
```

- [ ] **Step 2: Complete `python/README.md`**

Extend the Task-4 skeleton with three sections (keep Setup/Tests as written):

1. **Command reference** — port every command from the old `examples/run.README.md`, rewritten for the new layout (all run from `python/`): tests as in the skeleton; algorithms as `../examples/.venv/bin/python -m msegpu.allalgos.exact_k2 tests/data/k2.dataArray.csv --groupids tests/data/k2.groupIDs.csv   # 209/210` (one line per algorithm, keeping the expected-optimum comments from run.README.md); core CLIs `python -m msegpu.gpu_maxscore ../examples/m1small.dataArray.csv --golden ../examples/m1small.golden.csv` etc.; CR pipeline `python -m msegpu.batched_cr ../examples/full25.dataArray.csv ../examples/full25.groupIDs.csv --method all --ss-size 12 --B 200 --make-pos-def --out full25cr`; regeneration `python -m msegpu.allalgos.make_datasets` and `python -m msegpu.build_dataarray ../import/round1m5-1.xls.pre.dat m5`. Also port the Cautions section (paranoid runtimes, wolframscript kernel license, VRAM sharing) verbatim from run.README.md before deleting it.
2. **Bridge spec** — the CLI synopsis and both JSON contracts, copied from the docstrings of `bridge.py`/`bridge_cr.py`, plus the Mathematica quick-start:

```markdown
## Calling from Mathematica

    directory = "/absolute/path/to/MSE-Mathematica/";
    Get["gpumax.m", Path -> directory];
    gpuSelfTest[]
    res = gpuMaximize[dataArray, "exact"];      (* res["bestCount"], res["bestBeta"] *)
    cr = gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12];
```

3. **Was → is path table**:

```markdown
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
```

- [ ] **Step 3: Append a section to the repo root `README.md`**

```markdown
## Python GPU toolkit (python/) and the gpumax.m bridge

`python/msegpu` is a GPU-accelerated companion to the Mathematica library:
certified-exact maximization (k <= 3 and generic k), 13 maximization
algorithms with a shared CLI, and batched confidence regions (subsampling /
smoothed / CJN cube-root bootstrap) that run all replications in one GPU
batch. Setup and command reference: `python/README.md`.

From a notebook, load the bridge (after mse.m, optional — requires the venv):

    Get["gpumax.m", Path -> directory];
    gpuSelfTest[]
    gpuMaximize[dataArray, "exact"]
    gpuCR[dataArray, groupIDs, "subsampling", "B" -> 200, "ssSize" -> 12]
```

- [ ] **Step 4: Update `/home/tchr/ApparentServices/MSE/CLAUDE.md`**

Two edits in the MSE-Mathematica section: (a) in the Directories list, change the `examples/` bullet to `- examples/ — runnable notebooks showing each variant, plus the real-data CSV exports (dataArray/groupIDs/golden) and export_dataArray.wls` and add bullets `- python/ — the msegpu Python GPU package: certified exact + 13 algorithms + batched CRs; tests in python/tests; docs in python/docs; see python/README.md` and `- gpumax.m — HAND-MAINTAINED (no .nb pair) opt-in bridge: Get["gpumax.m", Path -> directory] then gpuMaximize/gpuCR call python -m msegpu.bridge via RunProcess`; (b) fix the sentence referencing `examples/export_dataArray.wls runs this exact pipeline headless and exports … for the Python GPU port in examples/gpu_maxscore.py` — the exporter stays but the port is now `python/msegpu/`.

- [ ] **Step 5: Write `RELEASE.md`**

```markdown
# Publishing this release

Everything below is intentionally left for a human to run — nothing has
been pushed. The local history HAS been rewritten (git filter-repo) to
remove ~2.4 GiB of accidentally committed venv blobs, and filter-repo
removed the `origin` remote as a safety measure.

Backups made before surgery (delete them once you're satisfied):
- `../MSE-Mathematica-backup.bundle`      (pre-restructure, all refs)
- `../MSE-Mathematica-prerewrite.bundle`  (post-restructure, pre-rewrite)

## Checklist

1. Verify: `git log --oneline | head`, `python/README.md` test commands all
   green, `git count-objects -vH` (size-pack should be tens of MB, not GiB).
2. Re-add the remote:
   `git remote add origin git@github.com:tchronis/MSE-Mathematica.git`
3. Force-push every branch and tag (REWRITES the remote history — any other
   clone of this repo must be re-cloned afterwards):
   `git push --force --all origin && git push --force --tags origin`
4. Merge `maximization-impro` into `master` (locally or via PR) and tag:
   `git tag -a v1.0.0 -m "Python GPU toolkit + gpumax.m bridge" && git push origin v1.0.0`
5. Old checkouts/clones elsewhere: re-clone; do not pull across the rewrite.
```

- [ ] **Step 6: Verify no stale paths remain**

```bash
grep -rn "allalgos/" --include="*.md" python/ README.md | grep -v "msegpu.allalgos\|python/docs\|tests/data\|was\|old ("
grep -rn "examples/gpu_maxscore\|examples/batched_cr\|examples/allalgos" --include="*.md" . 2>/dev/null | grep -v "\.git/\|docs/superpowers\|was\|old ("
```

Expected: no hits outside the was→is table and the superpowers spec/plan. Fix any stragglers.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "docs: consolidate GPU toolkit docs under python/docs; add RELEASE.md

python/README.md is the entry point (setup, tests, command reference,
bridge spec, was->is table); root README and CLAUDE.md updated for the new
layout; RELEASE.md documents the manual force-push steps.

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: History rewrite + final verification (LAST — destructive, local only)

**Files:**
- No working-tree changes; rewrites `.git` history. Creates `../MSE-Mathematica-prerewrite.bundle`.

**Interfaces:**
- Consumes: the clean, fully committed state of Tasks 1–8.
- Produces: a small repo (venv/pycache blobs purged from all refs), `origin` remote removed; user pushes later per `RELEASE.md`.

- [ ] **Step 1: Preconditions — clean tree, second backup**

```bash
git status --short          # MUST be empty; do not proceed otherwise
git bundle create ../MSE-Mathematica-prerewrite.bundle --all
git bundle verify ../MSE-Mathematica-prerewrite.bundle
```

- [ ] **Step 2: Install git-filter-repo (not currently installed)**

```bash
examples/.venv/bin/pip install git-filter-repo
examples/.venv/bin/git-filter-repo --version
```

- [ ] **Step 3: Rewrite history**

```bash
examples/.venv/bin/git-filter-repo --force --invert-paths \
  --path examples/.venv --path-glob '*/__pycache__/*'
```

(`--force` is required because this is not a fresh clone; that is exactly why the two bundles exist. filter-repo also deletes the `origin` remote — expected, leave it.)

- [ ] **Step 4: Verify the rewrite**

```bash
git count-objects -vH | grep size-pack        # expect MB-scale, not 2.47 GiB
git log --oneline | head -15                  # history intact, new messages present
git ls-files | grep -c "\.venv/\|__pycache__" # expect 0
ls examples/.venv/bin/python                  # venv still on disk (untracked)
git remote -v                                 # expect: no output (origin removed)
```

- [ ] **Step 5: Full test suite post-rewrite**

```bash
cd python
../examples/.venv/bin/python tests/test_gpu_maxscore.py
../examples/.venv/bin/python tests/test_gpu_maxscore_k3.py
../examples/.venv/bin/python tests/test_allalgos.py
../examples/.venv/bin/python tests/test_fixtures.py
../examples/.venv/bin/python tests/test_batched_cr.py
../examples/.venv/bin/python tests/test_bridge.py
cd ..
```

Expected: `ALL TESTS PASSED` ×6. If wolframscript was available in Task 7, also re-run `timeout 900 wolframscript -file testing/t_gpumax.wls`.

- [ ] **Step 6: Report**

No commit (the rewrite rewrote them all). Report to the user: final `size-pack`, the two bundle paths, confirmation that nothing was pushed and `origin` is unset, and the `RELEASE.md` checklist location.

---

## Self-review notes

- **Spec coverage**: hygiene+rewrite (Tasks 1, 9), `python/` package layout (2–4), bridge contract (5–6), `gpumax.m` + API + selftest + `t_gpumax.wls` (7), docs incl. was→is table + `RELEASE.md` + CLAUDE.md (8), "local only" honored throughout (no push anywhere), venv stays at `examples/.venv` (Global Constraints), per-algo CLIs preserved via `python -m` (3.7), estimates CSV re-import in `gpuCR` (7.3).
- **Known judgment calls encoded above**: absolute `from msegpu import …` imports (not relative) so uninstalled `sys.path` use works; ALL-CAPS option keys (`B`, `F`, `CR`) bypass snake_casing; `bridge_cr.py` split from `bridge.py` so Task 5 is shippable alone; kernel-license fallback is "defer honestly", never hang.
- **Type consistency**: `bridge.main(argv) -> int`; `run_cr(args, options) -> dict`; JSON keys snake_case, Mathematica keys camelCase via `gpuToCamel`; `check(name, cond, detail="")` house style everywhere.
