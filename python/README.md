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
