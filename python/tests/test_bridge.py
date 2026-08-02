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
          and res["algo"] == "exact_k2" and len(res["best_beta"]) == 2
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
