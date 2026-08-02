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


if __name__ == "__main__":
    test_list()
    test_maximize_exact()
    test_maximize_de_with_options_and_groupids()
    test_unknown_algo_is_error_json()
    test_unknown_option_is_error_json()
    test_module_invocation()
    test_cr_requires_groupids()
    test_cr_subsampling_contract()
    test_cr_smoothed_contract()
    test_cr_cjn_contract()
    test_cr_full25_smoke()
    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("ALL TESTS PASSED")
