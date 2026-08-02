"""Big-M mixed-integer formulation solved with HiGHS (any k, box-bounded).
See milp.README.md.

Florios-Skouras (2008) / Chen-Lee (2018) formulation with correct
bookkeeping: rows are deduplicated into weighted unique rows; rows always
satisfied in the box contribute a fixed base score; never-satisfiable rows
are dropped; the rest get one binary z_c with per-row-tight
M_c = -(min over box of the row value).  The reported best_count is ALWAYS
the fp64 re-score of the returned beta (solver feasibility tolerances can
inflate the claimed objective by counting rows at ~1e-6 slack, so the claim
and the re-score are reported separately).
"""
import numpy as np

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, box=(-10.0, 10.0), time_limit=60.0, eps=0.0, warm=True,
          mip_rel_gap=0.0, write_mps=None, seed=0, device=None):
    import highspy

    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    uniq, o, n, w = common.dedupe(A)
    lo, hi = common.box_arrays(box, k)
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    minrow = o + n @ mid - np.abs(n) @ half
    maxrow = o + n @ mid + np.abs(n) @ half
    always = minrow >= eps
    never = maxrow < eps
    active = ~always & ~never
    base = int(w[always].sum())
    dropped = int(w[never].sum())
    oa, na, wa = o[active], n[active], w[active]
    M = eps - minrow[active]                      # per-row tight big-M (> 0)
    nA = len(oa)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    inf = highspy.kHighsInf
    # columns: b_1..b_k continuous in box, then z_1..z_nA binary with cost w
    costs = np.concatenate([np.zeros(k), wa.astype(np.float64)])
    lower = np.concatenate([lo, np.zeros(nA)])
    upper = np.concatenate([hi, np.ones(nA)])
    h.addCols(k + nA, costs, lower, upper, 0, [], [], [])
    h.changeColsIntegrality(
        nA, np.arange(k, k + nA, dtype=np.int32),
        np.array([highspy.HighsVarType.kInteger] * nA))
    # rows:  n_c . b - M_c z_c >= eps - o_c - M_c
    starts = np.arange(nA, dtype=np.int32) * (k + 1)
    index = np.empty(nA * (k + 1), dtype=np.int32)
    value = np.empty(nA * (k + 1))
    for c in range(nA):
        index[c * (k + 1): c * (k + 1) + k] = np.arange(k)
        value[c * (k + 1): c * (k + 1) + k] = na[c]
        index[c * (k + 1) + k] = k + c
        value[c * (k + 1) + k] = -M[c]
    rlower = eps - oa - M
    rupper = np.full(nA, inf)
    h.addRows(nA, rlower, rupper, nA * (k + 1), starts, index, value)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    if warm:
        try:
            dw = gm.de_maximize(A, box=tuple(box), pop=64, gens=120,
                                seed=seed, device=device)
            b0 = np.clip(np.asarray(dw["best_beta"]), lo, hi)
            z0 = ((oa + na @ b0) >= eps).astype(np.float64)
            sol = highspy.HighsSolution()
            sol.col_value = np.concatenate([b0, z0]).tolist()
            h.setSolution(sol)
        except Exception as exc:  # warm start is best-effort only
            print(f"  (warm start skipped: {exc})")
    if write_mps:
        h.writeModel(write_mps)
    h.run()
    info = h.getInfo()
    solu = h.getSolution()
    beta = list(solu.col_value[:k])
    claimed = base + int(round(info.objective_function_value))
    rescored = common.rescore(A, beta)
    return {"best_count": rescored, "best_beta": beta,
            "claimed_count": claimed,
            "status": h.modelStatusToString(h.getModelStatus()),
            "mip_gap": float(info.mip_gap),
            "base_score": base, "dropped_never_sat": dropped,
            "binaries": nA}


def _args(ap):
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--time-limit", type=float, default=60.0,
                    dest="time_limit")
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--write-mps", dest="write_mps")


if __name__ == "__main__":
    common.standard_cli(solve, "big-M MILP (HiGHS)", _args)
