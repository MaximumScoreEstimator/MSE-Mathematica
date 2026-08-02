"""Parallel-tempered MCMC on the Laplace-type quasi-posterior exp(tau*S)
(Chernozhukov-Hong 2003), GPU-batched (any k). See mcmc_lte.README.md.

All temperature x chain states move simultaneously (one batched objective
evaluation per sweep); random-walk Metropolis within each temperature,
periodic replica swaps between adjacent temperatures, and step sizes
adapted toward ~25% acceptance during burn-in.  Returns the best state
visited (fp64 re-scored).  Quasi-posterior draws exist at the coldest
temperature, but naive quasi-Bayes intervals are NOT valid for cube-root
estimators — treat this as a global maximizer, not an inference engine.
"""
import numpy as np
import torch

from msegpu.allalgos import common
from msegpu import gpu_maxscore as gm


def solve(A, box=(-10.0, 10.0), chains=32, temps=8, iters=1500,
          tau_min=0.05, tau_max=2.0, swap_every=10, seed=0, device=None):
    A = np.asarray(A, dtype=np.float64)
    k = A.shape[1] - 1
    device = gm.get_device(device)
    A32 = torch.as_tensor(A, dtype=torch.float32, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    lo, hi = float(box[0]), float(box[1])
    tau = torch.as_tensor(
        np.geomspace(tau_min, tau_max, temps), dtype=torch.float32,
        device=device)[:, None]                          # (T, 1)

    def score(X):                                        # X: (T, C, k)
        ext = torch.cat([torch.ones(temps * chains, 1, device=device),
                         X.reshape(-1, k)], dim=1)
        return ((A32 @ ext.T) >= 0).sum(0).to(torch.float32) \
            .reshape(temps, chains)

    X = torch.rand(temps, chains, k, generator=g, device=device) \
        * (hi - lo) + lo
    S = score(X)
    sigma = torch.full((temps, 1, 1), (hi - lo) / 10.0, device=device)
    best_S, best_X = -1.0, X[0, 0].clone()
    acc_hist = torch.zeros(temps, device=device)
    for it in range(iters):
        prop = (X + sigma * torch.randn(temps, chains, k, generator=g,
                                        device=device)).clamp_(lo, hi)
        Sp = score(prop)
        accept = torch.rand(temps, chains, generator=g, device=device) \
            .log() < tau * (Sp - S)
        X = torch.where(accept[:, :, None], prop, X)
        S = torch.where(accept, Sp, S)
        acc_hist += accept.float().mean(1)
        m = int(torch.argmax(S))
        if float(S.flatten()[m]) > best_S:
            best_S = float(S.flatten()[m])
            best_X = X.reshape(-1, k)[m].clone()
        if it % swap_every == swap_every - 1:
            for t in range(temps - 1):
                d = (tau[t] - tau[t + 1]) * (S[t + 1] - S[t])
                sw = torch.rand(chains, generator=g, device=device) \
                    .log() < d.squeeze(0)
                Xt = X[t].clone()
                X[t][sw], X[t + 1][sw] = X[t + 1][sw], Xt[sw]
                St = S[t].clone()
                S[t][sw], S[t + 1][sw] = S[t + 1][sw], St[sw]
        if it % 50 == 49 and it < iters // 2:            # step adaptation
            rate = (acc_hist / 50.0)[:, None, None]
            sigma *= torch.exp(0.5 * (rate - 0.25))
            sigma.clamp_(1e-4 * (hi - lo), hi - lo)
            acc_hist.zero_()
    beta = best_X.double().cpu().numpy().tolist()
    return {"best_count": common.rescore(A, beta), "best_beta": beta,
            "n_evaluated": iters * temps * chains}


def _args(ap):
    ap.add_argument("--box", nargs=2, type=float, default=(-10.0, 10.0))
    ap.add_argument("--chains", type=int, default=32)
    ap.add_argument("--temps", type=int, default=8)
    ap.add_argument("--iters", type=int, default=1500)


if __name__ == "__main__":
    common.standard_cli(solve, "parallel-tempered MCMC (LTE)", _args)
