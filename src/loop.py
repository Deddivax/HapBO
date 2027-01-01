"""Generic finite-grid sequential optimizer, used for both HPO and dose search."""
import numpy as np
from .gp import fit_gp, predict_gp
from .policy import select_next, feasibility_probability


def run_episode(X, evaluate, settings, initial, budget, seed, method, belief=None, limit=None):
    """evaluate(row_index) returns score U and optional H. All IDs here zero-based."""
    X = np.asarray(X, float)
    N = len(X)
    if not 1 <= len(initial) <= budget <= N or len(set(initial)) != len(initial) or any(not 0 <= i < N for i in initial):
        raise ValueError("Invalid budget/initial design")
    rng = np.random.default_rng(seed)
    mask = np.ones(N, bool)
    records, decisions, observed, U, H = [], [], [], [], []
    for t in range(budget):
        diag = None
        if t < len(initial):
            i = int(initial[t])
        elif method == "uniform":
            i = int(rng.choice(np.flatnonzero(mask)))
        elif method == "belief_only":
            i = int(np.argmax(np.where(mask, belief.pi, -np.inf)))
        else:
            mu, std = predict_gp(fit_gp(X[observed], U, settings, "U"), X)
            if limit is None:
                p, best = None, max(U)
            else:
                hmu, hstd = predict_gp(fit_gp(X[observed], H, settings, "H"), X)
                p = feasibility_probability(hmu, hstd, limit)
                feasible = [u for u,h in zip(U,H) if h <= limit]
                best = max(feasible) if feasible else None
            i, diag = select_next(mask, mu, std, best, belief, p)
        if not mask[i]:
            raise RuntimeError("Repeated candidate")
        if diag is not None:
            for j in np.flatnonzero(mask):
                row = {key: float(diag[key][j]) for key in ("mu","std","ei","p","pi","multiplier","base","score")}
                decisions.append(dict(t=t+1, index=int(j), selected=j==i,
                    alpha=diag["alpha"], raw_index=diag["raw_index"],
                    feasibility_first=diag["feasibility_first"], **row))
        # One logical evaluation. Failures are errors, never silently replaced.
        result = evaluate(i)
        u = float(result["U"])
        h = float(result["H"]) if limit is not None else None
        if not np.isfinite(u) or (h is not None and not np.isfinite(h)):
            raise ValueError("Invalid oracle response")
        observed.append(i); U.append(u); H.append(h); mask[i] = False
        feasible = [v for v,a in zip(U,H) if limit is None or a <= limit]
        records.append(dict(t=t+1, index=i, U=u, H=h,
            best_U=max(feasible) if feasible else None,
            feasible_found=bool(feasible)))
    return records, decisions