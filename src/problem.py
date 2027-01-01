"""One tiny dimensionless PK/response world. No patient data or clinical doses."""
import numpy as np
from scipy.special import expit, ndtri

FEATURES = ["quantity", "fractions", "elimination_rate", "group_B"]
GROUPS = ("A", "B")


def regimen_grid():
    """132 pairs (D,n), filtered before search by D/n <= 1.2."""
    return np.array([(i / 20, n) for n in range(1, 5)
                     for i in range(4, 41) if i <= 24*n], dtype=float)


def responses(X, config):
    """Vectorized individual labels [U,H]; X columns follow FEATURES."""
    X = np.asarray(X, dtype=float)
    D, n, k, _ = X.T
    if not np.isfinite(X).all() or np.any(D <= 0) or np.any(k <= 0) or np.any(n < 1):
        raise ValueError("Invalid dimensionless individual features")
    s = config["simulation"]
    L = s["time_points"]
    u = (np.arange(L) + .5)[None, :] / (L*n[:, None])
    C = (D/n)[:, None] * np.exp(-k[:, None]*u) / (-np.expm1(-k/n))[:, None]
    O = expit((.22-C)/.04).mean(axis=1)
    H = expit((C-.55)/.055).mean(axis=1)
    return np.column_stack([1-O-s["fraction_cost"]*(n-1), H])


def trial(config, size, seed):
    """One randomized regimen per independent virtual individual."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, size=size)
    s = config["simulation"]
    K = np.where(group == 0, s["median_rates"]["A"], s["median_rates"]["B"])
    k = K*np.exp(s["dispersion"]*rng.normal(size=size))
    grid = regimen_grid()
    pairs = grid[rng.integers(0,len(grid),size=size)]
    X = np.column_stack([pairs, k, group])
    return X, responses(X, config)


def population_features(config, group):
    """Rows for each regimen and deterministic population quantile, in grid order."""
    s = config["simulation"]
    # Always resolve the explicit group median, never K=None.
    K = float(s["median_rates"][group])
    J = int(s["population_quantiles"])
    if not np.isfinite(K) or K <= 0 or J < 1:
        raise ValueError("Group median K must be positive and J >= 1")
    k = K*np.exp(s["dispersion"]*ndtri((np.arange(J)+.5)/J))
    g = regimen_grid()
    X = np.column_stack([np.repeat(g,J,axis=0), np.tile(k,len(g)),
                         np.full(len(g)*J,float(group=="B"))])
    return X, len(g), J


def group_average(values, N, J):
    return np.asarray(values).reshape(N,J,2).mean(axis=1)


def candidate_choice(pred, limit):
    feasible = np.flatnonzero(pred[:,1] <= limit)
    if not len(feasible):
        return None  # abstain if none is predicted admissible
    return int(feasible[np.argmax(pred[feasible,0])])
