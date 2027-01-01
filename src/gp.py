"""Small exact GP for finite candidate sets. Hyperparameters fixed per campaign."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class GPState:
    X: np.ndarray
    mean: float
    amplitude: float
    lengths: np.ndarray
    L: np.ndarray
    weights: np.ndarray


def matern52(X, Y, lengths, amplitude):
    X, Y, lengths = np.asarray(X), np.asarray(Y), np.asarray(lengths)
    r = np.sqrt(5.0) * cdist(X / lengths, Y / lengths)
    return amplitude**2 * (1 + r + r**2 / 3) * np.exp(-r)


def fit_gp(X, y, settings, target):
    X, y = np.asarray(X, float), np.asarray(y, float)
    pars = settings["targets"][target]
    mean, amplitude = pars["mean"], pars["amplitude"]
    lengths = np.asarray(settings["length_scales"], float)
    noise, jitter = settings["noise_variance"], settings["jitter"]
    if (X.ndim != 2 or not len(X) or y.shape != (len(X),)
            or not np.isfinite(X).all() or not np.isfinite(y).all()
            or lengths.shape != (X.shape[1],) or not np.isfinite(lengths).all()
            or np.any(lengths <= 0) or not np.isfinite([mean, amplitude, noise, jitter]).all()
            or amplitude <= 0 or noise < 0 or jitter <= 0
            or settings["kernel"] != "matern52"):
        raise ValueError("Invalid GP observations/settings")
    K = matern52(X, X, lengths, amplitude)
    K[np.diag_indices_from(K)] += noise + jitter
    L, lower = cho_factor(K, lower=True)
    weights = cho_solve((L, lower), y - mean)
    return GPState(X, mean, amplitude, lengths, np.tril(L), weights)


def predict_gp(state, X):
    cross = matern52(state.X, np.asarray(X, float), state.lengths, state.amplitude)
    mu = state.mean + cross.T @ state.weights
    v = solve_triangular(state.L, cross, lower=True)
    var = state.amplitude**2 - np.sum(v**2, axis=0)
    if np.min(var) < -1e-10 * max(1, state.amplitude**2):
        raise FloatingPointError("Negative predictive variance")
    return mu, np.sqrt(np.maximum(var, 0))
