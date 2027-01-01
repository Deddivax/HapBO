"""Raw expected improvement with optional feasibility and fixed preference."""
import numpy as np
from scipy.special import ndtr

def expected_improvement(mu, std, best):
    mu, std = np.asarray(mu), np.asarray(std)
    gain = mu - best
    out = np.maximum(gain, 0)
    nz = std  > 0
    z = gain[nz] / std[nz]
    out[nz] = gain[nz] * ndtr(z) + std[nz] * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.maximum(out, 0)

def feasibility_probability(mu, std, limit):
    mu, std = np.asarray(mu), np.asarray(std)
    prob = (mu <= limit).astype(float)
    nz = std > 0
    prob[nz] = ndtr((limit - mu[nz]) / std[nz])
    return prob

def select_next(mask, mu, std, best, belief=None, p=None):
    mask = np.asarray(mask, dtype=bool)
    pi = np.ones(len(mask)) if belief is None else np.asarray(belief.pi)
    alpha = 0.0 if belief is None else belief.alpha
    p = np.ones(len(mask)) if p is None else p
    if best is None:
        base, ei = p.copy(), np.full(len(mask), np.nan)
        mult = np.ones(len(mask))
    else:
        ei = expected_improvement(mu, std, best)
        base = ei*p
        mult = 1-alpha+alpha*pi
    scores = base*mult
    index = int(np.argmax(np.where(mask, scores, -np.inf)))
    return index, dict(mu=mu, std=std, ei=ei, p=p, pi=pi, multiplier=mult, base=base, score=scores,
                        raw_index=int(np.argmax(np.where(mask, base, -np.inf))), alpha=alpha,
                        feasibility_first=best is None)
