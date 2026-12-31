import numpy as np


def population_rate(config, K, inv_phi, J):
    dispersion = config["simulation"]["rate_dispersion"]
    quantiles = (np.arange(1, J + 1) - 0.5) / J
    return K * np.exp(dispersion * inv_phi(quantiles))


def time_grid(n, L):
    return (np.arange(1, L + 1) - 0.5) / (L * n)


def exposure_profile(D, n, k, u):
    numerator = D * np.exp(-k[:, None] * u[None, :])
    denominator = n * (-np.expm1(-k / n))
    return numerator / denominator[:, None]
