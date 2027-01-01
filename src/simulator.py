
import numpy as np
from scipy.special import ndtri, expit


def population_rates(K, dispersion, J):
    """
    Generate J lognormally distributed elimination rates.

    K: median elimination rate.
    dispersion: standard deviation in log-space.
    J: number of population quantiles.
    """
    quantiles = (np.arange(1, J + 1) - 0.5) / J
    return K * np.exp(dispersion * ndtri(quantiles))


def time_grid(n, L):
    """
    Generate L temporal midpoints over one inter-fraction interval.
    """
    return (np.arange(1, L + 1) - 0.5) / (L * n)


def exposure_profile(D, n, k, u):
    """
    Compute the exposure matrix C of shape (J, L).

    D: total administered quantity.
    n: number of fractions.
    k: elimination rates, shape (J,).
    u: temporal grid, shape (L,).
    """
    numerator = D * np.exp(-k[:, None] * u[None, :])
    denominator = n * (-np.expm1(-k / n))

    return numerator / denominator[:, None]


def response_indices(C, config):
    """
    Compute the low-exposure index O and high-exposure index H.

    Sigmoids are applied elementwise before averaging.
    """
    simulation = config["simulation"]

    O = np.mean(
        expit(
            (simulation["utility"]["center"] - C)
            / simulation["utility"]["width"]
        )
    )

    H = np.mean(
        expit(
            (C - simulation["high_exposure"]["center"])
            / simulation["high_exposure"]["width"]
        )
    )

    return O, H


def evaluate_candidate(config, group, candidate, K=None):
    """
    Evaluate one candidate for one group.

    Returns the group, candidate ID, utility U and exposure index H.
    """
    simulation = config["simulation"]

    J = simulation["n_quantiles"]
    L = simulation["n_time_steps"]
    dispersion = simulation["rate_dispersion"]
    fraction_cost = simulation["fraction_cost"]

    k = population_rates(K, dispersion, J)
    u = time_grid(candidate.n, L)

    C = exposure_profile(
        D=candidate.D,
        n=candidate.n,
        k=k,
        u=u
    )

    O, H = response_indices(C, config)

    U = 1.0 - O - fraction_cost * (candidate.n - 1)

    return {
        "group": group,
        "candidate_id": candidate.candidate_id,
        "U": float(U),
        "H": float(H)
    }


def make_group_simulator(config, group, K=None):
    """
    Prepare a deterministic evaluator for one group.

    Returns a function that takes a Candidate and returns
    its observation.
    """
    def evaluate(candidate):
        return evaluate_candidate(
            config=config,
            group=group,
            candidate=candidate,
            K=K
        )

    return evaluate

def individual_response(config, D, n, k):
    """Same synthetic structural model, at one specified clearance rate."""
    sim = config["simulation"]
    C = exposure_profile(D, n, np.array([k]), time_grid(n, sim["n_time_steps"]))
    O, H = response_indices(C, config)
    return float(1 - O - sim["fraction_cost"] * (n - 1)), float(H)
