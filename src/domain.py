
from dataclasses import dataclass
from typing import Optional

import numpy as np


# ============================================================
# Data structures
# ============================================================

@dataclass(frozen=True)
class Candidate:
    """
    Unique configuration of the search space.

    Identity is defined by the integer pair (i, n),
    not by floating-point coordinates.
    """
    candidate_id: int
    i: int
    D: float
    n: int


@dataclass
class Grid:
    """
    Ordered representation of the admissible search space.
    """

    candidates: list[Candidate]

    # Mapping: (i, n) -> candidate_id
    index: dict[tuple[int, int], int]

    # Raw coordinates: [D, n]
    raw: np.ndarray

    # Normalized coordinates: [D_norm, n_norm]
    normalized: np.ndarray

    # Domain limits used for normalization
    D_min: float
    D_max: float
    n_min: int
    n_max: int

    @property
    def axes(self):
        return ("quantity", "fractions")

    def __len__(self) -> int:
        return len(self.candidates)


# ============================================================
# Domain validation and candidate admissibility
# ============================================================

def validate_domain_config(config: dict) -> None:
    """
    Validate the domain configuration.

    Raises
    ------
    ValueError
        If the configuration is inconsistent.
    """

    required = {
        "i_min",
        "i_max",
        "divisor",
        "n_min",
        "n_max",
        "max_per_fraction",
        "allow_repeats"
    }

    missing = required - config.keys()

    if missing:
        raise ValueError(
            f"Missing domain parameters: {sorted(missing)}"
        )

    if config["i_min"] <= 0:
        raise ValueError("i_min must be positive.")

    if config["i_max"] < config["i_min"]:
        raise ValueError("i_max must be >= i_min.")

    if config["divisor"] <= 0:
        raise ValueError("divisor must be positive.")

    if config["n_min"] <= 0:
        raise ValueError("n_min must be positive.")

    if config["n_max"] < config["n_min"]:
        raise ValueError("n_max must be >= n_min.")

    if config["max_per_fraction"] <= 0:
        raise ValueError("max_per_fraction must be positive.")

    if not isinstance(config["allow_repeats"], bool):
        raise ValueError("allow_repeats must be a boolean.")


def is_allowed(
    i: int,
    n: int,
    config: dict
) -> bool:
    """
    Check whether the pair (i, n) belongs to the domain.

    The constraint is:

        D / n <= max_per_fraction

    with D = i / divisor.

    An integer comparison is used to avoid floating-point
    errors.
    """

    if not (
        config["i_min"] <= i <= config["i_max"]
    ):
        return False

    if not (
        config["n_min"] <= n <= config["n_max"]
    ):
        return False

    max_i = (
        config["max_per_fraction"]
        * config["divisor"]
        * n
    )

    return i <= max_i


# ============================================================
# Grid construction
# ============================================================

def build_grid(config: dict) -> Grid:
    """
    Enumerate all admissible candidates.

    Ordering:
        1. Increasing number of fractions n.
        2. Increasing integer index i.

    Candidate IDs start at 1.
    """

    validate_domain_config(config)

    candidates = []
    index = {}

    candidate_id = 1

    for n in range(
        config["n_min"],
        config["n_max"] + 1
    ):

        for i in range(
            config["i_min"],
            config["i_max"] + 1
        ):

            if not is_allowed(i, n, config):
                continue

            D = i / config["divisor"]

            candidate = Candidate(
                candidate_id=candidate_id,
                i=i,
                D=D,
                n=n
            )

            candidates.append(candidate)
            index[(i, n)] = candidate_id

            candidate_id += 1

    if not candidates:
        raise ValueError("The admissible grid is empty.")

    # Raw coordinates: [D, n]
    raw = np.array(
        [[c.D, c.n] for c in candidates],
        dtype=float
    )

    D_min = config["i_min"] / config["divisor"]
    D_max = config["i_max"] / config["divisor"]

    n_min = config["n_min"]
    n_max = config["n_max"]

    # Normalize over the complete nominal domain,
    # not over the observed or remaining candidates.
    normalized = np.empty_like(raw)

    normalized[:, 0] = (
        raw[:, 0] - D_min
    ) / (D_max - D_min or 1.0)

    normalized[:, 1] = (
        raw[:, 1] - n_min
    ) / (n_max - n_min or 1.0)

    return Grid(
        candidates=candidates,
        index=index,
        raw=raw,
        normalized=normalized,
        D_min=D_min,
        D_max=D_max,
        n_min=n_min,
        n_max=n_max
    )


# ============================================================
# Candidate resolution
# ============================================================

def resolve_candidate(
    grid: Grid,
    candidate_id: Optional[int] = None,
    i: Optional[int] = None,
    n: Optional[int] = None
) -> Candidate:
    """
    Retrieve a candidate either by its stable ID
    or by its integer coordinates (i, n).
    """

    if candidate_id is not None:

        if i is not None or n is not None:
            raise ValueError(
                "Provide candidate_id OR (i, n), not both."
            )

        if not 1 <= candidate_id <= len(grid):
            raise KeyError(
                f"Unknown candidate_id: {candidate_id}"
            )

        return grid.candidates[candidate_id - 1]

    if i is None or n is None:
        raise ValueError(
            "Both i and n must be provided."
        )

    candidate_id = grid.index.get((i, n))

    if candidate_id is None:
        raise KeyError(
            f"Candidate (i={i}, n={n}) is not admissible."
        )

    return grid.candidates[candidate_id - 1]


# ============================================================
# Availability mask
# ============================================================

def available_mask(
    grid: Grid,
    observed_ids: list[int],
    allow_repeats: bool = False
) -> np.ndarray:
    """
    Return a boolean mask of available candidates.

    True  -> candidate can be selected.
    False -> candidate is unavailable.

    The mask always has length N = len(grid).
    """

    observed_ids = set(observed_ids)

    invalid_ids = observed_ids - set(
        range(1, len(grid) + 1)
    )

    if invalid_ids:
        raise ValueError(
            f"Unknown observed IDs: {sorted(invalid_ids)}"
        )

    mask = np.ones(len(grid), dtype=bool)

    if not allow_repeats:

        for candidate_id in observed_ids:
            mask[candidate_id - 1] = False

    return mask
