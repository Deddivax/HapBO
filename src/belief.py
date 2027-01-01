
from dataclasses import dataclass
from math import isfinite
from typing import Literal, Mapping, Sequence

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from .domain import Grid


@dataclass(frozen=True)
class CompiledBelief:
    pi: np.ndarray
    alpha: float


class Card(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    id: StrictStr
    text: StrictStr
    origin: StrictStr
    weight: StrictFloat | StrictInt

    primitive: Literal["joint_gaussian"]

    axes: tuple[StrictStr, StrictStr]
    center: tuple[StrictFloat | StrictInt, StrictFloat | StrictInt]
    widths: tuple[StrictFloat | StrictInt, StrictFloat | StrictInt]

    confidence: Literal["low", "medium", "high"]

    @field_validator("id", "text", "origin")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("weight")
    @classmethod
    def validate_weight(cls, value: float) -> float:
        if not isfinite(value) or value < 0:
            raise ValueError("must be finite and non-negative")
        return value

    @field_validator("center")
    @classmethod
    def validate_center(cls, value):
        if not all(isfinite(x) for x in value):
            raise ValueError("coordinates must be finite")
        return value

    @field_validator("widths")
    @classmethod
    def validate_widths(cls, value):
        if not all(isfinite(x) and x > 0 for x in value):
            raise ValueError("widths must be finite and strictly positive")
        return value

    @model_validator(mode="after")
    def validate_axes(self):
        expected_axes = ("quantity", "fractions")

        if self.axes != expected_axes:
            raise ValueError(f"axes must be ordered as {expected_axes}")

        return self


def validate_card(data: dict) -> Card:
    try:
        return Card.model_validate(data)

    except ValidationError as exc:
        details = []

        for error in exc.errors():
            location = ".".join(str(x) for x in error["loc"])
            details.append(f"{location}: {error['msg']}")

        raise ValueError(
            "Invalid belief card:\n- " + "\n- ".join(details)
        ) from exc


def joint_peak(grid: Grid, card: Card) -> np.ndarray:
    if grid.axes != card.axes:
        raise ValueError(
            f"Grid axes {grid.axes} do not match card axes {card.axes}"
        )

    X = np.asarray(grid.raw, dtype=float)
    center = np.asarray(card.center, dtype=float)
    widths = np.asarray(card.widths, dtype=float)

    Z = (X - center) / widths
    return np.exp(-0.5 * np.sum(Z**2, axis=1))


def normalize_field(field: np.ndarray) -> np.ndarray:
    field = np.asarray(field, dtype=float)

    if field.ndim != 1 or not field.size or not np.isfinite(field).all():
        raise ValueError("Field must be a nonempty finite vector")
    minimum = np.min(field)
    maximum = np.max(field)

    if maximum == minimum:
        return np.ones_like(field)

    return (field - minimum) / (maximum - minimum)


CONFIDENCE_LEVELS = {
    "low": 0.20,
    "medium": 0.50,
    "high": 0.70,
}


def trust_level(
    cards: Sequence[Card],
    config: dict,
) -> float:
    config_cards = config["cards"]

    confidence = config_cards["overall_confidence"]
    origin_coefficients = config_cards["origin_coefficients"]

    total_weight = sum(card.weight for card in cards)

    if total_weight <= 0:
        raise ValueError(
            "No positive card weight available. Manual review is required."
        )

    origin_reliability = sum(
        card.weight * origin_coefficients[card.origin]
        for card in cards
    ) / total_weight

    alpha = CONFIDENCE_LEVELS[confidence] * origin_reliability

    return max(0.1, min(alpha, 0.9))


def compile_belief(
    grid: Grid,
    cards: Sequence[Card],
    config: dict,
) -> CompiledBelief:
    if not cards:
        raise ValueError("At least one card is required.")

    alpha = trust_level(cards, config)

    base = config["cards"].get("base", 0.0)
    belief_field = np.full(len(grid.raw), base, dtype=float)

    for card in cards:
        belief_field += card.weight * joint_peak(grid, card)

    pi = normalize_field(belief_field)

    return CompiledBelief(
        pi=pi,
        alpha=alpha,
    )


def compile_group_belief(grid: Grid, config: dict, group: str) -> CompiledBelief:
    """Adapt the existing configuration schema to the typed single-peak cards."""
    settings = config["cards"]
    doc = settings["beliefs"][group]
    cards = [
        validate_card(dict(
            id=f"{group}-{j}", text=doc["description"], origin=peak["origin"],
            weight=peak["weight"], primitive="joint_gaussian", axes=grid.axes,
            center=tuple(peak["center"]), widths=tuple(peak["std"]),
            confidence=settings["overall_confidence"]
        )) for j, peak in enumerate(doc["peaks"])
    ]
    local = {"cards": {**settings, "base": doc["baseline"]}}
    return compile_belief(grid, cards, local)


def from_numeric(values, alpha=0.5):
    """Numeric preference extension, not a full PSL compiler."""
    if not 0 <= alpha <= 0.9:
        raise ValueError("alpha must be in [0, 0.9]")
    return CompiledBelief(normalize_field(values), float(alpha))
