"""QoS metric normalization and weighted utility evaluation against immutable baseline bounds."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from src.service_registry import BaselineBounds, CloudService, MetricBounds

DEFAULT_EQUAL_WEIGHT: float = 0.25


def _clamp_unit(value: float) -> float:
    """Clamp a finite value into [0.0, 1.0]."""
    if not math.isfinite(value):
        return 0.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def normalize_cost_metric(value: float, bounds: MetricBounds, *, clip: bool = True) -> float:
    """Normalize a lower-is-better metric via x' = (x_max - x) / (x_max - x_min)."""
    if value is None or not math.isfinite(float(value)):
        return 0.0
    if not (math.isfinite(bounds.min_val) and math.isfinite(bounds.max_val)):
        return 0.0
    span = bounds.max_val - bounds.min_val
    if span <= 0.0:
        return 1.0
    raw = (bounds.max_val - float(value)) / span
    return _clamp_unit(raw) if clip else float(raw)


def normalize_benefit_metric(value: float, bounds: MetricBounds, *, clip: bool = True) -> float:
    """Normalize a higher-is-better metric via x' = (x - x_min) / (x_max - x_min)."""
    if value is None or not math.isfinite(float(value)):
        return 0.0
    if not (math.isfinite(bounds.min_val) and math.isfinite(bounds.max_val)):
        return 0.0
    span = bounds.max_val - bounds.min_val
    if span <= 0.0:
        return 1.0
    raw = (float(value) - bounds.min_val) / span
    return _clamp_unit(raw) if clip else float(raw)


@dataclass(frozen=True)
class QoSWeights:
    """Normalized QoS metric weights guaranteed to sum to 1.0."""

    latency: float = 0.30
    cost: float = 0.25
    availability: float = 0.25
    reliability: float = 0.20

    def __post_init__(self) -> None:
        raw = (self.latency, self.cost, self.availability, self.reliability)
        for name, val in zip(("latency", "cost", "availability", "reliability"), raw):
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f"QoS weight '{name}' must be a finite number, got {val!r}.")
            if float(val) < 0.0:
                raise ValueError(f"QoS weight '{name}' cannot be negative, got {val!r}.")

        total = sum(float(v) for v in raw)
        if total == 0.0:
            norm = (DEFAULT_EQUAL_WEIGHT, DEFAULT_EQUAL_WEIGHT, DEFAULT_EQUAL_WEIGHT, DEFAULT_EQUAL_WEIGHT)
        else:
            norm = tuple(float(v) / total for v in raw)

        object.__setattr__(self, "latency", norm[0])
        object.__setattr__(self, "cost", norm[1])
        object.__setattr__(self, "availability", norm[2])
        object.__setattr__(self, "reliability", norm[3])

    @classmethod
    def equal(cls) -> QoSWeights:
        """Return equal weights (0.25 across all four QoS dimensions)."""
        return cls(0.25, 0.25, 0.25, 0.25)

    def as_dict(self) -> dict[str, float]:
        """Return weights as a dictionary."""
        return {
            "latency": self.latency,
            "cost": self.cost,
            "availability": self.availability,
            "reliability": self.reliability,
        }

    @property
    def total(self) -> float:
        """Sum of normalized weights (always ~1.0)."""
        return self.latency + self.cost + self.availability + self.reliability


@dataclass(frozen=True)
class QoSScoreBreakdown:
    """Detailed normalized and weighted QoS score breakdown for one service."""

    service_id: str
    service_name: str
    category: str
    total_score: float
    normalized_scores: dict[str, float]
    weighted_contributions: dict[str, float]
    raw_metrics: dict[str, float]
    weights_used: QoSWeights


class QoSEvaluator:
    """Evaluates normalized per-dimension QoS scores and weighted aggregate utility Q(s)."""

    def __init__(self, weights: QoSWeights | None = None, *, clip_normalized: bool = True) -> None:
        self.weights = weights if weights is not None else QoSWeights()
        self.clip_normalized = clip_normalized

    def evaluate_service(
        self,
        service: CloudService,
        bounds: BaselineBounds,
        weights: QoSWeights | None = None,
    ) -> QoSScoreBreakdown:
        """Compute normalized scores and Q(s) = sum(w_i * q_i(s)) for a single service."""
        w = weights if weights is not None else self.weights

        q_latency = normalize_cost_metric(service.latency, bounds.latency, clip=self.clip_normalized)
        q_cost = normalize_cost_metric(service.cost, bounds.cost, clip=self.clip_normalized)
        q_availability = normalize_benefit_metric(service.availability, bounds.availability, clip=self.clip_normalized)
        q_reliability = normalize_benefit_metric(service.reliability, bounds.reliability, clip=self.clip_normalized)

        normalized = {
            "latency": q_latency,
            "cost": q_cost,
            "availability": q_availability,
            "reliability": q_reliability,
        }
        contributions = {
            "latency": w.latency * q_latency,
            "cost": w.cost * q_cost,
            "availability": w.availability * q_availability,
            "reliability": w.reliability * q_reliability,
        }
        total_score = sum(contributions.values())

        return QoSScoreBreakdown(
            service_id=service.service_id,
            service_name=service.name,
            category=service.category,
            total_score=total_score,
            normalized_scores=normalized,
            weighted_contributions=contributions,
            raw_metrics={
                "latency": float(service.latency),
                "cost": float(service.cost),
                "availability": float(service.availability),
                "reliability": float(service.reliability),
            },
            weights_used=w,
        )

    def evaluate_many(
        self,
        services: Iterable[CloudService],
        bounds: BaselineBounds,
        weights: QoSWeights | None = None,
    ) -> list[QoSScoreBreakdown]:
        """Evaluate QoS breakdowns for multiple services against the given baseline bounds."""
        return [self.evaluate_service(svc, bounds, weights=weights) for svc in services]
