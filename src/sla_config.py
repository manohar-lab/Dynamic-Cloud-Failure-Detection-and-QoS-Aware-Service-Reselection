"""Constraint-first SLA eligibility configuration and candidate disqualification engine."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from src.service_registry import CloudService, is_service_operational


@dataclass(frozen=True)
class RejectionReason:
    """Structured explanation for why a candidate service failed eligibility filtering."""

    code: str
    metric: str
    message: str
    actual: object = None
    threshold: object = None


@dataclass(frozen=True)
class DisqualificationRecord:
    """Full disqualification record for an ineligible service."""

    service_id: str
    service_name: str
    category: str
    reasons: tuple[RejectionReason, ...]

    @property
    def summary(self) -> str:
        """Human-readable concatenation of all rejection reasons."""
        return "; ".join(r.message for r in self.reasons)


@dataclass(frozen=True)
class EligibilityReport:
    """Result of constraint-first SLA and operational eligibility filtering."""

    eligible_services: list[CloudService]
    disqualified_services: dict[str, DisqualificationRecord]
    no_eligible_reason: str | None = None

    @property
    def has_eligible(self) -> bool:
        """Return True when at least one eligible service exists."""
        return len(self.eligible_services) > 0


def _is_valid_finite_number(value: object) -> bool:
    """Return True if value can be converted to a finite float (excluding bool)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric)


@dataclass(frozen=True)
class SLAConfig:
    """Configurable SLA compliance thresholds enforced before QoS ranking."""

    max_latency_ms: float = 150.0
    min_availability_pct: float = 99.0
    min_reliability_pct: float = 99.0
    require_operational: bool = True

    def __post_init__(self) -> None:
        if not _is_valid_finite_number(self.max_latency_ms) or float(self.max_latency_ms) <= 0.0:
            raise ValueError(f"max_latency_ms must be a finite positive number, got {self.max_latency_ms!r}.")
        if not _is_valid_finite_number(self.min_availability_pct) or not (0.0 <= float(self.min_availability_pct) <= 100.0):
            raise ValueError(
                f"min_availability_pct must be between 0 and 100, got {self.min_availability_pct!r}."
            )
        if not _is_valid_finite_number(self.min_reliability_pct) or not (0.0 <= float(self.min_reliability_pct) <= 100.0):
            raise ValueError(
                f"min_reliability_pct must be between 0 and 100, got {self.min_reliability_pct!r}."
            )

    def check_service(self, service: CloudService) -> list[RejectionReason]:
        """Validate operational state, metric sanity, and SLA constraints for one service."""
        reasons: list[RejectionReason] = []

        if self.require_operational and not is_service_operational(service.operational_status):
            reasons.append(
                RejectionReason(
                    code="OPERATIONAL_DOWN",
                    metric="operational_status",
                    message=f"Service operational status is '{service.operational_status}' (required 'UP').",
                    actual=service.operational_status,
                    threshold="UP",
                )
            )

        # Validate all four metrics for missing / NaN / inf / out-of-range values
        metric_checks = [
            ("latency", service.latency, lambda v: v >= 0.0, "non-negative finite ms"),
            ("cost", service.cost, lambda v: v >= 0.0, "non-negative finite cost"),
            ("availability", service.availability, lambda v: 0.0 <= v <= 100.0, "percentage in [0, 100]"),
            ("reliability", service.reliability, lambda v: 0.0 <= v <= 100.0, "percentage in [0, 100]"),
        ]
        invalid_metrics: set[str] = set()
        for metric_name, raw_val, domain_ok, desc in metric_checks:
            if not _is_valid_finite_number(raw_val) or not domain_ok(float(raw_val)):
                invalid_metrics.add(metric_name)
                reasons.append(
                    RejectionReason(
                        code="INVALID_METRIC",
                        metric=metric_name,
                        message=f"Invalid or non-finite '{metric_name}' value ({raw_val!r}); expected {desc}.",
                        actual=raw_val,
                        threshold=desc,
                    )
                )

        if "latency" not in invalid_metrics and float(service.latency) > float(self.max_latency_ms):
            reasons.append(
                RejectionReason(
                    code="SLA_LATENCY_EXCEEDED",
                    metric="latency",
                    message=f"Latency {float(service.latency):.2f} ms exceeds SLA max {self.max_latency_ms:.2f} ms.",
                    actual=float(service.latency),
                    threshold=float(self.max_latency_ms),
                )
            )

        if "availability" not in invalid_metrics and float(service.availability) < float(self.min_availability_pct):
            reasons.append(
                RejectionReason(
                    code="SLA_AVAILABILITY_BELOW_MIN",
                    metric="availability",
                    message=(
                        f"Availability {float(service.availability):.3f}% is below SLA min "
                        f"{self.min_availability_pct:.3f}%."
                    ),
                    actual=float(service.availability),
                    threshold=float(self.min_availability_pct),
                )
            )

        if "reliability" not in invalid_metrics and float(service.reliability) < float(self.min_reliability_pct):
            reasons.append(
                RejectionReason(
                    code="SLA_RELIABILITY_BELOW_MIN",
                    metric="reliability",
                    message=(
                        f"Reliability {float(service.reliability):.3f}% is below SLA min "
                        f"{self.min_reliability_pct:.3f}%."
                    ),
                    actual=float(service.reliability),
                    threshold=float(self.min_reliability_pct),
                )
            )

        return reasons

    def filter_candidates(self, candidates: Iterable[CloudService]) -> EligibilityReport:
        """Apply constraint-first filtering; never falls back to ineligible candidates."""
        candidate_list = list(candidates)
        eligible: list[CloudService] = []
        disqualified: dict[str, DisqualificationRecord] = {}

        for svc in candidate_list:
            reasons = self.check_service(svc)
            if reasons:
                disqualified[svc.service_id] = DisqualificationRecord(
                    service_id=svc.service_id,
                    service_name=svc.name,
                    category=svc.category,
                    reasons=tuple(reasons),
                )
            else:
                eligible.append(svc)

        no_eligible_reason: str | None = None
        if not candidate_list:
            no_eligible_reason = "No candidate services were provided in the requested category."
        elif not eligible:
            no_eligible_reason = (
                f"All {len(candidate_list)} candidate service(s) failed operational or SLA eligibility checks; "
                "explicitly returning no-eligible-service state."
            )

        return EligibilityReport(
            eligible_services=eligible,
            disqualified_services=disqualified,
            no_eligible_reason=no_eligible_reason,
        )
