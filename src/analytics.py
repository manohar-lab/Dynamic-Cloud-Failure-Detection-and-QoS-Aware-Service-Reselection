"""Audit logging, health distributions, trend tracking, and KPI analytics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading

from src.explainability import DecisionExplanation
from src.monitoring_engine import HealthState
from src.recommendation_engine import DecisionAction, RecommendationDecision


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry capturing each selection/reselection cycle."""

    cycle: int
    timestamp: str
    category: str
    mode: str
    action: str
    prior_service_id: str | None
    selected_service_id: str | None
    selected_score: float | None
    best_alternative_id: str | None
    best_alternative_score: float | None
    score_margin: float | None
    switched: bool
    is_emergency: bool
    override_revoked: bool
    eligible_count: int
    disqualified_count: int
    rationale: str


@dataclass(frozen=True)
class MetricTrendPoint:
    """Time-series observation point for latency, QoS utility, and health counts."""

    cycle: int
    timestamp: str
    category: str
    active_service_id: str | None
    active_latency: float | None
    active_qos_score: float | None
    best_qos_score: float | None
    healthy_count: int
    degraded_count: int
    critical_count: int
    down_count: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnalyticsTracker:
    """Thread-safe recorder for audit logs, health distribution snapshots, and KPI summaries."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self._lock = threading.RLock()
        self._max_records = max(1, int(max_records))
        self._audit_records: list[AuditRecord] = []
        self._trend_points: list[MetricTrendPoint] = []

    def record(
        self,
        decision: RecommendationDecision,
        explanation: DecisionExplanation,
        health_distribution: dict[str, int],
    ) -> tuple[AuditRecord, MetricTrendPoint]:
        """Append an AuditRecord and MetricTrendPoint for the completed decision cycle."""
        now_iso = _utc_now_iso()
        sel_bd = decision.selected_breakdown
        best_bd = decision.ranked_candidates[0] if decision.ranked_candidates else None

        audit = AuditRecord(
            cycle=decision.cycle,
            timestamp=now_iso,
            category=decision.category,
            mode=decision.mode,
            action=decision.action.value,
            prior_service_id=decision.prior_service_id,
            selected_service_id=decision.selected_service_id,
            selected_score=sel_bd.total_score if sel_bd is not None else None,
            best_alternative_id=explanation.best_alternative_id,
            best_alternative_score=explanation.best_alternative_score,
            score_margin=explanation.score_margin,
            switched=decision.switched,
            is_emergency=decision.is_emergency,
            override_revoked=decision.override_revoked,
            eligible_count=len(decision.ranked_candidates),
            disqualified_count=len(decision.disqualified_services),
            rationale=explanation.rationale,
        )

        trend = MetricTrendPoint(
            cycle=decision.cycle,
            timestamp=now_iso,
            category=decision.category,
            active_service_id=decision.selected_service_id,
            active_latency=sel_bd.raw_metrics["latency"] if sel_bd is not None else None,
            active_qos_score=sel_bd.total_score if sel_bd is not None else None,
            best_qos_score=best_bd.total_score if best_bd is not None else None,
            healthy_count=health_distribution.get(HealthState.HEALTHY.value, 0),
            degraded_count=health_distribution.get(HealthState.DEGRADED.value, 0),
            critical_count=health_distribution.get(HealthState.CRITICAL.value, 0),
            down_count=health_distribution.get(HealthState.DOWN.value, 0),
        )

        with self._lock:
            self._audit_records.append(audit)
            self._trend_points.append(trend)
            if len(self._audit_records) > self._max_records:
                self._audit_records = self._audit_records[-self._max_records :]
            if len(self._trend_points) > self._max_records:
                self._trend_points = self._trend_points[-self._max_records :]

        return audit, trend

    def get_audit_records(self) -> list[AuditRecord]:
        """Return recorded audit entries in chronological order."""
        with self._lock:
            return list(self._audit_records)

    def get_trend_points(self) -> list[MetricTrendPoint]:
        """Return recorded metric trend points in chronological order."""
        with self._lock:
            return list(self._trend_points)

    def get_kpi_summary(self) -> dict[str, int | float]:
        """Compute aggregate KPIs across recorded cycles."""
        with self._lock:
            records = list(self._audit_records)

        if not records:
            return {
                "total_cycles": 0,
                "total_switches": 0,
                "normal_switches": 0,
                "emergency_failovers": 0,
                "hysteresis_retentions": 0,
                "cooldown_retentions": 0,
                "override_revocations": 0,
                "no_eligible_cycles": 0,
            }

        return {
            "total_cycles": len(records),
            "total_switches": sum(1 for r in records if r.switched),
            "normal_switches": sum(1 for r in records if r.action == DecisionAction.QOS_SWITCH.value),
            "emergency_failovers": sum(1 for r in records if r.is_emergency),
            "hysteresis_retentions": sum(
                1 for r in records if r.action == DecisionAction.RETAINED_HYSTERESIS.value
            ),
            "cooldown_retentions": sum(1 for r in records if r.action == DecisionAction.RETAINED_COOLDOWN.value),
            "override_revocations": sum(1 for r in records if r.override_revoked),
            "no_eligible_cycles": sum(
                1 for r in records if r.action == DecisionAction.NO_ELIGIBLE_SERVICE.value
            ),
        }

    def clear(self) -> None:
        """Clear all audit and trend history."""
        with self._lock:
            self._audit_records.clear()
            self._trend_points.clear()
