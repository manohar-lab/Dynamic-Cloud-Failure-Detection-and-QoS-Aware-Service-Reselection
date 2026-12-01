"""Thread-safe periodic health monitoring engine with four-state assessment and event deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import math
import threading
from typing import Callable

from src.service_registry import CloudService, ServiceRegistry, is_service_operational
from src.sla_config import SLAConfig


class HealthState(str, Enum):
    """Four discrete health states evaluated by the monitoring engine."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    DOWN = "DOWN"


@dataclass(frozen=True)
class HealthTransitionEvent:
    """Deduplicated state-transition event recorded when a service changes health state."""

    cycle: int
    timestamp: str
    service_id: str
    service_name: str
    category: str
    previous_state: HealthState
    current_state: HealthState
    reason: str


@dataclass(frozen=True)
class MonitoringSnapshot:
    """Point-in-time health summary produced by one monitoring assessment cycle."""

    cycle: int
    timestamp: str
    states: dict[str, HealthState]
    distribution: dict[str, int]
    new_events: list[HealthTransitionEvent]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_finite(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def classify_service_health(
    service: CloudService,
    sla_config: SLAConfig,
    baseline_service: CloudService | None = None,
) -> tuple[HealthState, str]:
    """Classify a service into HEALTHY, DEGRADED, CRITICAL, or DOWN."""
    if not is_service_operational(service.operational_status):
        return HealthState.DOWN, f"Operational status is '{service.operational_status}'."

    if not all(
        _is_finite(v) for v in (service.latency, service.cost, service.availability, service.reliability)
    ):
        return HealthState.DOWN, "Non-finite or missing QoS telemetry detected."

    if (
        service.latency < 0.0
        or service.cost < 0.0
        or not (0.0 <= service.availability <= 100.0)
        or not (0.0 <= service.reliability <= 100.0)
    ):
        return HealthState.DOWN, "Out-of-domain QoS metric telemetry detected."

    sla_reasons = sla_config.check_service(service)
    if sla_reasons:
        return HealthState.CRITICAL, "; ".join(r.message for r in sla_reasons)

    # Check SLA warning proximity or significant drift from baseline
    degraded_reasons: list[str] = []
    if service.latency >= 0.80 * sla_config.max_latency_ms:
        degraded_reasons.append(
            f"Latency {service.latency:.2f} ms is within 20% of SLA max ({sla_config.max_latency_ms:.2f} ms)."
        )
    if service.availability <= sla_config.min_availability_pct + 0.25:
        degraded_reasons.append(
            f"Availability {service.availability:.3f}% is within 0.25% of SLA min ({sla_config.min_availability_pct:.3f}%)."
        )
    if service.reliability <= sla_config.min_reliability_pct + 0.25:
        degraded_reasons.append(
            f"Reliability {service.reliability:.3f}% is within 0.25% of SLA min ({sla_config.min_reliability_pct:.3f}%)."
        )

    if baseline_service is not None:
        if baseline_service.latency > 0 and service.latency >= baseline_service.latency * 1.35:
            degraded_reasons.append(
                f"Latency drifted +{(service.latency - baseline_service.latency):.2f} ms above baseline."
            )
        if service.availability <= baseline_service.availability - 0.50:
            degraded_reasons.append(
                f"Availability dropped {(baseline_service.availability - service.availability):.3f}% below baseline."
            )
        if service.reliability <= baseline_service.reliability - 0.50:
            degraded_reasons.append(
                f"Reliability dropped {(baseline_service.reliability - service.reliability):.3f}% below baseline."
            )

    if degraded_reasons:
        return HealthState.DEGRADED, " ".join(degraded_reasons)

    return HealthState.HEALTHY, "Operating within baseline and SLA margins."


class MonitoringEngine:
    """Thread-safe health monitor with cycle tracking, periodic background loop, and event deduplication."""

    def __init__(
        self,
        registry: ServiceRegistry,
        sla_config: SLAConfig | None = None,
        *,
        max_history: int = 5000,
    ) -> None:
        self._registry = registry
        self._sla_config = sla_config if sla_config is not None else SLAConfig()
        self._max_history = max(1, int(max_history))
        self._lock = threading.RLock()

        self._cycle_count: int = 0
        self._last_assessed_at: str | None = None
        self._current_states: dict[str, HealthState] = {}
        self._last_emitted_transition: dict[str, tuple[HealthState, HealthState]] = {}
        self._event_history: list[HealthTransitionEvent] = []

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_snapshot: Callable[[MonitoringSnapshot], None] | None = None

        # Seed initial state map from baseline so post-init faults emit clean transitions.
        for svc in self._registry.list_services():
            baseline = self._registry.get_baseline_service(svc.service_id)
            state, _ = classify_service_health(svc, self._sla_config, baseline)
            self._current_states[svc.service_id] = state

    @property
    def cycle_count(self) -> int:
        with self._lock:
            return self._cycle_count

    @property
    def last_assessed_at(self) -> str | None:
        with self._lock:
            return self._last_assessed_at

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def set_sla_config(self, sla_config: SLAConfig) -> None:
        """Update the SLA configuration used in subsequent health assessments."""
        with self._lock:
            self._sla_config = sla_config

    def get_current_states(self) -> dict[str, HealthState]:
        """Return a snapshot copy of current per-service health states."""
        with self._lock:
            return dict(self._current_states)

    def get_service_health(self, service_id: str) -> HealthState:
        """Return the latest assessed HealthState for a service."""
        with self._lock:
            if service_id in self._current_states:
                return self._current_states[service_id]
        svc = self._registry.get_service(service_id)
        baseline = self._registry.get_baseline_service(service_id)
        state, _ = classify_service_health(svc, self._sla_config, baseline)
        return state

    def get_event_history(self) -> list[HealthTransitionEvent]:
        """Return a copy of retained deduplicated state-transition events."""
        with self._lock:
            return list(self._event_history)

    def get_health_distribution(self, category: str | None = None) -> dict[str, int]:
        """Return counts for all four HealthState values, optionally filtered by category."""
        counts = {state.value: 0 for state in HealthState}
        with self._lock:
            services = self._registry.list_services(category=category)
            for svc in services:
                state = self._current_states.get(svc.service_id)
                if state is None:
                    baseline = self._registry.get_baseline_service(svc.service_id)
                    state, _ = classify_service_health(svc, self._sla_config, baseline)
                counts[state.value] += 1
        return counts

    def assess_once(self, sla_config: SLAConfig | None = None) -> MonitoringSnapshot:
        """Run one thread-safe health assessment cycle across all services."""
        with self._lock:
            if sla_config is not None:
                self._sla_config = sla_config

            self._cycle_count += 1
            now_iso = _utc_now_iso()
            self._last_assessed_at = now_iso

            new_events: list[HealthTransitionEvent] = []
            distribution = {state.value: 0 for state in HealthState}
            services = self._registry.list_services()

            for svc in services:
                baseline = self._registry.get_baseline_service(svc.service_id)
                new_state, reason = classify_service_health(svc, self._sla_config, baseline)
                prev_state = self._current_states.get(svc.service_id, HealthState.HEALTHY)
                distribution[new_state.value] += 1

                if new_state != prev_state:
                    transition_sig = (prev_state, new_state)
                    # Deduplicate identical consecutive state-transition events for the same service.
                    if self._last_emitted_transition.get(svc.service_id) != transition_sig:
                        event = HealthTransitionEvent(
                            cycle=self._cycle_count,
                            timestamp=now_iso,
                            service_id=svc.service_id,
                            service_name=svc.name,
                            category=svc.category,
                            previous_state=prev_state,
                            current_state=new_state,
                            reason=reason,
                        )
                        new_events.append(event)
                        self._event_history.append(event)
                        self._last_emitted_transition[svc.service_id] = transition_sig
                        if len(self._event_history) > self._max_history:
                            self._event_history = self._event_history[-self._max_history :]
                else:
                    # Clear last transition signature once service stabilizes in a steady state?
                    # Wait: keeping _last_emitted_transition only blocks consecutive identical pairs,
                    # and if a service leaves and returns (e.g., HEALTHY->DOWN then DOWN->HEALTHY then HEALTHY->DOWN),
                    # the intervening DOWN->HEALTHY updates _last_emitted_transition so future HEALTHY->DOWN emits normally!
                    pass

                self._current_states[svc.service_id] = new_state

            return MonitoringSnapshot(
                cycle=self._cycle_count,
                timestamp=now_iso,
                states=dict(self._current_states),
                distribution=distribution,
                new_events=new_events,
            )

    def start(
        self,
        interval_seconds: float = 2.0,
        on_snapshot: Callable[[MonitoringSnapshot], None] | None = None,
    ) -> None:
        """Start periodic background health monitoring."""
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be positive.")
        with self._lock:
            if self.is_running:
                return
            self._on_snapshot = on_snapshot
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.is_set():
                    snap = self.assess_once()
                    cb = self._on_snapshot
                    if cb is not None:
                        cb(snap)
                    self._stop_event.wait(interval_seconds)

            self._thread = threading.Thread(target=_loop, name="MonitoringEngineLoop", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop periodic background health monitoring cleanly."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def clear_history(self) -> None:
        """Reset retained event history and transition signatures (preserving current states)."""
        with self._lock:
            self._event_history.clear()
            self._last_emitted_transition.clear()
