"""Controlled in-memory fault injection and restoration simulator."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import UTC, datetime

from src.service_registry import (
    OPERATIONAL_DOWN,
    OPERATIONAL_UP,
    CloudService,
    ServiceRegistry,
)


@dataclass(frozen=True)
class FaultEvent:
    """Immutable audit record of an injected fault, restoration, or global reset."""

    timestamp: str
    fault_type: str
    service_id: str | None
    details: str


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class FailureSimulator:
    """Injects controlled in-memory faults into a ServiceRegistry without altering baseline bounds."""

    def __init__(self, registry: ServiceRegistry) -> None:
        self._registry = registry
        self._lock = threading.RLock()
        self._fault_history: list[FaultEvent] = []

    @property
    def fault_history(self) -> list[FaultEvent]:
        """Return a copy of the recorded fault events."""
        with self._lock:
            return list(self._fault_history)

    def _record(self, fault_type: str, service_id: str | None, details: str) -> FaultEvent:
        event = FaultEvent(
            timestamp=_utc_now_iso(),
            fault_type=fault_type,
            service_id=service_id,
            details=details,
        )
        self._fault_history.append(event)
        return event

    def inject_latency_spike(
        self,
        service_id: str,
        *,
        delta_ms: float | None = 80.0,
        multiplier: float | None = None,
        target_latency_ms: float | None = None,
    ) -> tuple[CloudService, FaultEvent]:
        """Increase a service's latency via target, multiplier, or additive delta."""
        with self._lock:
            svc = self._registry.get_service(service_id)
            old_latency = svc.latency
            if target_latency_ms is not None:
                if not math.isfinite(float(target_latency_ms)) or float(target_latency_ms) < 0.0:
                    raise ValueError(f"target_latency_ms must be non-negative finite, got {target_latency_ms!r}.")
                new_latency = float(target_latency_ms)
            elif multiplier is not None:
                if not math.isfinite(float(multiplier)) or float(multiplier) < 1.0:
                    raise ValueError(f"multiplier must be finite and >= 1.0, got {multiplier!r}.")
                new_latency = old_latency * float(multiplier)
            else:
                inc = 80.0 if delta_ms is None else float(delta_ms)
                if not math.isfinite(inc) or inc < 0.0:
                    raise ValueError(f"delta_ms must be non-negative finite, got {delta_ms!r}.")
                new_latency = old_latency + inc

            updated = self._registry.update_service(service_id, latency=round(new_latency, 4))
            event = self._record(
                "LATENCY_SPIKE",
                service_id,
                f"Latency increased from {old_latency:.2f} ms to {updated.latency:.2f} ms.",
            )
            return updated, event

    def degrade_availability(
        self,
        service_id: str,
        *,
        drop_pct: float | None = 2.0,
        target_availability_pct: float | None = None,
    ) -> tuple[CloudService, FaultEvent]:
        """Reduce a service's availability percentage (clamped to [0.0, 100.0])."""
        with self._lock:
            svc = self._registry.get_service(service_id)
            old_avail = svc.availability
            if target_availability_pct is not None:
                val = float(target_availability_pct)
                if not math.isfinite(val):
                    raise ValueError(f"target_availability_pct must be finite, got {target_availability_pct!r}.")
                new_avail = max(0.0, min(100.0, val))
            else:
                drop = 2.0 if drop_pct is None else float(drop_pct)
                if not math.isfinite(drop) or drop < 0.0:
                    raise ValueError(f"drop_pct must be non-negative finite, got {drop_pct!r}.")
                new_avail = max(0.0, old_avail - drop)

            updated = self._registry.update_service(service_id, availability=round(new_avail, 4))
            event = self._record(
                "AVAILABILITY_DEGRADATION",
                service_id,
                f"Availability reduced from {old_avail:.3f}% to {updated.availability:.3f}%.",
            )
            return updated, event

    def degrade_reliability(
        self,
        service_id: str,
        *,
        drop_pct: float | None = 2.0,
        target_reliability_pct: float | None = None,
    ) -> tuple[CloudService, FaultEvent]:
        """Reduce a service's reliability percentage (clamped to [0.0, 100.0])."""
        with self._lock:
            svc = self._registry.get_service(service_id)
            old_rel = svc.reliability
            if target_reliability_pct is not None:
                val = float(target_reliability_pct)
                if not math.isfinite(val):
                    raise ValueError(f"target_reliability_pct must be finite, got {target_reliability_pct!r}.")
                new_rel = max(0.0, min(100.0, val))
            else:
                drop = 2.0 if drop_pct is None else float(drop_pct)
                if not math.isfinite(drop) or drop < 0.0:
                    raise ValueError(f"drop_pct must be non-negative finite, got {drop_pct!r}.")
                new_rel = max(0.0, old_rel - drop)

            updated = self._registry.update_service(service_id, reliability=round(new_rel, 4))
            event = self._record(
                "RELIABILITY_DEGRADATION",
                service_id,
                f"Reliability reduced from {old_rel:.3f}% to {updated.reliability:.3f}%.",
            )
            return updated, event

    def trigger_outage(self, service_id: str) -> tuple[CloudService, FaultEvent]:
        """Simulate a complete service outage by setting operational_status to 'DOWN'."""
        with self._lock:
            svc = self._registry.get_service(service_id)
            updated = self._registry.update_service(service_id, operational_status=OPERATIONAL_DOWN)
            event = self._record(
                "SERVICE_OUTAGE",
                service_id,
                f"Service '{svc.name}' ({service_id}) transitioned to complete outage (DOWN).",
            )
            return updated, event

    def restore_service(self, service_id: str) -> tuple[CloudService, FaultEvent]:
        """Restore a single service to operational 'UP' status and its baseline metrics."""
        with self._lock:
            restored = self._registry.restore_service(service_id)
            if restored.operational_status != OPERATIONAL_UP:
                restored = self._registry.update_service(service_id, operational_status=OPERATIONAL_UP)
            event = self._record(
                "SERVICE_RESTORATION",
                service_id,
                f"Service '{restored.name}' ({service_id}) restored to baseline operational state.",
            )
            return restored, event

    def reset_all(self) -> tuple[list[CloudService], FaultEvent]:
        """Reset all services in the registry back to baseline."""
        with self._lock:
            restored_list = self._registry.reset_all()
            event = self._record(
                "GLOBAL_RESET",
                None,
                f"All {len(restored_list)} service(s) reset to baseline snapshot.",
            )
            return restored_list, event
