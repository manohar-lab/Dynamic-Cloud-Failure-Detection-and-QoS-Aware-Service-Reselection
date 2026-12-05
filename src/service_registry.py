"""Service registry, CloudService model, synthetic seeding, and immutable baseline bounds."""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType


class ServiceCategory(str, Enum):
    """Supported cloud service categories."""

    COMPUTE = "Compute"
    STORAGE = "Storage"


VALID_CATEGORIES: frozenset[str] = frozenset({ServiceCategory.COMPUTE.value, ServiceCategory.STORAGE.value})
OPERATIONAL_UP: str = "UP"
OPERATIONAL_DOWN: str = "DOWN"


def is_service_operational(status: object) -> bool:
    """Return True only if the status represents an operational ('UP') service."""
    if not isinstance(status, str):
        return False
    return status.strip().upper() == OPERATIONAL_UP


@dataclass
class CloudService:
    """Represents a cloud service candidate and its current runtime QoS metrics."""

    service_id: str
    name: str
    category: str
    latency: float
    cost: float
    availability: float
    reliability: float
    operational_status: str = OPERATIONAL_UP

    def clone(self) -> CloudService:
        """Return a shallow copy of this CloudService instance."""
        return replace(self)


@dataclass(frozen=True)
class MetricBounds:
    """Immutable min/max bounds for a single QoS metric."""

    min_val: float
    max_val: float

    @property
    def span(self) -> float:
        """Return the range (max_val - min_val)."""
        return self.max_val - self.min_val


@dataclass(frozen=True)
class BaselineBounds:
    """Immutable baseline reference bounds across all four QoS dimensions."""

    latency: MetricBounds
    cost: MetricBounds
    availability: MetricBounds
    reliability: MetricBounds

    def as_dict(self) -> dict[str, tuple[float, float]]:
        """Serialize bounds into plain dictionary form."""
        return {
            "latency": (self.latency.min_val, self.latency.max_val),
            "cost": (self.cost.min_val, self.cost.max_val),
            "availability": (self.availability.min_val, self.availability.max_val),
            "reliability": (self.reliability.min_val, self.reliability.max_val),
        }


def default_synthetic_services() -> list[CloudService]:
    """Build the default deterministic catalog of Compute and Storage candidates."""
    return [
        # Compute candidates
        CloudService(
            service_id="SVC-C01",
            name="NovaCompute Standard",
            category=ServiceCategory.COMPUTE.value,
            latency=42.0,
            cost=0.14,
            availability=99.92,
            reliability=99.88,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-C02",
            name="Aether Compute HighPerf",
            category=ServiceCategory.COMPUTE.value,
            latency=22.0,
            cost=0.28,
            availability=99.97,
            reliability=99.95,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-C03",
            name="Stratos EcoCompute",
            category=ServiceCategory.COMPUTE.value,
            latency=78.0,
            cost=0.07,
            availability=99.55,
            reliability=99.40,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-C04",
            name="Vortex GPU Cluster",
            category=ServiceCategory.COMPUTE.value,
            latency=18.0,
            cost=0.42,
            availability=99.95,
            reliability=99.92,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-C05",
            name="Helios Balanced VM",
            category=ServiceCategory.COMPUTE.value,
            latency=52.0,
            cost=0.12,
            availability=99.85,
            reliability=99.80,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-C06",
            name="Nimbus Edge Node",
            category=ServiceCategory.COMPUTE.value,
            latency=34.0,
            cost=0.21,
            availability=99.78,
            reliability=99.70,
            operational_status=OPERATIONAL_UP,
        ),
        # Storage candidates
        CloudService(
            service_id="SVC-S01",
            name="VaultStore Standard",
            category=ServiceCategory.STORAGE.value,
            latency=28.0,
            cost=0.05,
            availability=99.95,
            reliability=99.94,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-S02",
            name="HyperVault NVMe",
            category=ServiceCategory.STORAGE.value,
            latency=9.0,
            cost=0.18,
            availability=99.98,
            reliability=99.97,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-S03",
            name="Glacier Archive Tier",
            category=ServiceCategory.STORAGE.value,
            latency=95.0,
            cost=0.015,
            availability=99.60,
            reliability=99.85,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-S04",
            name="Chronos BlockStore",
            category=ServiceCategory.STORAGE.value,
            latency=16.0,
            cost=0.11,
            availability=99.92,
            reliability=99.90,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-S05",
            name="Aurora Object Mesh",
            category=ServiceCategory.STORAGE.value,
            latency=40.0,
            cost=0.04,
            availability=99.88,
            reliability=99.82,
            operational_status=OPERATIONAL_UP,
        ),
        CloudService(
            service_id="SVC-S06",
            name="Titan GeoReplica",
            category=ServiceCategory.STORAGE.value,
            latency=55.0,
            cost=0.09,
            availability=99.99,
            reliability=99.98,
            operational_status=OPERATIONAL_UP,
        ),
    ]


def generate_synthetic_services(count: int, seed: int = 42, category: str | None = None) -> list[CloudService]:
    """Deterministically generate `count` synthetic cloud services for benchmarking and testing."""
    if count <= 0:
        return []

    rng = random.Random(seed)
    base = default_synthetic_services()
    if category in VALID_CATEGORIES:
        base = [svc.clone() for svc in base if svc.category == category]
    else:
        base = [svc.clone() for svc in base]

    if count <= len(base):
        return base[:count]

    services: list[CloudService] = list(base)
    categories = [category] if category in VALID_CATEGORIES else [ServiceCategory.COMPUTE.value, ServiceCategory.STORAGE.value]

    for idx in range(len(base), count):
        cat = categories[idx % len(categories)]
        if cat == ServiceCategory.COMPUTE.value:
            prefix = "SVC-C"
            latency = round(rng.uniform(15.0, 95.0), 3)
            cost = round(rng.uniform(0.06, 0.45), 4)
            name = f"Synthetic Compute-{idx + 1:04d}"
        else:
            prefix = "SVC-S"
            latency = round(rng.uniform(8.0, 100.0), 3)
            cost = round(rng.uniform(0.015, 0.22), 4)
            name = f"Synthetic Storage-{idx + 1:04d}"

        availability = round(rng.uniform(99.20, 99.99), 4)
        reliability = round(rng.uniform(99.10, 99.99), 4)
        services.append(
            CloudService(
                service_id=f"{prefix}{idx + 1:04d}",
                name=name,
                category=cat,
                latency=latency,
                cost=cost,
                availability=availability,
                reliability=reliability,
                operational_status=OPERATIONAL_UP,
            )
        )
    return services


def compute_baseline_bounds(services: Iterable[CloudService]) -> BaselineBounds:
    """Compute immutable min/max bounds for a collection of services."""
    svc_list = list(services)
    if not svc_list:
        empty = MetricBounds(0.0, 0.0)
        return BaselineBounds(latency=empty, cost=empty, availability=empty, reliability=empty)

    def _finite_bounds(values: list[float]) -> MetricBounds:
        finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        if not finite:
            return MetricBounds(0.0, 0.0)
        return MetricBounds(min(finite), max(finite))

    return BaselineBounds(
        latency=_finite_bounds([s.latency for s in svc_list]),
        cost=_finite_bounds([s.cost for s in svc_list]),
        availability=_finite_bounds([s.availability for s in svc_list]),
        reliability=_finite_bounds([s.reliability for s in svc_list]),
    )


class ServiceRegistry:
    """Thread-safe registry holding active cloud services and immutable baseline reference bounds."""

    def __init__(self, services: Iterable[CloudService] | None = None) -> None:
        self._lock = threading.RLock()
        initial = default_synthetic_services() if services is None else [svc.clone() for svc in services]

        self._baseline_snapshot: dict[str, CloudService] = {}
        self._services: dict[str, CloudService] = {}

        for svc in initial:
            if svc.service_id in self._services:
                raise ValueError(f"Duplicate service_id in registry initialization: {svc.service_id}")
            self._baseline_snapshot[svc.service_id] = svc.clone()
            self._services[svc.service_id] = svc.clone()

        bounds_map: dict[str, BaselineBounds] = {"ALL": compute_baseline_bounds(self._baseline_snapshot.values())}
        for cat in sorted(VALID_CATEGORIES):
            cat_services = [s for s in self._baseline_snapshot.values() if s.category == cat]
            if cat_services:
                bounds_map[cat] = compute_baseline_bounds(cat_services)

        # Immutable mapping so external callers or fault injections cannot mutate reference bounds.
        self._baseline_bounds: Mapping[str, BaselineBounds] = MappingProxyType(bounds_map)

    @property
    def baseline_bounds(self) -> Mapping[str, BaselineBounds]:
        """Return immutable mapping of category/global baseline reference bounds."""
        return self._baseline_bounds

    def get_baseline_bounds(self, category: str | None = None) -> BaselineBounds:
        """Return immutable baseline bounds for a category, falling back to global bounds."""
        if category and category in self._baseline_bounds:
            return self._baseline_bounds[category]
        return self._baseline_bounds["ALL"]

    def get_baseline_service(self, service_id: str) -> CloudService:
        """Return a clone of the baseline snapshot for the specified service."""
        with self._lock:
            if service_id not in self._baseline_snapshot:
                raise KeyError(f"Service '{service_id}' not found in baseline registry.")
            return self._baseline_snapshot[service_id].clone()

    def get_service(self, service_id: str) -> CloudService:
        """Return a clone of the current service state."""
        with self._lock:
            if service_id not in self._services:
                raise KeyError(f"Service '{service_id}' not found in registry.")
            return self._services[service_id].clone()

    def has_service(self, service_id: str) -> bool:
        """Return True if service_id exists in the registry."""
        with self._lock:
            return service_id in self._services

    def list_services(self, category: str | None = None) -> list[CloudService]:
        """Return clones of all current services, optionally filtered by category."""
        with self._lock:
            services = [svc.clone() for svc in self._services.values()]
        if category is not None:
            services = [svc for svc in services if svc.category == category]
        return sorted(services, key=lambda s: s.service_id)

    def list_baseline_services(self, category: str | None = None) -> list[CloudService]:
        """Return clones of baseline services, optionally filtered by category."""
        with self._lock:
            services = [svc.clone() for svc in self._baseline_snapshot.values()]
        if category is not None:
            services = [svc for svc in services if svc.category == category]
        return sorted(services, key=lambda s: s.service_id)

    def update_service(
        self,
        service_id: str,
        *,
        latency: float | None = None,
        cost: float | None = None,
        availability: float | None = None,
        reliability: float | None = None,
        operational_status: str | None = None,
    ) -> CloudService:
        """Mutate runtime metrics of an existing service without altering baseline bounds."""
        with self._lock:
            if service_id not in self._services:
                raise KeyError(f"Service '{service_id}' not found in registry.")
            svc = self._services[service_id]
            if latency is not None:
                svc.latency = float(latency)
            if cost is not None:
                svc.cost = float(cost)
            if availability is not None:
                svc.availability = float(availability)
            if reliability is not None:
                svc.reliability = float(reliability)
            if operational_status is not None:
                svc.operational_status = operational_status
            return svc.clone()

    def restore_service(self, service_id: str) -> CloudService:
        """Restore a single service to its exact initial baseline state."""
        with self._lock:
            if service_id not in self._baseline_snapshot:
                raise KeyError(f"Service '{service_id}' not found in registry.")
            restored = self._baseline_snapshot[service_id].clone()
            self._services[service_id] = restored
            return restored.clone()

    def reset_all(self) -> list[CloudService]:
        """Reset all services in the registry back to their initial baseline snapshot."""
        with self._lock:
            self._services = {sid: svc.clone() for sid, svc in self._baseline_snapshot.items()}
            return self.list_services()

    def __len__(self) -> int:
        with self._lock:
            return len(self._services)
