"""Unit and boundary tests for ServiceRegistry, QoSEvaluator, SLAConfig, FailureSimulator, and MonitoringEngine."""

from __future__ import annotations

import math
import threading
import time

import pytest

from src.failure_simulator import FailureSimulator
from src.monitoring_engine import HealthState, MonitoringEngine
from src.qos_evaluator import (
    QoSEvaluator,
    QoSWeights,
    normalize_benefit_metric,
    normalize_cost_metric,
)
from src.service_registry import (
    CloudService,
    MetricBounds,
    ServiceCategory,
    ServiceRegistry,
    generate_synthetic_services,
)
from src.sla_config import SLAConfig


def test_registry_seeds_required_candidates_and_immutable_bounds() -> None:
    registry = ServiceRegistry()
    c01 = registry.get_service("SVC-C01")
    c02 = registry.get_service("SVC-C02")
    assert c01.name == "NovaCompute Standard"
    assert c02.name == "Aether Compute HighPerf"
    assert c01.category == ServiceCategory.COMPUTE.value
    assert c02.category == ServiceCategory.COMPUTE.value

    bounds_before = registry.get_baseline_bounds(ServiceCategory.COMPUTE.value)

    # Attempting to mutate baseline bounds mapping or dataclass must fail
    with pytest.raises(TypeError):
        registry.baseline_bounds["Compute"] = bounds_before  # type: ignore[index]
    with pytest.raises(Exception):
        bounds_before.latency = MetricBounds(0.0, 1.0)  # type: ignore[misc]

    # Inject extreme latency spike and availability drop; baseline bounds must remain unchanged
    simulator = FailureSimulator(registry)
    simulator.inject_latency_spike("SVC-C02", target_latency_ms=950.0)
    simulator.degrade_availability("SVC-C01", target_availability_pct=50.0)

    bounds_after = registry.get_baseline_bounds(ServiceCategory.COMPUTE.value)
    assert bounds_after == bounds_before


def test_failure_simulator_faults_and_repeated_resets() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    base_c01 = registry.get_baseline_service("SVC-C01")

    updated, _ = simulator.inject_latency_spike("SVC-C01", delta_ms=50.0)
    assert updated.latency == pytest.approx(base_c01.latency + 50.0)

    updated, _ = simulator.degrade_availability("SVC-C01", drop_pct=3.5)
    assert updated.availability == pytest.approx(base_c01.availability - 3.5)

    updated, _ = simulator.trigger_outage("SVC-C01")
    assert updated.operational_status == "DOWN"

    restored, _ = simulator.restore_service("SVC-C01")
    assert restored == base_c01

    # Repeated global resets remain idempotent and exact
    simulator.trigger_outage("SVC-C02")
    for _ in range(3):
        services, _ = simulator.reset_all()
        assert len(services) == len(registry)
        assert registry.get_service("SVC-C02") == registry.get_baseline_service("SVC-C02")


def test_qos_normalization_weights_and_utility() -> None:
    bounds = MetricBounds(10.0, 50.0)
    assert normalize_cost_metric(10.0, bounds) == pytest.approx(1.0)
    assert normalize_cost_metric(50.0, bounds) == pytest.approx(0.0)
    assert normalize_cost_metric(30.0, bounds) == pytest.approx(0.5)
    assert normalize_cost_metric(120.0, bounds) == pytest.approx(0.0)  # Clamped

    assert normalize_benefit_metric(50.0, bounds) == pytest.approx(1.0)
    assert normalize_benefit_metric(10.0, bounds) == pytest.approx(0.0)
    assert normalize_benefit_metric(30.0, bounds) == pytest.approx(0.5)
    assert normalize_benefit_metric(5.0, bounds) == pytest.approx(0.0)  # Clamped

    # Zero-span edge case
    assert normalize_cost_metric(10.0, MetricBounds(10.0, 10.0)) == pytest.approx(1.0)
    assert normalize_benefit_metric(10.0, MetricBounds(10.0, 10.0)) == pytest.approx(1.0)

    # All-zero weights fallback to equal (0.25 each)
    zero_fallback = QoSWeights(0.0, 0.0, 0.0, 0.0)
    assert zero_fallback.as_dict() == {
        "latency": 0.25,
        "cost": 0.25,
        "availability": 0.25,
        "reliability": 0.25,
    }
    assert zero_fallback.total == pytest.approx(1.0)

    # Proportional normalization for arbitrary positive weights
    scaled = QoSWeights(2.0, 1.0, 1.0, 0.0)
    assert scaled.latency == pytest.approx(0.5)
    assert scaled.cost == pytest.approx(0.25)
    assert scaled.availability == pytest.approx(0.25)
    assert scaled.reliability == pytest.approx(0.0)
    assert scaled.total == pytest.approx(1.0)

    with pytest.raises(ValueError):
        QoSWeights(-0.1, 0.5, 0.3, 0.3)
    with pytest.raises(ValueError):
        QoSWeights(math.nan, 0.5, 0.3, 0.2)
    with pytest.raises(ValueError):
        QoSWeights(math.inf, 0.5, 0.3, 0.2)


def test_qos_evaluator_exact_formula() -> None:
    svc_a = CloudService("A", "Svc A", "Compute", latency=20.0, cost=0.10, availability=99.9, reliability=99.8)
    svc_b = CloudService("B", "Svc B", "Compute", latency=60.0, cost=0.30, availability=99.1, reliability=99.0)
    registry = ServiceRegistry([svc_a, svc_b])
    bounds = registry.get_baseline_bounds("Compute")
    weights = QoSWeights(0.4, 0.3, 0.2, 0.1)
    evaluator = QoSEvaluator(weights)

    bd_a = evaluator.evaluate_service(svc_a, bounds)
    bd_b = evaluator.evaluate_service(svc_b, bounds)
    assert bd_a.total_score == pytest.approx(1.0)
    assert bd_b.total_score == pytest.approx(0.0)


def test_sla_config_handles_nan_inf_empty_and_all_unavailable() -> None:
    sla = SLAConfig(max_latency_ms=100.0, min_availability_pct=99.0, min_reliability_pct=99.0)

    # Empty candidate list -> explicit no-eligible state
    empty_report = sla.filter_candidates([])
    assert not empty_report.has_eligible
    assert empty_report.eligible_services == []
    assert empty_report.no_eligible_reason is not None

    # NaN, inf, -inf, negative latency, out-of-range availability, and DOWN status
    bad_services = [
        CloudService("BAD-NAN", "NaN Lat", "Compute", math.nan, 0.1, 99.9, 99.9, "UP"),
        CloudService("BAD-INF", "Inf Cost", "Compute", 20.0, math.inf, 99.9, 99.9, "UP"),
        CloudService("BAD-NINF", "-Inf Avail", "Compute", 20.0, 0.1, -math.inf, 99.9, "UP"),
        CloudService("BAD-NEG", "Neg Lat", "Compute", -5.0, 0.1, 99.9, 99.9, "UP"),
        CloudService("BAD-DOWN", "Outage", "Compute", 20.0, 0.1, 99.9, 99.9, "DOWN"),
        CloudService("BAD-SLA", "Slow", "Compute", 150.0, 0.1, 98.0, 98.5, "UP"),
    ]
    report = sla.filter_candidates(bad_services)
    assert not report.has_eligible
    assert len(report.disqualified_services) == len(bad_services)
    assert report.no_eligible_reason is not None

    assert any(r.code == "INVALID_METRIC" for r in report.disqualified_services["BAD-NAN"].reasons)
    assert any(r.code == "INVALID_METRIC" for r in report.disqualified_services["BAD-INF"].reasons)
    assert any(r.code == "OPERATIONAL_DOWN" for r in report.disqualified_services["BAD-DOWN"].reasons)
    bad_sla_codes = {r.code for r in report.disqualified_services["BAD-SLA"].reasons}
    assert bad_sla_codes == {
        "SLA_LATENCY_EXCEEDED",
        "SLA_AVAILABILITY_BELOW_MIN",
        "SLA_RELIABILITY_BELOW_MIN",
    }


def test_monitoring_engine_four_states_deduplication_and_thread_safety() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    monitor = MonitoringEngine(registry, sla)

    # Cycle 1: baseline -> all HEALTHY, 0 transition events
    snap1 = monitor.assess_once()
    assert snap1.cycle == 1
    assert snap1.last_assessed_at if hasattr(snap1, "last_assessed_at") else monitor.last_assessed_at is not None
    assert all(state == HealthState.HEALTHY for state in snap1.states.values())
    assert len(monitor.get_event_history()) == 0

    # Moderate fault -> DEGRADED (within SLA, near/drifted)
    simulator.inject_latency_spike("SVC-C02", target_latency_ms=125.0)
    snap2 = monitor.assess_once()
    assert snap2.states["SVC-C02"] == HealthState.DEGRADED
    assert len(snap2.new_events) == 1

    # Repeated identical state -> deduplicated (no duplicate transition event)
    snap3 = monitor.assess_once()
    assert snap3.states["SVC-C02"] == HealthState.DEGRADED
    assert len(snap3.new_events) == 0

    # Severe SLA violation -> CRITICAL
    simulator.inject_latency_spike("SVC-C02", target_latency_ms=175.0)
    snap4 = monitor.assess_once()
    assert snap4.states["SVC-C02"] == HealthState.CRITICAL
    assert len(snap4.new_events) == 1

    # Complete outage -> DOWN
    simulator.trigger_outage("SVC-C02")
    snap5 = monitor.assess_once()
    assert snap5.states["SVC-C02"] == HealthState.DOWN
    assert len(snap5.new_events) == 1

    # Repeated cycle while DOWN -> deduplicated
    snap6 = monitor.assess_once()
    assert len(snap6.new_events) == 0

    # Restore -> HEALTHY emits transition, and subsequent outage can emit again
    simulator.restore_service("SVC-C02")
    snap7 = monitor.assess_once()
    assert snap7.states["SVC-C02"] == HealthState.HEALTHY
    assert len(snap7.new_events) == 1

    # Thread-safe periodic background loop start/stop
    monitor.start(interval_seconds=0.05)
    assert monitor.is_running
    time.sleep(0.16)
    monitor.stop(timeout=2.0)
    assert not monitor.is_running
    assert monitor.cycle_count > snap7.cycle

    # Concurrent calls from multiple threads should not raise
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            for _ in range(10):
                monitor.assess_once()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_generate_synthetic_services_is_deterministic() -> None:
    s1 = generate_synthetic_services(50, seed=42)
    s2 = generate_synthetic_services(50, seed=42)
    assert s1 == s2
    assert len(s1) == 50
    assert len({s.service_id for s in s1}) == 50
