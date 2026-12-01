"""Integration, boundary, invalid-input, and experiment reproducibility tests."""

from __future__ import annotations

import math

import pandas as pd

from experiments.run_research_experiments import (
    run_baseline_comparison,
    run_hysteresis_flapping_experiment,
    run_latency_degradation_experiment,
    run_scalability_experiment,
)
from src.analytics import AnalyticsTracker
from src.explainability import ExplainabilityEngine
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import HealthState, MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import DecisionAction, RecommendationEngine
from src.service_registry import CloudService, ServiceCategory, ServiceRegistry
from src.sla_config import SLAConfig


def test_boundary_invalid_nan_inf_and_empty_sets() -> None:
    # Empty registry
    empty_registry = ServiceRegistry(services=[])
    sla = SLAConfig()
    engine_empty = RecommendationEngine(empty_registry, QoSEvaluator())
    d_empty = engine_empty.recommend("Compute", sla)
    assert d_empty.action == DecisionAction.NO_ELIGIBLE_SERVICE
    assert d_empty.selected_service_id is None
    assert d_empty.no_eligible_reason is not None

    # NaN / inf / negative / out-of-range telemetry must be safely disqualified
    corrupt_services = [
        CloudService("NAN_LAT", "NaN Lat", "Compute", math.nan, 0.1, 99.9, 99.9, "UP"),
        CloudService("INF_COST", "Inf Cost", "Compute", 20.0, math.inf, 99.9, 99.9, "UP"),
        CloudService("NEG_LAT", "Neg Lat", "Compute", -5.0, 0.1, 99.9, 99.9, "UP"),
        CloudService("BAD_AVAIL", "Over 100", "Compute", 20.0, 0.1, 105.0, 99.9, "UP"),
    ]
    corrupt_reg = ServiceRegistry(corrupt_services)
    monitor = MonitoringEngine(corrupt_reg, sla)
    snap = monitor.assess_once()
    for sid in ("NAN_LAT", "INF_COST", "NEG_LAT", "BAD_AVAIL"):
        assert snap.states[sid] == HealthState.DOWN

    engine_corrupt = RecommendationEngine(corrupt_reg, QoSEvaluator())
    d_corrupt = engine_corrupt.recommend("Compute", sla)
    assert d_corrupt.action == DecisionAction.NO_ELIGIBLE_SERVICE
    assert d_corrupt.selected_service_id is None
    assert len(d_corrupt.disqualified_services) == 4


def test_all_unavailable_and_repeated_resets() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    sla = SLAConfig()
    monitor = MonitoringEngine(registry, sla)
    engine = RecommendationEngine(registry, QoSEvaluator())

    # Take down every Compute service -> explicit no-eligible-service state (no unsafe fallback)
    for svc in registry.list_services(category=ServiceCategory.COMPUTE.value):
        simulator.trigger_outage(svc.service_id)

    monitor.assess_once()
    assert monitor.get_health_distribution("Compute")[HealthState.DOWN.value] == 6

    d_none = engine.recommend("Compute", sla, active_service_id="SVC-C02")
    assert d_none.action == DecisionAction.NO_ELIGIBLE_SERVICE
    assert d_none.selected_service_id is None
    assert len(d_none.ranked_candidates) == 0

    # Repeated resets remain idempotent and restore baseline cleanly
    for _ in range(3):
        simulator.reset_all()
        monitor.assess_once()

    d_recovered = engine.recommend("Compute", sla, active_service_id=None)
    assert d_recovered.selected_service_id == "SVC-C02"
    assert len(d_recovered.disqualified_services) == 0


def test_deterministic_tie_breaking() -> None:
    # Exact identical metrics across two services -> lexicographical service_id tie-break
    tied_services = [
        CloudService("SVC-Z", "Zeta", "Storage", 20.0, 0.05, 99.95, 99.95, "UP"),
        CloudService("SVC-A", "Alpha", "Storage", 20.0, 0.05, 99.95, 99.95, "UP"),
    ]
    registry = ServiceRegistry(tied_services)
    engine = RecommendationEngine(registry, QoSEvaluator())
    decision = engine.recommend("Storage", SLAConfig())
    assert decision.selected_service_id == "SVC-A"
    assert [b.service_id for b in decision.ranked_candidates] == ["SVC-A", "SVC-Z"]


def test_end_to_end_lifecycle_with_override_and_recovery() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    weights = QoSWeights()
    monitor = MonitoringEngine(registry, sla)
    engine = RecommendationEngine(registry, QoSEvaluator(weights), hysteresis_threshold=0.05, cooldown_cycles=1)
    override_mgr = OverrideManager()
    explainer = ExplainabilityEngine()
    analytics = AnalyticsTracker()

    # 1. Initial automatic selection
    monitor.assess_once()
    d1 = override_mgr.evaluate(engine, registry, "Compute", sla, weights=weights, active_service_id=None)
    analytics.record(d1, explainer.explain(d1, registry), monitor.get_health_distribution("Compute"))
    active = d1.selected_service_id
    assert active == "SVC-C02"

    # 2. Activate manual override onto SVC-C01 with explicit operator reason
    res = override_mgr.request_manual_override(
        "SVC-C01", "Compute", registry, sla, reason="Scheduled canary soak test"
    )
    assert res.accepted
    d2 = override_mgr.evaluate(engine, registry, "Compute", sla, weights=weights, active_service_id=active)
    exp2 = explainer.explain(d2, registry)
    analytics.record(d2, exp2, monitor.get_health_distribution("Compute"))
    active = d2.selected_service_id
    assert active == "SVC-C01"
    assert d2.override_reason == "Scheduled canary soak test"
    assert "Scheduled canary soak test" in exp2.rationale

    # 3. Trigger outage on SVC-C01 -> override revoked & failover to SVC-C02
    simulator.trigger_outage("SVC-C01")
    monitor.assess_once()
    d3 = override_mgr.evaluate(engine, registry, "Compute", sla, weights=weights, active_service_id=active)
    analytics.record(d3, explainer.explain(d3, registry), monitor.get_health_distribution("Compute"))
    assert d3.override_revoked is True
    assert d3.action == DecisionAction.OVERRIDE_REVOKED_FAILOVER
    assert d3.selected_service_id == "SVC-C02"
    assert override_mgr.mode == ControlMode.AUTOMATIC

    # 4. Verify KPI analytics recorded the lifecycle cleanly
    kpis = analytics.get_kpi_summary()
    assert kpis["total_cycles"] == 3
    assert kpis["override_revocations"] == 1
    assert kpis["emergency_failovers"] == 1


def test_research_experiments_export_valid_csvs(tmp_path) -> None:
    df1 = run_baseline_comparison(tmp_path)
    df2 = run_hysteresis_flapping_experiment(tmp_path)
    df3 = run_latency_degradation_experiment(tmp_path)
    df4 = run_scalability_experiment(tmp_path)

    for fname in (
        "baseline_comparison.csv",
        "hysteresis_flapping_results.csv",
        "latency_degradation_results.csv",
        "scalability_results.csv",
    ):
        fpath = tmp_path / fname
        assert fpath.exists()
        loaded = pd.read_csv(fpath)
        assert not loaded.empty

    assert len(df1) == 5
    assert len(df2) == 12
    assert len(df3) == 21
    assert list(df4["registry_size"]) == [10, 25, 50, 100, 250, 500, 1000]
