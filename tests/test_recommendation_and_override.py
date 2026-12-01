"""Tests for RecommendationEngine, OverrideManager, ExplainabilityEngine, AnalyticsTracker, and end-to-end integration."""

from __future__ import annotations

import pytest

from src.analytics import AnalyticsTracker
from src.explainability import ExplainabilityEngine
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import DecisionAction, RecommendationEngine
from src.service_registry import CloudService, ServiceCategory, ServiceRegistry
from src.sla_config import SLAConfig


def test_deterministic_ranking_tie_breaking() -> None:
    # Two services with identical QoS score; tie-breaker favors lower latency, then service_id
    s1 = CloudService("SVC-B", "Service B", "Compute", latency=30.0, cost=0.10, availability=99.9, reliability=99.9)
    s2 = CloudService("SVC-A", "Service A", "Compute", latency=30.0, cost=0.10, availability=99.9, reliability=99.9)
    registry = ServiceRegistry([s1, s2])
    engine = RecommendationEngine(registry, QoSEvaluator(QoSWeights.equal()))

    decision = engine.recommend("Compute", SLAConfig())
    assert decision.selected_service_id == "SVC-A"
    assert [b.service_id for b in decision.ranked_candidates] == ["SVC-A", "SVC-B"]


def test_hysteresis_cooldown_and_emergency_bypass() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    weights = QoSWeights(latency=0.30, cost=0.25, availability=0.25, reliability=0.20)
    engine = RecommendationEngine(
        registry,
        QoSEvaluator(weights),
        hysteresis_threshold=0.05,
        cooldown_cycles=2,
    )
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)

    # Initial selection -> SVC-C02
    d1 = engine.recommend("Compute", sla, weights=weights, active_service_id=None)
    assert d1.action == DecisionAction.INITIAL_SELECTION
    assert d1.selected_service_id == "SVC-C02"

    # Slight latency degradation on SVC-C02 (+15 ms) -> still ahead or below 0.05 hysteresis margin -> retained
    simulator.inject_latency_spike("SVC-C02", delta_ms=18.0)
    d2 = engine.recommend("Compute", sla, weights=weights, active_service_id=d1.selected_service_id)
    assert d2.selected_service_id == "SVC-C02"
    assert d2.action in (DecisionAction.RETAINED_BEST, DecisionAction.RETAINED_HYSTERESIS)

    # Larger degradation (+35 ms) passes hysteresis > 0.05, BUT cycle 3 is within cooldown (3 - 1 = 2 <= 2)
    simulator.restore_service("SVC-C02")
    simulator.inject_latency_spike("SVC-C02", delta_ms=35.0)
    d3 = engine.recommend("Compute", sla, weights=weights, active_service_id="SVC-C02")
    assert d3.action == DecisionAction.RETAINED_COOLDOWN
    assert d3.selected_service_id == "SVC-C02"

    # Cycle 4 is outside cooldown (4 - 1 = 3 > 2) -> normal QoS switch occurs
    d4 = engine.recommend("Compute", sla, weights=weights, active_service_id=d3.selected_service_id)
    assert d4.action == DecisionAction.QOS_SWITCH
    assert d4.selected_service_id == "SVC-C01"

    # Now trigger immediate outage on active SVC-C01 RIGHT AFTER switch (cooldown active!)
    # Emergency reselection MUST bypass both cooldown and hysteresis immediately!
    simulator.restore_service("SVC-C02")
    simulator.trigger_outage("SVC-C01")
    d5 = engine.recommend("Compute", sla, weights=weights, active_service_id="SVC-C01")
    assert d5.action == DecisionAction.EMERGENCY_RESELECTION
    assert d5.is_emergency is True
    assert d5.hysteresis_bypassed is True
    assert d5.cooldown_bypassed is True
    assert d5.selected_service_id == "SVC-C02"


def test_no_eligible_service_explicit_state_no_unsafe_fallback() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    engine = RecommendationEngine(registry)
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)

    # Take down or violate SLA for all Compute services
    for svc in registry.list_services(category="Compute"):
        simulator.trigger_outage(svc.service_id)

    decision = engine.recommend("Compute", sla, active_service_id="SVC-C02")
    assert decision.action == DecisionAction.NO_ELIGIBLE_SERVICE
    assert decision.selected_service_id is None
    assert decision.selected_breakdown is None
    assert decision.ranked_candidates == []
    assert decision.no_eligible_reason is not None


def test_manual_override_validation_pinning_and_auto_revocation() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    engine = RecommendationEngine(registry, hysteresis_threshold=0.05, cooldown_cycles=5)
    override_mgr = OverrideManager()
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)

    # Reject non-existent service
    res_missing = override_mgr.request_manual_override("SVC-DOES-NOT-EXIST", "Compute", registry, sla)
    assert not res_missing.accepted
    assert override_mgr.mode == ControlMode.AUTOMATIC

    # Reject wrong-category service
    res_wrong_cat = override_mgr.request_manual_override("SVC-S01", "Compute", registry, sla)
    assert not res_wrong_cat.accepted
    assert override_mgr.mode == ControlMode.AUTOMATIC

    # Reject DOWN or SLA-violating service
    simulator.trigger_outage("SVC-C05")
    res_down = override_mgr.request_manual_override("SVC-C05", "Compute", registry, sla)
    assert not res_down.accepted
    simulator.restore_service("SVC-C05")

    # Accept valid Compute service SVC-C05
    res_ok = override_mgr.request_manual_override("SVC-C05", "Compute", registry, sla)
    assert res_ok.accepted
    assert override_mgr.mode == ControlMode.MANUAL_OVERRIDE

    d_manual = override_mgr.evaluate(engine, registry, "Compute", sla, active_service_id="SVC-C02")
    assert d_manual.action == DecisionAction.MANUAL_OVERRIDE_ACTIVE
    assert d_manual.selected_service_id == "SVC-C05"
    assert d_manual.mode == ControlMode.MANUAL_OVERRIDE.value

    # Violate SLA on pinned SVC-C05 -> automatic override revocation + immediate emergency failover
    simulator.inject_latency_spike("SVC-C05", target_latency_ms=220.0)
    d_revoked = override_mgr.evaluate(engine, registry, "Compute", sla, active_service_id="SVC-C05")
    assert d_revoked.override_revoked is True
    assert d_revoked.action == DecisionAction.OVERRIDE_REVOKED_FAILOVER
    assert d_revoked.is_emergency is True
    assert d_revoked.selected_service_id is not None
    assert d_revoked.selected_service_id != "SVC-C05"
    assert override_mgr.mode == ControlMode.AUTOMATIC
    assert override_mgr.manual_service_id is None


def test_explainability_and_analytics_end_to_end() -> None:
    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    sla = SLAConfig()
    monitor = MonitoringEngine(registry, sla)
    engine = RecommendationEngine(registry)
    override_mgr = OverrideManager()
    explainer = ExplainabilityEngine()
    analytics = AnalyticsTracker()

    # Cycle 1: Initial selection
    monitor.assess_once(sla)
    d1 = override_mgr.evaluate(engine, registry, ServiceCategory.COMPUTE.value, sla, active_service_id=None)
    e1 = explainer.explain(d1, registry=registry)
    analytics.record(d1, e1, monitor.get_health_distribution(ServiceCategory.COMPUTE.value))

    assert e1.selected_service_id == "SVC-C02"
    assert e1.score_margin is not None and e1.score_margin > 0.0
    assert set(e1.per_metric_normalized.keys()) == {"latency", "cost", "availability", "reliability"}

    # Cycle 2: Outage on SVC-C02 -> Emergency failover to SVC-C01
    simulator.trigger_outage("SVC-C02")
    monitor.assess_once(sla)
    d2 = override_mgr.evaluate(engine, registry, ServiceCategory.COMPUTE.value, sla, active_service_id=d1.selected_service_id)
    e2 = explainer.explain(d2, registry=registry)
    analytics.record(d2, e2, monitor.get_health_distribution(ServiceCategory.COMPUTE.value))

    assert d2.action == DecisionAction.EMERGENCY_RESELECTION
    assert e2.selected_service_id == "SVC-C01"
    assert "SVC-C02" in e2.rejection_summaries
    assert any(r.role == "Prior Service" and r.service_id == "SVC-C02" for r in e2.comparison_rows)

    kpis = analytics.get_kpi_summary()
    assert kpis["total_cycles"] == 2
    assert kpis["emergency_failovers"] == 1
    assert len(analytics.get_trend_points()) == 2
