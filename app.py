"""Cloud Telemetry Command Center for Dynamic Cloud Failure Detection and QoS-Aware Service Reselection."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import AnalyticsTracker
from src.explainability import ExplainabilityEngine
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import RecommendationDecision, RecommendationEngine
from src.service_registry import ServiceCategory, ServiceRegistry
from src.sla_config import SLAConfig
from src.ui.components import (
    WORKBENCH_CSS,
    render_audit_tab,
    render_benchmarks_tab,
    render_hero_and_strip,
    render_matrix_tab,
    render_overview_tab,
    render_telemetry_tab,
)

EXPERIMENTS_DIR = ROOT_DIR / "experiments"


def init_session_state() -> None:
    """Initialize core simulation engines and UI state in st.session_state."""
    if "registry" not in st.session_state:
        registry = ServiceRegistry()
        st.session_state.registry = registry
        st.session_state.simulator = FailureSimulator(registry)
        st.session_state.sla_config = SLAConfig()
        st.session_state.monitor = MonitoringEngine(registry, st.session_state.sla_config)
        st.session_state.evaluator = QoSEvaluator()
        st.session_state.engine = RecommendationEngine(
            registry,
            st.session_state.evaluator,
            hysteresis_threshold=0.05,
            cooldown_cycles=2,
        )
        st.session_state.override_manager = OverrideManager()
        st.session_state.explainer = ExplainabilityEngine()
        st.session_state.analytics = AnalyticsTracker()
        st.session_state.active_service_id = None
        st.session_state.active_category = ServiceCategory.COMPUTE.value
        st.session_state.last_decision = None
        st.session_state.last_explanation = None
        st.session_state.last_config_signature = None
        st.session_state.override_feedback = None
        st.session_state.fault_feedback = None


def execute_simulation_cycle(
    *,
    category: str,
    sla_config: SLAConfig,
    weights: QoSWeights,
    hysteresis_threshold: float,
    cooldown_cycles: int,
) -> None:
    """Run one monitoring assessment, override/QoS decision, explanation, and analytics record."""
    registry: ServiceRegistry = st.session_state.registry
    monitor: MonitoringEngine = st.session_state.monitor
    engine: RecommendationEngine = st.session_state.engine
    override_manager: OverrideManager = st.session_state.override_manager
    explainer: ExplainabilityEngine = st.session_state.explainer
    analytics: AnalyticsTracker = st.session_state.analytics

    monitor.assess_once(sla_config)

    current_active = st.session_state.active_service_id
    if current_active is not None and registry.has_service(current_active):
        if registry.get_service(current_active).category != category:
            current_active = None
            if override_manager.mode == ControlMode.MANUAL_OVERRIDE:
                override_manager.release_manual_override()
    else:
        current_active = None

    decision: RecommendationDecision = override_manager.evaluate(
        engine=engine,
        registry=registry,
        category=category,
        sla_config=sla_config,
        weights=weights,
        active_service_id=current_active,
        hysteresis_threshold=hysteresis_threshold,
        cooldown_cycles=cooldown_cycles,
    )
    explanation = explainer.explain(decision, registry=registry)
    health_dist = monitor.get_health_distribution(category=category)
    analytics.record(decision, explanation, health_dist)

    st.session_state.active_service_id = decision.selected_service_id
    st.session_state.last_decision = decision
    st.session_state.last_explanation = explanation


def render_sidebar() -> dict[str, Any]:
    """Render sidebar control rail with grouped expanders for SLA, QoS, stability, override, and faults."""
    registry: ServiceRegistry = st.session_state.registry
    simulator: FailureSimulator = st.session_state.simulator
    override_manager: OverrideManager = st.session_state.override_manager

    with st.sidebar:
        st.markdown("### Control Rail")

        with st.expander("1. Workload & SLA Policy", expanded=True):
            category = st.selectbox(
                "Service Category",
                options=[ServiceCategory.COMPUTE.value, ServiceCategory.STORAGE.value],
                index=0 if st.session_state.active_category == ServiceCategory.COMPUTE.value else 1,
                key="ui_category",
            )
            st.session_state.active_category = category

            max_latency_ms = st.slider(
                "Max Allowed Latency (ms)", min_value=10.0, max_value=300.0, value=150.0, step=5.0
            )
            min_availability_pct = st.slider(
                "Min Required Availability (%)", min_value=90.0, max_value=99.99, value=99.0, step=0.1
            )
            min_reliability_pct = st.slider(
                "Min Required Reliability (%)", min_value=90.0, max_value=99.99, value=99.0, step=0.1
            )
            sla_config = SLAConfig(
                max_latency_ms=max_latency_ms,
                min_availability_pct=min_availability_pct,
                min_reliability_pct=min_reliability_pct,
            )
            st.session_state.sla_config = sla_config

        with st.expander("2. QoS Utility Weights", expanded=True):
            w_lat = st.slider("Latency Weight", min_value=0.0, max_value=1.0, value=0.30, step=0.05)
            w_cost = st.slider("Cost Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
            w_avail = st.slider("Availability Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
            w_rel = st.slider("Reliability Weight", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
            weights = QoSWeights(latency=w_lat, cost=w_cost, availability=w_avail, reliability=w_rel)
            if w_lat + w_cost + w_avail + w_rel == 0.0:
                st.caption("All weights = 0 -> equal fallback (`0.25` each).")
            else:
                st.caption(
                    f"Normalized: `L={weights.latency:.2f}` · `C={weights.cost:.2f}` · "
                    f"`A={weights.availability:.2f}` · `R={weights.reliability:.2f}`"
                )

        with st.expander("3. Stability & Monitoring", expanded=False):
            hysteresis_threshold = st.slider(
                "Hysteresis Threshold (ΔQoS)", min_value=0.0, max_value=0.30, value=0.05, step=0.01
            )
            cooldown_cycles = st.number_input("Cooldown Steps (cycles)", min_value=0, max_value=20, value=2, step=1)
            monitoring_enabled = st.toggle("Enable Periodic Monitoring", value=False, key="ui_monitoring_enabled")
            monitoring_interval = st.slider("Monitoring Interval (s)", min_value=1, max_value=15, value=3, step=1)
            run_cycle_clicked = st.button("Run Monitoring Cycle", use_container_width=True)

        cat_services = registry.list_services(category=category)
        service_options = [s.service_id for s in cat_services]
        service_labels = {s.service_id: f"{s.service_id} — {s.name}" for s in cat_services}

        with st.expander("4. Manual Override Control", expanded=True):
            override_target = st.selectbox(
                "Override Target Service",
                options=service_options,
                format_func=lambda sid: service_labels.get(sid, sid),
                key="ui_override_target",
            )
            override_reason = st.text_input(
                "Override Reason",
                placeholder="e.g., Planned maintenance on primary node",
                key="ui_override_reason",
            )
            col_ov1, col_ov2 = st.columns(2)
            apply_override_clicked = col_ov1.button("Apply Override", use_container_width=True)
            release_override_clicked = col_ov2.button("Automatic", use_container_width=True)

            if apply_override_clicked and override_target:
                res = override_manager.request_manual_override(
                    override_target, category, registry, sla_config, reason=override_reason
                )
                st.session_state.override_feedback = ("success" if res.accepted else "error", "; ".join(res.reasons))
            if release_override_clicked:
                res = override_manager.release_manual_override()
                st.session_state.override_feedback = ("info", "; ".join(res.reasons))

        with st.expander("5. Fault Injection Console", expanded=True):
            fault_target = st.selectbox(
                "Target Service for Fault",
                options=service_options,
                format_func=lambda sid: service_labels.get(sid, sid),
                key="ui_fault_target",
            )
            f_col1, f_col2 = st.columns(2)
            spike_clicked = f_col1.button("Latency Spike (+80ms)", use_container_width=True)
            avail_clicked = f_col2.button("Drop Availability (-2%)", use_container_width=True)
            f_col3, f_col4 = st.columns(2)
            outage_clicked = f_col3.button("Trigger Outage", use_container_width=True)
            restore_clicked = f_col4.button("Restore Service", use_container_width=True)
            reset_all_clicked = st.button("Global Reset to Baseline", type="primary", use_container_width=True)

        action_triggered = (
            run_cycle_clicked
            or apply_override_clicked
            or release_override_clicked
            or spike_clicked
            or avail_clicked
            or outage_clicked
            or restore_clicked
            or reset_all_clicked
        )

        if spike_clicked and fault_target:
            _, ev = simulator.inject_latency_spike(fault_target, delta_ms=80.0)
            st.session_state.fault_feedback = ev.details
        elif avail_clicked and fault_target:
            _, ev = simulator.degrade_availability(fault_target, drop_pct=2.0)
            st.session_state.fault_feedback = ev.details
        elif outage_clicked and fault_target:
            _, ev = simulator.trigger_outage(fault_target)
            st.session_state.fault_feedback = ev.details
        elif restore_clicked and fault_target:
            _, ev = simulator.restore_service(fault_target)
            st.session_state.fault_feedback = ev.details
        elif reset_all_clicked:
            _, ev = simulator.reset_all()
            st.session_state.override_manager.release_manual_override()
            st.session_state.engine.reset_state()
            st.session_state.active_service_id = None
            st.session_state.fault_feedback = ev.details

    return {
        "category": category,
        "sla_config": sla_config,
        "weights": weights,
        "hysteresis_threshold": float(hysteresis_threshold),
        "cooldown_cycles": int(cooldown_cycles),
        "monitoring_enabled": monitoring_enabled,
        "monitoring_interval": int(monitoring_interval),
        "action_triggered": action_triggered,
    }


def render_dashboard_body(params: dict[str, Any]) -> None:
    """Render command center hero, stability strip, and tabbed operational views."""
    registry: ServiceRegistry = st.session_state.registry
    monitor: MonitoringEngine = st.session_state.monitor
    analytics: AnalyticsTracker = st.session_state.analytics
    simulator: FailureSimulator = st.session_state.simulator
    override_manager: OverrideManager = st.session_state.override_manager

    decision: RecommendationDecision = st.session_state.last_decision
    explanation = st.session_state.last_explanation
    category: str = params["category"]

    if st.session_state.override_feedback:
        level, msg = st.session_state.override_feedback
        getattr(st, level)(msg)
    if st.session_state.fault_feedback:
        st.toast(st.session_state.fault_feedback)

    health_dist = monitor.get_health_distribution(category=category)
    kpis = analytics.get_kpi_summary()

    render_hero_and_strip(decision, explanation, monitor, override_manager, health_dist)

    tab_overview, tab_telemetry, tab_matrix, tab_audit, tab_bench = st.tabs(
        [
            "Overview & Decision",
            "Telemetry & Trends",
            f"Candidates & SLA Matrix ({len(decision.ranked_candidates) + len(decision.disqualified_services)})",
            f"Audit & Events ({len(analytics.get_audit_records())})",
            "Research Benchmarks",
        ]
    )

    with tab_overview:
        render_overview_tab(decision, explanation, registry, category, kpis)
    with tab_telemetry:
        render_telemetry_tab(registry, category, decision, monitor, analytics, params["sla_config"], health_dist)
    with tab_matrix:
        render_matrix_tab(decision, registry, monitor)
    with tab_audit:
        render_audit_tab(analytics, monitor, simulator)
    with tab_bench:
        render_benchmarks_tab(EXPERIMENTS_DIR)


def main() -> None:
    """Streamlit application entry point."""
    st.set_page_config(
        page_title="Cloud Telemetry & QoS Decision Workbench",
        page_icon="☁️",
        layout="wide",
    )
    st.markdown(WORKBENCH_CSS, unsafe_allow_html=True)
    init_session_state()

    params = render_sidebar()
    config_signature = (
        params["category"],
        params["sla_config"],
        params["weights"],
        params["hysteresis_threshold"],
        params["cooldown_cycles"],
    )

    if (
        st.session_state.last_decision is None
        or params["action_triggered"]
        or st.session_state.last_config_signature != config_signature
    ):
        execute_simulation_cycle(
            category=params["category"],
            sla_config=params["sla_config"],
            weights=params["weights"],
            hysteresis_threshold=params["hysteresis_threshold"],
            cooldown_cycles=params["cooldown_cycles"],
        )
        st.session_state.last_config_signature = config_signature

    if params["monitoring_enabled"]:

        @st.fragment(run_every=params["monitoring_interval"])
        def _periodic_monitor_view() -> None:
            execute_simulation_cycle(
                category=params["category"],
                sla_config=params["sla_config"],
                weights=params["weights"],
                hysteresis_threshold=params["hysteresis_threshold"],
                cooldown_cycles=params["cooldown_cycles"],
            )
            render_dashboard_body(params)

        _periodic_monitor_view()
    else:
        render_dashboard_body(params)


if __name__ == "__main__":
    main()
