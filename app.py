"""Interactive Streamlit Dashboard for Dynamic Cloud Failure Detection and QoS-Aware Service Reselection."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import AnalyticsTracker
from src.explainability import ExplainabilityEngine
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import HealthState, MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import DecisionAction, RecommendationDecision, RecommendationEngine
from src.service_registry import ServiceCategory, ServiceRegistry
from src.sla_config import SLAConfig


HEALTH_COLORS: dict[str, str] = {
    HealthState.HEALTHY.value: "#2ecc71",
    HealthState.DEGRADED.value: "#f39c12",
    HealthState.CRITICAL.value: "#e67e22",
    HealthState.DOWN.value: "#e74c3c",
}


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


def build_health_distribution_chart(distribution: dict[str, int]) -> go.Figure:
    """Create a Plotly bar chart showing service health state counts."""
    states = [s.value for s in HealthState]
    counts = [distribution.get(s, 0) for s in states]
    colors = [HEALTH_COLORS[s] for s in states]
    fig = go.Figure(
        data=[
            go.Bar(
                x=states,
                y=counts,
                marker_color=colors,
                text=counts,
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Service Health Distribution",
        xaxis_title="Health State",
        yaxis_title="Service Count",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def build_metric_breakdown_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a Plotly bar chart of normalized QoS scores for the selected service."""
    metrics = ["latency", "cost", "availability", "reliability"]
    labels = ["Latency", "Cost", "Availability", "Reliability"]
    fig = go.Figure()

    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        norm_vals = [sel.normalized_scores[m] for m in metrics]
        weighted_vals = [sel.weighted_contributions[m] for m in metrics]
        fig.add_trace(
            go.Bar(
                name="Normalized Score (0-1)",
                x=labels,
                y=norm_vals,
                marker_color="#3498db",
                text=[f"{v:.3f}" for v in norm_vals],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Weighted Contribution",
                x=labels,
                y=weighted_vals,
                marker_color="#2ecc71",
                text=[f"{v:.3f}" for v in weighted_vals],
                textposition="auto",
            )
        )
    fig.update_layout(
        title="Selected Service Normalized & Weighted QoS Breakdown",
        barmode="group",
        yaxis=dict(range=[0, 1.05], title="Score"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_selected_vs_alternative_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a grouped comparison chart between Selected Service and Best Alternative."""
    metrics = ["latency", "cost", "availability", "reliability"]
    labels = ["Latency", "Cost", "Availability", "Reliability", "Total Q(s)"]
    fig = go.Figure()

    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        sel_vals = [sel.normalized_scores[m] for m in metrics] + [sel.total_score]
        fig.add_trace(
            go.Bar(
                name=f"Selected: {sel.service_id}",
                x=labels,
                y=sel_vals,
                marker_color="#1f77b4",
                text=[f"{v:.3f}" for v in sel_vals],
                textposition="auto",
            )
        )
    if decision.best_alternative_breakdown is not None:
        alt = decision.best_alternative_breakdown
        alt_vals = [alt.normalized_scores[m] for m in metrics] + [alt.total_score]
        fig.add_trace(
            go.Bar(
                name=f"Best Alt: {alt.service_id}",
                x=labels,
                y=alt_vals,
                marker_color="#95a5a6",
                text=[f"{v:.3f}" for v in alt_vals],
                textposition="auto",
            )
        )
    fig.update_layout(
        title="Selected vs. Best Alternative Comparison",
        barmode="group",
        yaxis=dict(range=[0, 1.08], title="Normalized Score"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_trend_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a dual-axis trend chart of active latency and QoS utility over cycles."""
    points = analytics.get_trend_points()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if points:
        cycles = [p.cycle for p in points]
        qos_scores = [p.active_qos_score for p in points]
        best_scores = [p.best_qos_score for p in points]
        latencies = [p.active_latency for p in points]

        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=qos_scores,
                name="Active QoS Q(s)",
                mode="lines+markers",
                line=dict(color="#2ecc71", width=2.5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=best_scores,
                name="Best Eligible Q(s)",
                mode="lines",
                line=dict(color="#3498db", dash="dot", width=2),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=latencies,
                name="Active Latency (ms)",
                mode="lines+markers",
                line=dict(color="#e67e22", width=2),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title="Latency & QoS Utility Trends Across Cycles",
        xaxis_title="Decision Cycle",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="QoS Score Q(s)", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Latency (ms)", secondary_y=True)
    return fig


def render_sidebar() -> dict[str, Any]:
    """Render sidebar controls for SLA, QoS weights, stability, monitoring, override, and faults."""
    registry: ServiceRegistry = st.session_state.registry
    simulator: FailureSimulator = st.session_state.simulator
    override_manager: OverrideManager = st.session_state.override_manager

    with st.sidebar:
        st.header("Control Plane")

        category = st.selectbox(
            "Service Category",
            options=[ServiceCategory.COMPUTE.value, ServiceCategory.STORAGE.value],
            index=0 if st.session_state.active_category == ServiceCategory.COMPUTE.value else 1,
            key="ui_category",
        )
        st.session_state.active_category = category

        st.subheader("SLA Thresholds")
        max_latency_ms = st.slider("Max Allowed Latency (ms)", min_value=10.0, max_value=300.0, value=150.0, step=5.0)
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

        st.subheader("QoS Weight Preferences")
        w_lat = st.slider("Latency Weight", min_value=0.0, max_value=1.0, value=0.30, step=0.05)
        w_cost = st.slider("Cost Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
        w_avail = st.slider("Availability Weight", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
        w_rel = st.slider("Reliability Weight", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
        weights = QoSWeights(latency=w_lat, cost=w_cost, availability=w_avail, reliability=w_rel)
        if w_lat + w_cost + w_avail + w_rel == 0.0:
            st.caption("All weights set to 0 -> falling back to equal weights (0.25 each).")
        else:
            st.caption(
                f"Normalized weights: L={weights.latency:.2f}, C={weights.cost:.2f}, "
                f"A={weights.availability:.2f}, R={weights.reliability:.2f}"
            )

        st.subheader("Hysteresis & Cooldown")
        hysteresis_threshold = st.slider(
            "Hysteresis Threshold", min_value=0.0, max_value=0.30, value=0.05, step=0.01
        )
        cooldown_cycles = st.number_input("Cooldown Cycles", min_value=0, max_value=20, value=2, step=1)

        st.subheader("Periodic Monitoring")
        monitoring_enabled = st.toggle("Enable Periodic Monitoring", value=False, key="ui_monitoring_enabled")
        monitoring_interval = st.slider("Monitoring Interval (s)", min_value=1, max_value=15, value=3, step=1)
        run_cycle_clicked = st.button("Run Monitoring Cycle", use_container_width=True)

        st.subheader("Manual Override")
        cat_services = registry.list_services(category=category)
        service_options = [s.service_id for s in cat_services]
        service_labels = {s.service_id: f"{s.service_id} — {s.name}" for s in cat_services}
        override_target = st.selectbox(
            "Override Target Service",
            options=service_options,
            format_func=lambda sid: service_labels.get(sid, sid),
            key="ui_override_target",
        )
        col_ov1, col_ov2 = st.columns(2)
        apply_override_clicked = col_ov1.button("Apply Override", use_container_width=True)
        release_override_clicked = col_ov2.button("Automatic", use_container_width=True)

        if apply_override_clicked and override_target:
            res = override_manager.request_manual_override(override_target, category, registry, sla_config)
            st.session_state.override_feedback = ("success" if res.accepted else "error", "; ".join(res.reasons))
        if release_override_clicked:
            res = override_manager.release_manual_override()
            st.session_state.override_feedback = ("info", "; ".join(res.reasons))

        st.subheader("Fault Injection Simulator")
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
    """Render KPIs, decision cards, charts, ranked tables, and audit/event logs."""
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

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        k1.metric("Active Service", f"{sel.service_id}", f"{sel.service_name}")
        k2.metric("Active QoS Score", f"{sel.total_score:.4f}", f"Action: {decision.action.value}")
    else:
        k1.metric("Active Service", "NONE", "No Eligible Service")
        k2.metric("Active QoS Score", "N/A", "SLA/Outage Block")

    k3.metric("Control Mode", override_manager.mode.value, f"Cycle #{decision.cycle}")
    k4.metric(
        "Category Health (H / D / C / X)",
        f"{health_dist['HEALTHY']} / {health_dist['DEGRADED']} / {health_dist['CRITICAL']} / {health_dist['DOWN']}",
        f"Monitor Cycles: {monitor.cycle_count}",
    )
    k5.metric(
        "Reselections / Emergency",
        f"{kpis['total_switches']} / {kpis['emergency_failovers']}",
        f"Hyst Retentions: {kpis['hysteresis_retentions']}",
    )

    # Decision Explainability Banner & Comparison Card
    st.subheader("Decision Explainability & Rationale")
    if decision.action == DecisionAction.NO_ELIGIBLE_SERVICE:
        st.error(explanation.rationale)
    elif decision.is_emergency or decision.override_revoked:
        st.warning(explanation.rationale)
    elif decision.switched:
        st.success(explanation.rationale)
    else:
        st.info(explanation.rationale)

    if explanation.comparison_rows:
        comp_df = pd.DataFrame(
            [
                {
                    "Role": r.role,
                    "Service ID": r.service_id,
                    "Name": r.service_name,
                    "Status": r.operational_status,
                    "QoS Score": round(r.total_score, 4) if r.total_score is not None else None,
                    "Latency (ms)": round(r.latency, 2) if r.latency is not None else None,
                    "Cost": round(r.cost, 4) if r.cost is not None else None,
                    "Availability (%)": round(r.availability, 3) if r.availability is not None else None,
                    "Reliability (%)": round(r.reliability, 3) if r.reliability is not None else None,
                }
                for r in explanation.comparison_rows
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Plotly Charts
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_health_distribution_chart(health_dist), use_container_width=True)
    with c2:
        st.plotly_chart(build_metric_breakdown_chart(decision), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(build_selected_vs_alternative_chart(decision), use_container_width=True)
    with c4:
        st.plotly_chart(build_trend_chart(analytics), use_container_width=True)

    # Ranked Candidates & Disqualifications
    tab_ranked, tab_disq, tab_audit, tab_events = st.tabs(
        [
            f"Ranked Candidates ({len(decision.ranked_candidates)})",
            f"Disqualified Services ({len(decision.disqualified_services)})",
            f"Decision Audit Log ({len(analytics.get_audit_records())})",
            f"Health Transitions & Faults ({len(monitor.get_event_history())})",
        ]
    )

    with tab_ranked:
        if decision.ranked_candidates:
            states = monitor.get_current_states()
            ranked_rows = []
            for rank, bd in enumerate(decision.ranked_candidates, start=1):
                ranked_rows.append(
                    {
                        "Rank": rank,
                        "Service ID": bd.service_id,
                        "Name": bd.service_name,
                        "Health": states.get(bd.service_id, HealthState.HEALTHY).value,
                        "Latency (ms)": round(bd.raw_metrics["latency"], 2),
                        "Cost": round(bd.raw_metrics["cost"], 4),
                        "Availability (%)": round(bd.raw_metrics["availability"], 3),
                        "Reliability (%)": round(bd.raw_metrics["reliability"], 3),
                        "Norm Lat": round(bd.normalized_scores["latency"], 3),
                        "Norm Cost": round(bd.normalized_scores["cost"], 3),
                        "Norm Avail": round(bd.normalized_scores["availability"], 3),
                        "Norm Rel": round(bd.normalized_scores["reliability"], 3),
                        "Total Q(s)": round(bd.total_score, 4),
                        "Selected": "ACTIVE" if bd.service_id == decision.selected_service_id else "",
                    }
                )
            st.dataframe(pd.DataFrame(ranked_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("No eligible candidates satisfy the current operational and SLA thresholds.")

    with tab_disq:
        if decision.disqualified_services:
            disq_rows = []
            for sid, rec in sorted(decision.disqualified_services.items()):
                svc = registry.get_service(sid)
                disq_rows.append(
                    {
                        "Service ID": sid,
                        "Name": rec.service_name,
                        "Status": svc.operational_status,
                        "Latency (ms)": svc.latency,
                        "Availability (%)": svc.availability,
                        "Reliability (%)": svc.reliability,
                        "Codes": ", ".join(r.code for r in rec.reasons),
                        "Rejection Reasons": rec.summary,
                    }
                )
            st.dataframe(pd.DataFrame(disq_rows), use_container_width=True, hide_index=True)
        else:
            st.success("All candidate services in this category currently satisfy SLA and operational checks.")

    with tab_audit:
        audit_records = analytics.get_audit_records()
        if audit_records:
            audit_df = pd.DataFrame(
                [
                    {
                        "Cycle": r.cycle,
                        "Category": r.category,
                        "Mode": r.mode,
                        "Action": r.action,
                        "Prior": r.prior_service_id,
                        "Selected": r.selected_service_id,
                        "Score": round(r.selected_score, 4) if r.selected_score is not None else None,
                        "Margin": round(r.score_margin, 4) if r.score_margin is not None else None,
                        "Emergency": r.is_emergency,
                        "Override Revoked": r.override_revoked,
                        "Rationale": r.rationale,
                        "Timestamp": r.timestamp,
                    }
                    for r in reversed(audit_records)
                ]
            )
            st.dataframe(audit_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Audit Log CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="qos_reselection_audit_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No audit records recorded yet.")

    with tab_events:
        col_ev1, col_ev2 = st.columns(2)
        with col_ev1:
            st.markdown("**Health State Transition History (Deduplicated)**")
            events = monitor.get_event_history()
            if events:
                ev_df = pd.DataFrame(
                    [
                        {
                            "Cycle": e.cycle,
                            "Service": e.service_id,
                            "From": e.previous_state.value,
                            "To": e.current_state.value,
                            "Reason": e.reason,
                            "Timestamp": e.timestamp,
                        }
                        for e in reversed(events)
                    ]
                )
                st.dataframe(ev_df, use_container_width=True, hide_index=True)
            else:
                st.info("No health state transitions recorded yet.")
        with col_ev2:
            st.markdown("**Simulated Fault & Restoration Log**")
            faults = simulator.fault_history
            if faults:
                f_df = pd.DataFrame(
                    [
                        {
                            "Type": f.fault_type,
                            "Service": f.service_id or "ALL",
                            "Details": f.details,
                            "Timestamp": f.timestamp,
                        }
                        for f in reversed(faults)
                    ]
                )
                st.dataframe(f_df, use_container_width=True, hide_index=True)
            else:
                st.info("No faults injected yet.")


def main() -> None:
    """Streamlit application entry point."""
    st.set_page_config(
        page_title="Dynamic Cloud Failure Detection & QoS Reselection",
        page_icon="☁️",
        layout="wide",
    )
    init_session_state()

    st.title("Dynamic Cloud Failure Detection & QoS-Aware Service Reselection")
    st.caption(
        "Deterministic constraint-first SLA filtering, immutable baseline normalization, "
        "hysteresis-stabilized reselection, and automated emergency failover."
    )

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
