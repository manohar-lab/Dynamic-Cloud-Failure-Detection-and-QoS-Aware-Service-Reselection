"""Cloud Operations Telemetry & Decision Workbench for Dynamic Cloud Failure Detection and QoS-Aware Service Reselection."""

from __future__ import annotations

from html import escape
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
from src.explainability import ExplainabilityEngine, decision_trigger_label
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import HealthState, MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import DecisionAction, RecommendationDecision, RecommendationEngine
from src.service_registry import ServiceCategory, ServiceRegistry
from src.sla_config import SLAConfig


HEALTH_COLORS: dict[str, str] = {
    HealthState.HEALTHY.value: "#10b981",
    HealthState.DEGRADED.value: "#f59e0b",
    HealthState.CRITICAL.value: "#f97316",
    HealthState.DOWN.value: "#ef4444",
}

WORKBENCH_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.wb-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
    padding-bottom: 0.75rem;
    margin-bottom: 1rem;
}
.wb-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
}
.wb-subtitle {
    font-size: 0.85rem;
    opacity: 0.78;
    margin-top: 0.2rem;
}
.wb-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.65rem;
    margin-bottom: 1rem;
}
.wb-cell {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    background: rgba(128, 128, 128, 0.06);
}
.wb-cell-label {
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.72;
    margin-bottom: 0.25rem;
}
.wb-cell-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.25;
}
.wb-cell-sub {
    font-size: 0.76rem;
    opacity: 0.8;
    margin-top: 0.2rem;
}
.wb-pill {
    display: inline-block;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-right: 0.25rem;
}
.pill-healthy { background: rgba(16, 185, 129, 0.16); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.45); }
.pill-degraded { background: rgba(245, 158, 11, 0.16); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.45); }
.pill-critical { background: rgba(249, 115, 22, 0.16); color: #f97316; border: 1px solid rgba(249, 115, 22, 0.45); }
.pill-down { background: rgba(239, 68, 68, 0.16); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.45); }
.pill-auto { background: rgba(59, 130, 246, 0.16); color: #3b82f6; border: 1px solid rgba(59, 130, 246, 0.45); }
.pill-manual { background: rgba(168, 85, 247, 0.16); color: #a855f7; border: 1px solid rgba(168, 85, 247, 0.45); }
.wb-mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
</style>
"""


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
        yaxis=dict(dtick=1, rangemode="tozero"),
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
                name="Normalized Score q_i(s)",
                x=labels,
                y=norm_vals,
                marker_color="#3b82f6",
                text=[f"{v:.4f}" for v in norm_vals],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Weighted Contribution w_i·q_i(s)",
                x=labels,
                y=weighted_vals,
                marker_color="#10b981",
                text=[f"{v:.4f}" for v in weighted_vals],
                textposition="auto",
            )
        )
    fig.update_layout(
        title="Winner Per-Metric Utility Breakdown",
        barmode="group",
        yaxis=dict(range=[0, 1.08], title="Utility (0.0000 - 1.0000)"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_selected_vs_alternative_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a grouped comparison chart between Selected Service and Best Alternative."""
    metrics = ["latency", "cost", "availability", "reliability"]
    labels = ["Latency", "Cost", "Availability", "Reliability", "Aggregate Q(s)"]
    fig = go.Figure()

    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        sel_vals = [sel.normalized_scores[m] for m in metrics] + [sel.total_score]
        fig.add_trace(
            go.Bar(
                name=f"Selected: {sel.service_id}",
                x=labels,
                y=sel_vals,
                marker_color="#10b981",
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
                marker_color="#8b5cf6",
                text=[f"{v:.3f}" for v in alt_vals],
                textposition="auto",
            )
        )
    fig.update_layout(
        title="Selected vs. Best Alternative Profile",
        barmode="group",
        yaxis=dict(range=[0, 1.1], title="Normalized Score"),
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
                name="Active Q(s)",
                mode="lines+markers",
                line=dict(color="#10b981", width=2.5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=best_scores,
                name="Best Eligible Q(s)",
                mode="lines",
                line=dict(color="#3b82f6", dash="dot", width=2),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=latencies,
                name="Active Latency (ms)",
                mode="lines+markers",
                line=dict(color="#f59e0b", width=2),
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
    """Render sidebar control rail for SLA, QoS weights, stability, monitoring, override, and faults."""
    registry: ServiceRegistry = st.session_state.registry
    simulator: FailureSimulator = st.session_state.simulator
    override_manager: OverrideManager = st.session_state.override_manager

    with st.sidebar:
        st.header("Operations Control Rail")

        category = st.selectbox(
            "Service Category",
            options=[ServiceCategory.COMPUTE.value, ServiceCategory.STORAGE.value],
            index=0 if st.session_state.active_category == ServiceCategory.COMPUTE.value else 1,
            key="ui_category",
        )
        st.session_state.active_category = category

        st.subheader("Hard SLA Thresholds")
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
            st.caption("All weights set to 0 -> equal-weight fallback (`0.25` each).")
        else:
            st.caption(
                f"Normalized: `L={weights.latency:.2f}` · `C={weights.cost:.2f}` · "
                f"`A={weights.availability:.2f}` · `R={weights.reliability:.2f}`"
            )

        st.subheader("Stability & Monitoring")
        hysteresis_threshold = st.slider(
            "Hysteresis Threshold (ΔQoS)", min_value=0.0, max_value=0.30, value=0.05, step=0.01
        )
        cooldown_cycles = st.number_input("Cooldown Steps (cycles)", min_value=0, max_value=20, value=2, step=1)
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

        st.subheader("Failure Injection Simulator")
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


def render_decision_stability_strip(
    decision: RecommendationDecision,
    explanation: Any,
    monitor: MonitoringEngine,
    override_manager: OverrideManager,
    health_dist: dict[str, int],
) -> None:
    """Render the live decision & stability telemetry strip at the top of the workbench."""
    trigger_label = decision_trigger_label(decision.action)

    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        active_html = f"{escape(sel.service_id)} · Q={sel.total_score:.4f}"
        active_sub = escape(sel.service_name)
    else:
        active_html = '<span class="wb-pill pill-down">NO ELIGIBLE SERVICE</span>'
        active_sub = "All candidates failed SLA or outage checks"

    mode_pill_cls = "pill-manual" if override_manager.mode == ControlMode.MANUAL_OVERRIDE else "pill-auto"
    mode_html = f'<span class="wb-pill {mode_pill_cls}">{escape(override_manager.mode.value)}</span>'
    if decision.override_revoked:
        mode_sub = "Auto-revoked on SLA/outage"
    elif decision.override_reason:
        mode_sub = escape(decision.override_reason[:38])
    else:
        mode_sub = f"Category: {escape(decision.category)}"

    if decision.score_improvement is not None and decision.action in (
        DecisionAction.RETAINED_HYSTERESIS,
        DecisionAction.RETAINED_COOLDOWN,
        DecisionAction.QOS_SWITCH,
    ):
        delta_txt = f"Δ{decision.score_improvement:+.4f}"
        delta_sub = f"vs. threshold {decision.hysteresis_threshold:.4f}"
    elif explanation.score_margin is not None:
        delta_txt = f"{explanation.score_margin:+.4f}"
        delta_sub = f"Lead over {escape(explanation.best_alternative_id or 'N/A')} (req {decision.hysteresis_threshold:.2f})"
    else:
        delta_txt = "N/A"
        delta_sub = f"Threshold {decision.hysteresis_threshold:.4f}"

    if decision.is_emergency:
        cd_txt = "BYPASSED"
        cd_sub = "Emergency failover overrides cooldown"
    elif decision.cooldown_remaining_cycles > 0:
        cd_txt = f"COOLING ({decision.cooldown_remaining_cycles})"
        cd_sub = f"{decision.cooldown_remaining_cycles} cycle(s) of {decision.cooldown_cycles}"
    else:
        cd_txt = "READY"
        cd_sub = f"Window: {decision.cooldown_cycles} cycle(s)"

    health_pills = (
        f'<span class="wb-pill pill-healthy">H:{health_dist["HEALTHY"]}</span>'
        f'<span class="wb-pill pill-degraded">D:{health_dist["DEGRADED"]}</span>'
        f'<span class="wb-pill pill-critical">C:{health_dist["CRITICAL"]}</span>'
        f'<span class="wb-pill pill-down">X:{health_dist["DOWN"]}</span>'
    )
    ts_short = monitor.last_assessed_at[11:19] + " UTC" if monitor.last_assessed_at else "Pending"

    st.markdown(
        f"""
        <div class="wb-strip">
            <div class="wb-cell">
                <div class="wb-cell-label">Active Service</div>
                <div class="wb-cell-value">{active_html}</div>
                <div class="wb-cell-sub">{active_sub}</div>
            </div>
            <div class="wb-cell">
                <div class="wb-cell-label">Operating Mode</div>
                <div class="wb-cell-value">{mode_html}</div>
                <div class="wb-cell-sub">{mode_sub}</div>
            </div>
            <div class="wb-cell">
                <div class="wb-cell-label">Decision Trigger</div>
                <div class="wb-cell-value">{escape(trigger_label)}</div>
                <div class="wb-cell-sub wb-mono">{escape(decision.action.value)}</div>
            </div>
            <div class="wb-cell">
                <div class="wb-cell-label">QoS Margin vs. Hysteresis</div>
                <div class="wb-cell-value">{escape(delta_txt)}</div>
                <div class="wb-cell-sub">{delta_sub}</div>
            </div>
            <div class="wb-cell">
                <div class="wb-cell-label">Cooldown Status</div>
                <div class="wb-cell-value">{escape(cd_txt)}</div>
                <div class="wb-cell-sub">{escape(cd_sub)}</div>
            </div>
            <div class="wb-cell">
                <div class="wb-cell-label">Monitoring Telemetry</div>
                <div class="wb-cell-value">Cycle #{monitor.cycle_count}</div>
                <div class="wb-cell-sub">{health_pills}<br/>{escape(ts_short)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard_body(params: dict[str, Any]) -> None:
    """Render stability strip, KPIs, explainability cards, charts, unified candidate matrix, and filterable audit logs."""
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

    render_decision_stability_strip(decision, explanation, monitor, override_manager, health_dist)

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        k1.metric("Active Service", sel.service_id, sel.service_name)
        k2.metric("Utility Score Q(s)", f"{sel.total_score:.4f}", f"Latency: {sel.raw_metrics['latency']:.1f} ms")
    else:
        k1.metric("Active Service", "NONE", "No Eligible Service")
        k2.metric("Utility Score Q(s)", "N/A", "SLA / Outage Block")

    k3.metric("Control Mode", override_manager.mode.value, f"Decision #{decision.cycle}")
    k4.metric(
        "Eligible / Total",
        f"{len(decision.ranked_candidates)} / {len(decision.ranked_candidates) + len(decision.disqualified_services)}",
        f"Disqualified: {len(decision.disqualified_services)}",
    )
    k5.metric(
        "Switches / Failovers",
        f"{kpis['total_switches']} / {kpis['emergency_failovers']}",
        f"Hyst Holds: {kpis['hysteresis_retentions']} · Revoked: {kpis['override_revocations']}",
    )

    # Decision Explainability Banner & Comparison Table
    st.subheader("Decision Explainability & Candidate Comparison")
    if decision.action == DecisionAction.NO_ELIGIBLE_SERVICE:
        st.error(explanation.rationale)
    elif decision.is_emergency or decision.override_revoked:
        st.warning(explanation.rationale)
    elif decision.switched:
        st.success(explanation.rationale)
    else:
        st.info(explanation.rationale)

    col_comp, col_bounds = st.columns([1.45, 1.0])
    with col_comp:
        st.markdown("**Prior vs. Selected vs. Best Alternative**")
        if explanation.comparison_rows:
            comp_df = pd.DataFrame(
                [
                    {
                        "Role": r.role,
                        "Service ID": r.service_id,
                        "Name": r.service_name,
                        "Status": r.operational_status,
                        "Q(s) [0-1]": f"{r.total_score:.4f}" if r.total_score is not None else "N/A",
                        "Latency (ms)": f"{r.latency:.2f}" if r.latency is not None else "N/A",
                        "Cost ($/call)": f"{r.cost:.4f}" if r.cost is not None else "N/A",
                        "Avail (%)": f"{r.availability:.3f}" if r.availability is not None else "N/A",
                        "Rel (%)": f"{r.reliability:.3f}" if r.reliability is not None else "N/A",
                    }
                    for r in explanation.comparison_rows
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        else:
            st.info("No eligible candidates to compare.")

    with col_bounds:
        st.markdown("**Immutable Baseline Bounds (`min` / `max`)**")
        bounds = registry.get_baseline_bounds(category)
        bounds_df = pd.DataFrame(
            [
                {"Metric": "Latency (ms)", "Baseline Min": bounds.latency.min_val, "Baseline Max": bounds.latency.max_val},
                {"Metric": "Cost ($/call)", "Baseline Min": bounds.cost.min_val, "Baseline Max": bounds.cost.max_val},
                {"Metric": "Availability (%)", "Baseline Min": bounds.availability.min_val, "Baseline Max": bounds.availability.max_val},
                {"Metric": "Reliability (%)", "Baseline Min": bounds.reliability.min_val, "Baseline Max": bounds.reliability.max_val},
            ]
        )
        st.dataframe(bounds_df, use_container_width=True, hide_index=True)

    # Interactive Plotly Charts
    st.subheader("Telemetry & QoS Visual Analytics")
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

    # Candidate Matrix & Audit Tabs
    tab_matrix, tab_ranked, tab_disq, tab_audit, tab_events = st.tabs(
        [
            f"Candidate Matrix ({len(decision.ranked_candidates) + len(decision.disqualified_services)})",
            f"Ranked Eligible ({len(decision.ranked_candidates)})",
            f"Disqualified ({len(decision.disqualified_services)})",
            f"Decision Audit Log ({len(analytics.get_audit_records())})",
            f"Health Transitions & Faults ({len(monitor.get_event_history())})",
        ]
    )

    with tab_matrix:
        states = monitor.get_current_states()
        matrix_rows = []
        for rank, bd in enumerate(decision.ranked_candidates, start=1):
            if bd.service_id == decision.selected_service_id:
                role = "ACTIVE WINNER"
            elif decision.best_alternative_breakdown and bd.service_id == decision.best_alternative_breakdown.service_id:
                role = "BEST ALTERNATIVE"
            else:
                role = "ELIGIBLE"
            matrix_rows.append(
                {
                    "Rank": str(rank),
                    "Role": role,
                    "Service ID": bd.service_id,
                    "Name": bd.service_name,
                    "Health": states.get(bd.service_id, HealthState.HEALTHY).value,
                    "Latency (ms)": f"{bd.raw_metrics['latency']:.2f}",
                    "Cost ($/call)": f"{bd.raw_metrics['cost']:.4f}",
                    "Avail (%)": f"{bd.raw_metrics['availability']:.3f}",
                    "Rel (%)": f"{bd.raw_metrics['reliability']:.3f}",
                    "Q(s) [0-1]": f"{bd.total_score:.4f}",
                    "Eligibility / Rationale": "Compliant & Operational",
                }
            )
        for sid, rec in sorted(decision.disqualified_services.items()):
            svc = registry.get_service(sid)
            matrix_rows.append(
                {
                    "Rank": "—",
                    "Role": "DISQUALIFIED",
                    "Service ID": sid,
                    "Name": rec.service_name,
                    "Health": states.get(sid, HealthState.DOWN).value,
                    "Latency (ms)": f"{svc.latency:.2f}",
                    "Cost ($/call)": f"{svc.cost:.4f}",
                    "Avail (%)": f"{svc.availability:.3f}",
                    "Rel (%)": f"{svc.reliability:.3f}",
                    "Q(s) [0-1]": "N/A",
                    "Eligibility / Rationale": rec.summary,
                }
            )
        st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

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
                        "Cost ($/call)": round(bd.raw_metrics["cost"], 4),
                        "Availability (%)": round(bd.raw_metrics["availability"], 3),
                        "Reliability (%)": round(bd.raw_metrics["reliability"], 3),
                        "q_lat": round(bd.normalized_scores["latency"], 4),
                        "q_cost": round(bd.normalized_scores["cost"], 4),
                        "q_avail": round(bd.normalized_scores["availability"], 4),
                        "q_rel": round(bd.normalized_scores["reliability"], 4),
                        "Total Q(s)": round(bd.total_score, 4),
                        "Status": "ACTIVE" if bd.service_id == decision.selected_service_id else "",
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
            f1, f2, f3 = st.columns([1.2, 1.2, 0.8])
            action_options = ["ALL"] + sorted({r.action for r in audit_records})
            service_options_filter = ["ALL"] + sorted(
                {r.selected_service_id for r in audit_records if r.selected_service_id}
                | {r.prior_service_id for r in audit_records if r.prior_service_id}
            )
            filter_action = f1.selectbox("Filter by Trigger / Action", options=action_options, key="audit_action_filter")
            filter_service = f2.selectbox("Filter by Service ID", options=service_options_filter, key="audit_service_filter")
            emergency_only = f3.checkbox("Emergency / Revoked Only", value=False, key="audit_emergency_filter")

            filtered_records = [
                r
                for r in reversed(audit_records)
                if (filter_action == "ALL" or r.action == filter_action)
                and (
                    filter_service == "ALL"
                    or r.selected_service_id == filter_service
                    or r.prior_service_id == filter_service
                )
                and (not emergency_only or r.is_emergency or r.override_revoked)
            ]

            audit_df = pd.DataFrame(
                [
                    {
                        "Cycle": r.cycle,
                        "Category": r.category,
                        "Mode": r.mode,
                        "Action": r.action,
                        "Prior": r.prior_service_id,
                        "Selected": r.selected_service_id,
                        "Q(s)": round(r.selected_score, 4) if r.selected_score is not None else None,
                        "Margin": round(r.score_margin, 4) if r.score_margin is not None else None,
                        "Emergency": r.is_emergency,
                        "Override Revoked": r.override_revoked,
                        "Rationale": r.rationale,
                        "Timestamp": r.timestamp,
                    }
                    for r in filtered_records
                ]
            )
            st.dataframe(audit_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Filtered Audit Log CSV",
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
        page_title="Cloud Telemetry & QoS Decision Workbench",
        page_icon="☁️",
        layout="wide",
    )
    st.markdown(WORKBENCH_CSS, unsafe_allow_html=True)
    init_session_state()

    st.markdown(
        """
        <div class="wb-header">
            <div>
                <h1 class="wb-title">Dynamic Cloud Failure Detection &amp; QoS-Aware Service Reselection</h1>
                <div class="wb-subtitle">
                    Cloud Operations Telemetry &amp; Decision Workbench · Constraint-First SLA Gate ·
                    Immutable Baseline Normalization · Hysteresis &amp; Emergency Failover
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
