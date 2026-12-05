"""Reusable Streamlit UI components and tab renderers for the Cloud Telemetry Command Center."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.analytics import AnalyticsTracker
from src.explainability import DecisionExplanation, decision_trigger_label
from src.failure_simulator import FailureSimulator
from src.monitoring_engine import HealthState, MonitoringEngine
from src.override_manager import ControlMode, OverrideManager
from src.recommendation_engine import DecisionAction, RecommendationDecision
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig
from src.ui.charts import (
    apply_dark_plotly_layout,
    build_action_distribution_chart,
    build_availability_reliability_chart,
    build_candidate_ranking_chart,
    build_health_distribution_chart,
    build_health_history_chart,
    build_metric_breakdown_chart,
    build_pareto_scatter_chart,
    build_qos_heatmap_chart,
    build_selected_vs_alternative_chart,
    build_sla_headroom_chart,
    build_trend_chart,
)

WORKBENCH_CSS = """
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}
.cc-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(56, 189, 248, 0.25);
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(17, 24, 39, 0.85) 100%);
    margin-bottom: 1rem;
}
.cc-title {
    font-size: 1.48rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 0;
}
.cc-subtitle {
    font-size: 0.84rem;
    color: #94a3b8;
    margin-top: 0.25rem;
}
.cc-hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.cc-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.badge-ok { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
.badge-warn { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
.badge-crit { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); }
.badge-info { background: rgba(56, 189, 248, 0.16); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.45); }
.badge-manual { background: rgba(168, 85, 247, 0.18); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.5); }

.cc-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.7rem;
    margin-bottom: 1.1rem;
}
.cc-card {
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(15, 23, 42, 0.75) 100%);
}
.cc-card-label {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94a3b8;
    margin-bottom: 0.3rem;
}
.cc-card-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
}
.cc-card-sub {
    font-size: 0.76rem;
    color: #cbd5e1;
    opacity: 0.85;
    margin-top: 0.25rem;
}
.cc-pill {
    display: inline-block;
    padding: 0.12rem 0.48rem;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.71rem;
    font-weight: 700;
    margin-right: 0.22rem;
}
.pill-healthy { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
.pill-degraded { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
.pill-critical { background: rgba(249, 115, 22, 0.16); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.45); }
.pill-down { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }
.pill-auto { background: rgba(56, 189, 248, 0.16); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.45); }
.pill-manual { background: rgba(168, 85, 247, 0.18); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.5); }

.cc-fleet-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.75rem;
    margin-top: 0.5rem;
}
.cc-fleet-item {
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    background: rgba(15, 23, 42, 0.7);
}
.cc-fleet-active {
    border-color: rgba(56, 189, 248, 0.75);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
}
.cc-mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
</style>
"""


def render_hero_and_strip(
    decision: RecommendationDecision,
    explanation: DecisionExplanation,
    monitor: MonitoringEngine,
    override_manager: OverrideManager,
    health_dist: dict[str, int],
) -> None:
    """Render top command-center hero header and 6-card stability telemetry strip."""
    if decision.action == DecisionAction.NO_ELIGIBLE_SERVICE:
        status_cls, status_txt = "badge-crit", "NO ELIGIBLE SERVICE"
    elif decision.is_emergency or decision.override_revoked:
        status_cls, status_txt = "badge-warn", "EMERGENCY FAILOVER"
    elif override_manager.mode == ControlMode.MANUAL_OVERRIDE:
        status_cls, status_txt = "badge-manual", "MANUAL OVERRIDE"
    else:
        status_cls, status_txt = "badge-ok", "SYSTEM OPERATIONAL"

    st.markdown(
        f"""
        <div class="cc-hero">
            <div>
                <h1 class="cc-title">Cloud Telemetry &amp; QoS Decision Workbench</h1>
                <div class="cc-subtitle">
                    Constraint-First SLA Gate · Immutable Baseline Normalization · Hysteresis &amp; Emergency Failover
                </div>
            </div>
            <div class="cc-hero-badges">
                <span class="cc-badge {status_cls}">{escape(status_txt)}</span>
                <span class="cc-badge badge-info">{escape(decision.category.upper())} POOL</span>
                <span class="cc-badge badge-info">CYCLE #{monitor.cycle_count}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    trigger_label = decision_trigger_label(decision.action)
    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        active_html = f"{escape(sel.service_id)} · Q={sel.total_score:.4f}"
        active_sub = escape(sel.service_name)
    else:
        active_html = '<span class="cc-pill pill-down">NONE ELIGIBLE</span>'
        active_sub = "All candidates failed SLA or outage checks"

    mode_pill_cls = "pill-manual" if override_manager.mode == ControlMode.MANUAL_OVERRIDE else "pill-auto"
    mode_html = f'<span class="cc-pill {mode_pill_cls}">{escape(override_manager.mode.value)}</span>'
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
        delta_sub = f"Required ≥ {decision.hysteresis_threshold:.4f}"
    elif explanation.score_margin is not None:
        delta_txt = f"{explanation.score_margin:+.4f}"
        delta_sub = f"Lead over {escape(explanation.best_alternative_id or 'N/A')}"
    else:
        delta_txt = "N/A"
        delta_sub = f"Hysteresis {decision.hysteresis_threshold:.4f}"

    if decision.is_emergency:
        cd_txt, cd_sub = "BYPASSED", "Emergency overrides cooldown"
    elif decision.cooldown_remaining_cycles > 0:
        cd_txt = f"COOLING ({decision.cooldown_remaining_cycles})"
        cd_sub = f"{decision.cooldown_remaining_cycles} of {decision.cooldown_cycles} cycles"
    else:
        cd_txt = "READY"
        cd_sub = f"Window: {decision.cooldown_cycles} cycle(s)"

    health_pills = (
        f'<span class="cc-pill pill-healthy">H:{health_dist["HEALTHY"]}</span>'
        f'<span class="cc-pill pill-degraded">D:{health_dist["DEGRADED"]}</span>'
        f'<span class="cc-pill pill-critical">C:{health_dist["CRITICAL"]}</span>'
        f'<span class="cc-pill pill-down">X:{health_dist["DOWN"]}</span>'
    )
    ts_short = monitor.last_assessed_at[11:19] + " UTC" if monitor.last_assessed_at else "Pending"

    st.markdown(
        f"""
        <div class="cc-strip">
            <div class="cc-card">
                <div class="cc-card-label">Active Service</div>
                <div class="cc-card-value">{active_html}</div>
                <div class="cc-card-sub">{active_sub}</div>
            </div>
            <div class="cc-card">
                <div class="cc-card-label">Operating Mode</div>
                <div class="cc-card-value">{mode_html}</div>
                <div class="cc-card-sub">{mode_sub}</div>
            </div>
            <div class="cc-card">
                <div class="cc-card-label">Decision Trigger</div>
                <div class="cc-card-value">{escape(trigger_label)}</div>
                <div class="cc-card-sub cc-mono">{escape(decision.action.value)}</div>
            </div>
            <div class="cc-card">
                <div class="cc-card-label">QoS Margin vs. Hysteresis</div>
                <div class="cc-card-value">{escape(delta_txt)}</div>
                <div class="cc-card-sub">{delta_sub}</div>
            </div>
            <div class="cc-card">
                <div class="cc-card-label">Cooldown Gate</div>
                <div class="cc-card-value">{escape(cd_txt)}</div>
                <div class="cc-card-sub">{escape(cd_sub)}</div>
            </div>
            <div class="cc-card">
                <div class="cc-card-label">Fleet Telemetry</div>
                <div class="cc-card-value">{health_pills}</div>
                <div class="cc-card-sub cc-mono">Updated {escape(ts_short)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fleet_cards(
    registry: ServiceRegistry,
    category: str,
    decision: RecommendationDecision,
    monitor: MonitoringEngine,
) -> None:
    """Render live per-service telemetry cards for the active category."""
    states = monitor.get_current_states()
    score_map = {b.service_id: b.total_score for b in decision.ranked_candidates}
    services = registry.list_services(category=category)
    pill_map = {
        HealthState.HEALTHY: "pill-healthy",
        HealthState.DEGRADED: "pill-degraded",
        HealthState.CRITICAL: "pill-critical",
        HealthState.DOWN: "pill-down",
    }

    cards_html = []
    for svc in services:
        h_state = states.get(svc.service_id, HealthState.HEALTHY)
        pill_cls = pill_map.get(h_state, "pill-down")
        is_active = svc.service_id == decision.selected_service_id
        card_cls = "cc-fleet-item cc-fleet-active" if is_active else "cc-fleet-item"
        q_val = score_map.get(svc.service_id)
        q_txt = f"{q_val:.4f}" if q_val is not None else "DISQUALIFIED"
        active_tag = '<span class="cc-pill pill-auto">ACTIVE</span>' if is_active else ""

        cards_html.append(
            f"""
            <div class="{card_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                    <span class="cc-mono" style="font-weight:700;color:#f8fafc;">{escape(svc.service_id)}</span>
                    <span>{active_tag}<span class="cc-pill {pill_cls}">{escape(h_state.value)}</span></span>
                </div>
                <div style="font-size:0.84rem;color:#cbd5e1;margin-bottom:0.45rem;">{escape(svc.name)}</div>
                <div class="cc-mono" style="font-size:0.75rem;color:#94a3b8;line-height:1.5;">
                    Lat: <strong style="color:#f1f5f9;">{svc.latency:.1f} ms</strong> ·
                    Cost: <strong style="color:#f1f5f9;">${svc.cost:.3f}</strong><br/>
                    Avail: <strong style="color:#f1f5f9;">{svc.availability:.2f}%</strong> ·
                    Rel: <strong style="color:#f1f5f9;">{svc.reliability:.2f}%</strong><br/>
                    Utility Q(s): <strong style="color:#38bdf8;">{q_txt}</strong>
                </div>
            </div>
            """
        )

    st.markdown(f'<div class="cc-fleet-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_overview_tab(
    decision: RecommendationDecision,
    explanation: DecisionExplanation,
    registry: ServiceRegistry,
    category: str,
    kpis: dict[str, int | float],
) -> None:
    """Render the Overview & Decision tab."""
    if decision.action == DecisionAction.NO_ELIGIBLE_SERVICE:
        st.error(explanation.rationale)
    elif decision.is_emergency or decision.override_revoked:
        st.warning(explanation.rationale)
    elif decision.switched:
        st.success(explanation.rationale)
    else:
        st.info(explanation.rationale)

    k1, k2, k3, k4, k5 = st.columns(5)
    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        k1.metric("Active Latency", f"{sel.raw_metrics['latency']:.1f} ms", sel.service_id)
        k2.metric("Unit Cost", f"${sel.raw_metrics['cost']:.4f}", "per call")
        k3.metric("Availability", f"{sel.raw_metrics['availability']:.2f}%", "SLA verified")
        k4.metric("Reliability", f"{sel.raw_metrics['reliability']:.2f}%", f"Q(s) = {sel.total_score:.4f}")
    else:
        k1.metric("Active Latency", "N/A", "No eligible service")
        k2.metric("Unit Cost", "N/A")
        k3.metric("Availability", "N/A")
        k4.metric("Reliability", "N/A")
    k5.metric(
        "Switches / Emergency",
        f"{kpis['total_switches']} / {kpis['emergency_failovers']}",
        f"Hyst Holds: {kpis['hysteresis_retentions']} · Revoked: {kpis['override_revocations']}",
    )

    ch_ov1, ch_ov2 = st.columns(2)
    with ch_ov1:
        st.plotly_chart(build_metric_breakdown_chart(decision), use_container_width=True)
    with ch_ov2:
        st.plotly_chart(build_selected_vs_alternative_chart(decision), use_container_width=True)

    st.plotly_chart(build_candidate_ranking_chart(decision), use_container_width=True)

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
                {
                    "Metric": "Availability (%)",
                    "Baseline Min": bounds.availability.min_val,
                    "Baseline Max": bounds.availability.max_val,
                },
                {
                    "Metric": "Reliability (%)",
                    "Baseline Min": bounds.reliability.min_val,
                    "Baseline Max": bounds.reliability.max_val,
                },
            ]
        )
        st.dataframe(bounds_df, use_container_width=True, hide_index=True)


def render_telemetry_tab(
    registry: ServiceRegistry,
    category: str,
    decision: RecommendationDecision,
    monitor: MonitoringEngine,
    analytics: AnalyticsTracker,
    sla_config: SLAConfig,
    health_dist: dict[str, int],
) -> None:
    """Render the Telemetry & Trends tab."""
    t_col1, t_col2 = st.columns([1.0, 1.55])
    with t_col1:
        st.plotly_chart(build_health_distribution_chart(health_dist), use_container_width=True)
    with t_col2:
        st.plotly_chart(build_trend_chart(analytics), use_container_width=True)

    t_col3, t_col4 = st.columns(2)
    with t_col3:
        st.plotly_chart(
            build_pareto_scatter_chart(registry, category, decision, monitor, sla_config),
            use_container_width=True,
        )
    with t_col4:
        st.plotly_chart(
            build_sla_headroom_chart(registry, category, sla_config, monitor),
            use_container_width=True,
        )

    t_col5, t_col6 = st.columns(2)
    with t_col5:
        st.plotly_chart(build_health_history_chart(analytics), use_container_width=True)
    with t_col6:
        st.plotly_chart(
            build_availability_reliability_chart(registry, category, sla_config),
            use_container_width=True,
        )

    st.markdown(f"**Live {category} Service Fleet Telemetry**")
    render_fleet_cards(registry, category, decision, monitor)


def render_matrix_tab(
    decision: RecommendationDecision,
    registry: ServiceRegistry,
    monitor: MonitoringEngine,
) -> None:
    """Render the Candidates & SLA Matrix tab."""
    st.plotly_chart(build_qos_heatmap_chart(decision), use_container_width=True)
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
                "q_lat": f"{bd.normalized_scores['latency']:.3f}",
                "q_cost": f"{bd.normalized_scores['cost']:.3f}",
                "q_avail": f"{bd.normalized_scores['availability']:.3f}",
                "q_rel": f"{bd.normalized_scores['reliability']:.3f}",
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
                "q_lat": "—",
                "q_cost": "—",
                "q_avail": "—",
                "q_rel": "—",
                "Q(s) [0-1]": "N/A",
                "Eligibility / Rationale": rec.summary,
            }
        )
    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

    if decision.disqualified_services:
        st.markdown("**Disqualification Breakdown**")
        disq_df = pd.DataFrame(
            [
                {
                    "Service ID": sid,
                    "Name": rec.service_name,
                    "Codes": ", ".join(r.code for r in rec.reasons),
                    "Rejection Reasons": rec.summary,
                }
                for sid, rec in sorted(decision.disqualified_services.items())
            ]
        )
        st.dataframe(disq_df, use_container_width=True, hide_index=True)


def render_audit_tab(
    analytics: AnalyticsTracker,
    monitor: MonitoringEngine,
    simulator: FailureSimulator,
) -> None:
    """Render the Audit & Events tab."""
    audit_records = analytics.get_audit_records()
    if audit_records:
        st.plotly_chart(build_action_distribution_chart(analytics), use_container_width=True)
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


def render_benchmarks_tab(experiments_dir: Path) -> None:
    """Visualize reproducible experiment CSV outputs directly inside the dashboard."""
    if not experiments_dir.exists():
        st.info("No `experiments/` outputs found. Run `python experiments/run_research_experiments.py`.")
        return

    col_b1, col_b2 = st.columns(2)
    base_csv = experiments_dir / "baseline_comparison.csv"
    hyst_csv = experiments_dir / "hysteresis_flapping_results.csv"
    lat_csv = experiments_dir / "latency_degradation_results.csv"
    scale_csv = experiments_dir / "scalability_results.csv"

    with col_b1:
        if base_csv.exists():
            df_base = pd.read_csv(base_csv)
            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Avg Q(s)",
                        x=df_base["strategy"],
                        y=df_base["avg_qos_score"],
                        marker_color="#38bdf8",
                        text=df_base["avg_qos_score"].round(3),
                        textposition="auto",
                    ),
                    go.Bar(
                        name="SLA Compliance (% / 100)",
                        x=df_base["strategy"],
                        y=df_base["sla_compliance_rate_pct"] / 100.0,
                        marker_color="#10b981",
                        text=df_base["sla_compliance_rate_pct"].round(1).astype(str) + "%",
                        textposition="auto",
                    ),
                ]
            )
            fig.update_layout(barmode="group", yaxis={"range": [0, 1.12]})
            st.plotly_chart(
                apply_dark_plotly_layout(fig, title="Baseline Policy Comparison (seed=42)", height=340),
                use_container_width=True,
            )

    with col_b2:
        if hyst_csv.exists():
            df_hyst = pd.read_csv(hyst_csv)
            fig = go.Figure()
            for cd_val, grp in df_hyst.groupby("cooldown_cycles"):
                fig.add_trace(
                    go.Scatter(
                        x=grp["hysteresis_threshold"],
                        y=grp["total_switches"],
                        mode="lines+markers",
                        name=f"Cooldown = {cd_val}",
                    )
                )
            fig.update_xaxes(title_text="Hysteresis Threshold (ΔQoS)")
            fig.update_yaxes(title_text="Total Switches (100 cycles)")
            st.plotly_chart(
                apply_dark_plotly_layout(fig, title="Flapping Suppression vs. Hysteresis", height=340),
                use_container_width=True,
            )

    col_b3, col_b4 = st.columns(2)
    with col_b3:
        if lat_csv.exists():
            df_lat = pd.read_csv(lat_csv)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_lat["target_latency_ms"],
                    y=df_lat["target_qos_score"],
                    mode="lines+markers",
                    name="Degrading Target Q(s)",
                    line={"color": "#f97316", "width": 2.5},
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_lat["target_latency_ms"],
                    y=df_lat["selected_qos_score"],
                    mode="lines+markers",
                    name="Active Selected Q(s)",
                    line={"color": "#10b981", "width": 2.5},
                )
            )
            fig.update_xaxes(title_text="Injected Target Latency (ms)")
            fig.update_yaxes(title_text="QoS Utility Q(s)", range=[0, 1.0])
            st.plotly_chart(
                apply_dark_plotly_layout(fig, title="QoS Continuity Under Latency Degradation", height=340),
                use_container_width=True,
            )

    with col_b4:
        if scale_csv.exists():
            df_scale = pd.read_csv(scale_csv)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Bar(
                    x=df_scale["registry_size"].astype(str),
                    y=df_scale["avg_cycle_time_ms"],
                    name="Avg Cycle Time (ms)",
                    marker_color="#38bdf8",
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=df_scale["registry_size"].astype(str),
                    y=df_scale["throughput_services_per_sec"],
                    name="Throughput (svc/s)",
                    mode="lines+markers",
                    line={"color": "#a855f7", "width": 2.5},
                ),
                secondary_y=True,
            )
            fig.update_xaxes(title_text="Registry Size (Services)")
            fig.update_yaxes(title_text="Avg Cycle Time (ms)", secondary_y=False)
            fig.update_yaxes(title_text="Throughput (services/sec)", secondary_y=True)
            st.plotly_chart(
                apply_dark_plotly_layout(fig, title="Scalability Profiling (10 - 1,000 Services)", height=340),
                use_container_width=True,
            )
