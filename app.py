"""Cloud Telemetry Command Center for Dynamic Cloud Failure Detection and QoS-Aware Service Reselection."""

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


EXPERIMENTS_DIR = ROOT_DIR / "experiments"

HEALTH_COLORS: dict[str, str] = {
    HealthState.HEALTHY.value: "#10b981",
    HealthState.DEGRADED.value: "#f59e0b",
    HealthState.CRITICAL.value: "#f97316",
    HealthState.DOWN.value: "#ef4444",
}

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
.pill-manual { background: rgba(168, 85, 247, 0.18); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.45); }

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


def _apply_dark_plotly_layout(fig: go.Figure, *, title: str, height: int = 330) -> go.Figure:
    """Apply consistent dark-slate command center styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#f1f5f9")),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#cbd5e1", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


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
    """Create a Plotly donut chart showing service health state counts."""
    states = [s.value for s in HealthState]
    counts = [distribution.get(s, 0) for s in states]
    colors = [HEALTH_COLORS[s] for s in states]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=states,
                values=counts,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#0b1120", width=2)),
                textinfo="label+value",
                sort=False,
            )
        ]
    )
    return _apply_dark_plotly_layout(fig, title="Fleet Health Distribution", height=330)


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
                name="Normalized q_i(s)",
                x=labels,
                y=norm_vals,
                marker_color="#38bdf8",
                text=[f"{v:.3f}" for v in norm_vals],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Weighted w_i·q_i(s)",
                x=labels,
                y=weighted_vals,
                marker_color="#10b981",
                text=[f"{v:.3f}" for v in weighted_vals],
                textposition="auto",
            )
        )
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1], title="Utility (0.0 - 1.0)"))
    return _apply_dark_plotly_layout(fig, title="Winner Per-Metric Utility Breakdown", height=330)


def build_selected_vs_alternative_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a radar comparison chart between Selected Service and Best Alternative."""
    metrics = ["latency", "cost", "availability", "reliability"]
    labels = ["Latency", "Cost", "Availability", "Reliability", "Latency"]
    fig = go.Figure()

    if decision.selected_breakdown is not None:
        sel = decision.selected_breakdown
        sel_r = [sel.normalized_scores[m] for m in metrics] + [sel.normalized_scores["latency"]]
        fig.add_trace(
            go.Scatterpolar(
                r=sel_r,
                theta=labels,
                fill="toself",
                name=f"Selected: {sel.service_id} (Q={sel.total_score:.3f})",
                line=dict(color="#10b981", width=2.5),
                fillcolor="rgba(16, 185, 129, 0.22)",
            )
        )
    if decision.best_alternative_breakdown is not None:
        alt = decision.best_alternative_breakdown
        alt_r = [alt.normalized_scores[m] for m in metrics] + [alt.normalized_scores["latency"]]
        fig.add_trace(
            go.Scatterpolar(
                r=alt_r,
                theta=labels,
                fill="toself",
                name=f"Best Alt: {alt.service_id} (Q={alt.total_score:.3f})",
                line=dict(color="#a855f7", width=2, dash="dot"),
                fillcolor="rgba(168, 85, 247, 0.14)",
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.45)",
            radialaxis=dict(visible=True, range=[0, 1.0], gridcolor="rgba(148, 163, 184, 0.2)"),
            angularaxis=dict(gridcolor="rgba(148, 163, 184, 0.2)"),
        )
    )
    return _apply_dark_plotly_layout(fig, title="Selected vs. Best Alternative Radar", height=330)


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
                line=dict(color="#38bdf8", dash="dot", width=2),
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

    fig.update_xaxes(title_text="Decision Cycle")
    fig.update_yaxes(title_text="QoS Score Q(s)", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Latency (ms)", secondary_y=True)
    return _apply_dark_plotly_layout(fig, title="Latency & QoS Utility Trends Across Cycles", height=330)


def build_candidate_ranking_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a horizontal stacked bar chart of weighted QoS utility across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return _apply_dark_plotly_layout(fig, title="Eligible Candidate QoS Contributions (None Eligible)", height=320)

    ordered = list(reversed(decision.ranked_candidates))
    y_labels = [
        f"★ {b.service_id}" if b.service_id == decision.selected_service_id else b.service_id
        for b in ordered
    ]
    dims = [
        ("latency", "Latency (w·q)", "#38bdf8"),
        ("cost", "Cost (w·q)", "#10b981"),
        ("availability", "Availability (w·q)", "#a855f7"),
        ("reliability", "Reliability (w·q)", "#f59e0b"),
    ]
    for key, label, color in dims:
        fig.add_trace(
            go.Bar(
                name=label,
                y=y_labels,
                x=[b.weighted_contributions[key] for b in ordered],
                orientation="h",
                marker_color=color,
                hovertemplate="%{y}: %{x:.4f}<extra>" + label + "</extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        xaxis=dict(range=[0, 1.08], title="Aggregate QoS Utility Q(s)"),
        yaxis=dict(title=""),
    )
    return _apply_dark_plotly_layout(
        fig,
        title="All Eligible Candidates — Stacked QoS Contributions",
        height=max(300, 56 * len(ordered) + 110),
    )


def build_pareto_scatter_chart(
    registry: ServiceRegistry,
    category: str,
    decision: RecommendationDecision,
    monitor: MonitoringEngine,
    sla_config: SLAConfig,
) -> go.Figure:
    """Create a Latency vs. Cost scatter plot colored by health state with SLA latency boundary."""
    services = registry.list_services(category=category)
    states = monitor.get_current_states()
    fig = go.Figure()

    for state in HealthState:
        group = [s for s in services if states.get(s.service_id, HealthState.HEALTHY) == state]
        if not group:
            continue
        fig.add_trace(
            go.Scatter(
                x=[s.latency for s in group],
                y=[s.cost for s in group],
                mode="markers+text",
                name=state.value,
                text=[
                    f"★ {s.service_id}" if s.service_id == decision.selected_service_id else s.service_id
                    for s in group
                ],
                textposition="top center",
                marker=dict(
                    size=[18 if s.service_id == decision.selected_service_id else 12 for s in group],
                    color=HEALTH_COLORS[state.value],
                    symbol=["star" if s.service_id == decision.selected_service_id else "circle" for s in group],
                    line=dict(color="#f8fafc", width=1.2),
                ),
                customdata=[[s.name, s.availability, s.reliability, s.operational_status] for s in group],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Latency: %{x:.2f} ms<br>"
                    "Cost: $%{y:.4f}/call<br>"
                    "Availability: %{customdata[1]:.2f}%<br>"
                    "Reliability: %{customdata[2]:.2f}%<br>"
                    "Status: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=sla_config.max_latency_ms,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"SLA Max ({sla_config.max_latency_ms:.0f} ms)",
        annotation_position="top left",
    )
    fig.update_xaxes(title_text="Latency (ms) — Lower is Better")
    fig.update_yaxes(title_text="Unit Cost ($/call) — Lower is Better")
    return _apply_dark_plotly_layout(fig, title="Latency vs. Cost Trade-Off & SLA Boundary", height=340)


def build_sla_headroom_chart(
    registry: ServiceRegistry,
    category: str,
    sla_config: SLAConfig,
    monitor: MonitoringEngine,
) -> go.Figure:
    """Create a horizontal bar chart comparing each service's latency against the SLA limit."""
    services = sorted(registry.list_services(category=category), key=lambda s: s.latency, reverse=True)
    states = monitor.get_current_states()
    colors = [HEALTH_COLORS[states.get(s.service_id, HealthState.HEALTHY).value] for s in services]

    fig = go.Figure(
        data=[
            go.Bar(
                y=[s.service_id for s in services],
                x=[s.latency for s in services],
                orientation="h",
                marker_color=colors,
                text=[f"{s.latency:.1f} ms" for s in services],
                textposition="auto",
                name="Observed Latency",
            )
        ]
    )
    fig.add_vline(
        x=sla_config.max_latency_ms,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"SLA Limit ({sla_config.max_latency_ms:.0f} ms)",
        annotation_position="top right",
    )
    fig.add_vline(
        x=0.80 * sla_config.max_latency_ms,
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text="80% Warn",
        annotation_position="bottom right",
    )
    fig.update_xaxes(title_text="Latency (ms)")
    return _apply_dark_plotly_layout(fig, title="Service Latency vs. SLA Threshold", height=340)


def build_health_history_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a stacked area chart of fleet health state counts over decision cycles."""
    points = analytics.get_trend_points()
    fig = go.Figure()
    if points:
        cycles = [p.cycle for p in points]
        series = [
            ("HEALTHY", [p.healthy_count for p in points], HEALTH_COLORS[HealthState.HEALTHY.value]),
            ("DEGRADED", [p.degraded_count for p in points], HEALTH_COLORS[HealthState.DEGRADED.value]),
            ("CRITICAL", [p.critical_count for p in points], HEALTH_COLORS[HealthState.CRITICAL.value]),
            ("DOWN", [p.down_count for p in points], HEALTH_COLORS[HealthState.DOWN.value]),
        ]
        for name, vals, color in series:
            fig.add_trace(
                go.Scatter(
                    x=cycles,
                    y=vals,
                    mode="lines",
                    name=name,
                    stackgroup="health",
                    line=dict(width=1.5, color=color),
                )
            )
    fig.update_xaxes(title_text="Decision Cycle")
    fig.update_yaxes(title_text="Service Count", dtick=1, rangemode="tozero")
    return _apply_dark_plotly_layout(fig, title="Fleet Health Composition Over Cycles", height=320)


def build_action_distribution_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a bar chart summarizing decision triggers/actions across recorded audit history."""
    records = analytics.get_audit_records()
    fig = go.Figure()
    if records:
        counts: dict[str, int] = {}
        for r in records:
            counts[r.action] = counts.get(r.action, 0) + 1
        sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        actions = [kv[0] for kv in sorted_items]
        vals = [kv[1] for kv in sorted_items]
        bar_colors = [
            "#ef4444" if "EMERGENCY" in a or "NO_ELIGIBLE" in a or "REVOKED" in a
            else "#a855f7" if "MANUAL" in a
            else "#f59e0b" if "RETAINED_HYSTERESIS" in a or "RETAINED_COOLDOWN" in a
            else "#10b981"
            for a in actions
        ]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=actions,
                orientation="h",
                marker_color=bar_colors,
                text=vals,
                textposition="auto",
            )
        )
    fig.update_xaxes(title_text="Cycle Count", dtick=1, rangemode="tozero")
    return _apply_dark_plotly_layout(fig, title="Decision Trigger Frequency", height=280)


def build_availability_reliability_chart(
    registry: ServiceRegistry,
    category: str,
    sla_config: SLAConfig,
) -> go.Figure:
    """Create a grouped bar chart comparing service availability and reliability against SLA floors."""
    services = registry.list_services(category=category)
    ids = [s.service_id for s in services]
    avails = [s.availability for s in services]
    rels = [s.reliability for s in services]

    fig = go.Figure(
        data=[
            go.Bar(name="Availability (%)", x=ids, y=avails, marker_color="#38bdf8"),
            go.Bar(name="Reliability (%)", x=ids, y=rels, marker_color="#10b981"),
        ]
    )
    fig.add_hline(
        y=sla_config.min_availability_pct,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"Min Avail ({sla_config.min_availability_pct:.2f}%)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=sla_config.min_reliability_pct,
        line_dash="dot",
        line_color="#ef4444",
        annotation_text=f"Min Rel ({sla_config.min_reliability_pct:.2f}%)",
        annotation_position="bottom right",
    )
    low_y = max(0.0, min([sla_config.min_availability_pct, sla_config.min_reliability_pct, *avails, *rels], default=95.0) - 0.8)
    fig.update_layout(barmode="group", yaxis=dict(range=[low_y, 100.1], title="Percentage (%)"))
    return _apply_dark_plotly_layout(fig, title="Availability & Reliability vs. SLA Floors", height=320)


def build_qos_heatmap_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a normalized QoS dimension heatmap across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return _apply_dark_plotly_layout(fig, title="Normalized QoS Matrix Heatmap (None Eligible)", height=260)

    ordered = list(reversed(decision.ranked_candidates))
    y_labels = [
        f"★ {b.service_id}" if b.service_id == decision.selected_service_id else b.service_id
        for b in ordered
    ]
    x_labels = ["Norm Latency", "Norm Cost", "Norm Avail", "Norm Rel", "Total Q(s)"]
    z_matrix = [
        [
            b.normalized_scores["latency"],
            b.normalized_scores["cost"],
            b.normalized_scores["availability"],
            b.normalized_scores["reliability"],
            b.total_score,
        ]
        for b in ordered
    ]
    text_matrix = [[f"{val:.3f}" for val in row] for row in z_matrix]

    fig.add_trace(
        go.Heatmap(
            z=z_matrix,
            x=x_labels,
            y=y_labels,
            text=text_matrix,
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Score"),
        )
    )
    return _apply_dark_plotly_layout(
        fig,
        title="Eligible Candidates — Normalized Score Heatmap",
        height=max(260, 48 * len(ordered) + 100),
    )


def build_candidate_ranking_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a horizontal stacked bar chart of weighted QoS utility across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return _apply_dark_plotly_layout(fig, title="Eligible Candidate QoS Contributions (None Eligible)", height=320)

    ordered = list(reversed(decision.ranked_candidates))
    y_labels = [
        f"★ {b.service_id}" if b.service_id == decision.selected_service_id else b.service_id
        for b in ordered
    ]
    dims = [
        ("latency", "Latency (w·q)", "#38bdf8"),
        ("cost", "Cost (w·q)", "#10b981"),
        ("availability", "Availability (w·q)", "#a855f7"),
        ("reliability", "Reliability (w·q)", "#f59e0b"),
    ]
    for key, label, color in dims:
        fig.add_trace(
            go.Bar(
                name=label,
                y=y_labels,
                x=[b.weighted_contributions[key] for b in ordered],
                orientation="h",
                marker_color=color,
                hovertemplate="%{y}: %{x:.4f}<extra>" + label + "</extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        xaxis=dict(range=[0, 1.08], title="Aggregate QoS Utility Q(s)"),
        yaxis=dict(title=""),
    )
    return _apply_dark_plotly_layout(
        fig,
        title="All Eligible Candidates — Stacked QoS Contributions",
        height=max(300, 56 * len(ordered) + 110),
    )


def build_pareto_scatter_chart(
    registry: ServiceRegistry,
    category: str,
    decision: RecommendationDecision,
    monitor: MonitoringEngine,
    sla_config: SLAConfig,
) -> go.Figure:
    """Create a Latency vs. Cost scatter plot colored by health state with SLA latency boundary."""
    services = registry.list_services(category=category)
    states = monitor.get_current_states()
    fig = go.Figure()

    for state in HealthState:
        group = [s for s in services if states.get(s.service_id, HealthState.HEALTHY) == state]
        if not group:
            continue
        fig.add_trace(
            go.Scatter(
                x=[s.latency for s in group],
                y=[s.cost for s in group],
                mode="markers+text",
                name=state.value,
                text=[
                    f"★ {s.service_id}" if s.service_id == decision.selected_service_id else s.service_id
                    for s in group
                ],
                textposition="top center",
                marker=dict(
                    size=[18 if s.service_id == decision.selected_service_id else 12 for s in group],
                    color=HEALTH_COLORS[state.value],
                    symbol=["star" if s.service_id == decision.selected_service_id else "circle" for s in group],
                    line=dict(color="#f8fafc", width=1.2),
                ),
                customdata=[[s.name, s.availability, s.reliability, s.operational_status] for s in group],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Latency: %{x:.2f} ms<br>"
                    "Cost: $%{y:.4f}/call<br>"
                    "Availability: %{customdata[1]:.2f}%<br>"
                    "Reliability: %{customdata[2]:.2f}%<br>"
                    "Status: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=sla_config.max_latency_ms,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"SLA Max ({sla_config.max_latency_ms:.0f} ms)",
        annotation_position="top left",
    )
    fig.update_xaxes(title_text="Latency (ms) — Lower is Better")
    fig.update_yaxes(title_text="Unit Cost ($/call) — Lower is Better")
    return _apply_dark_plotly_layout(fig, title="Latency vs. Cost Trade-Off & SLA Boundary", height=340)


def build_sla_headroom_chart(
    registry: ServiceRegistry,
    category: str,
    sla_config: SLAConfig,
    monitor: MonitoringEngine,
) -> go.Figure:
    """Create a horizontal bar chart comparing each service's latency against the SLA limit."""
    services = sorted(registry.list_services(category=category), key=lambda s: s.latency, reverse=True)
    states = monitor.get_current_states()
    colors = [HEALTH_COLORS[states.get(s.service_id, HealthState.HEALTHY).value] for s in services]

    fig = go.Figure(
        data=[
            go.Bar(
                y=[s.service_id for s in services],
                x=[s.latency for s in services],
                orientation="h",
                marker_color=colors,
                text=[f"{s.latency:.1f} ms" for s in services],
                textposition="auto",
                name="Observed Latency",
            )
        ]
    )
    fig.add_vline(
        x=sla_config.max_latency_ms,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"SLA Limit ({sla_config.max_latency_ms:.0f} ms)",
        annotation_position="top right",
    )
    fig.add_vline(
        x=0.80 * sla_config.max_latency_ms,
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text="80% Warn",
        annotation_position="bottom right",
    )
    fig.update_xaxes(title_text="Latency (ms)")
    return _apply_dark_plotly_layout(fig, title="Service Latency vs. SLA Threshold", height=340)


def build_health_history_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a stacked area chart of fleet health state counts over decision cycles."""
    points = analytics.get_trend_points()
    fig = go.Figure()
    if points:
        cycles = [p.cycle for p in points]
        series = [
            ("HEALTHY", [p.healthy_count for p in points], HEALTH_COLORS[HealthState.HEALTHY.value]),
            ("DEGRADED", [p.degraded_count for p in points], HEALTH_COLORS[HealthState.DEGRADED.value]),
            ("CRITICAL", [p.critical_count for p in points], HEALTH_COLORS[HealthState.CRITICAL.value]),
            ("DOWN", [p.down_count for p in points], HEALTH_COLORS[HealthState.DOWN.value]),
        ]
        for name, vals, color in series:
            fig.add_trace(
                go.Scatter(
                    x=cycles,
                    y=vals,
                    mode="lines",
                    name=name,
                    stackgroup="health",
                    line=dict(width=1.5, color=color),
                )
            )
    fig.update_xaxes(title_text="Decision Cycle")
    fig.update_yaxes(title_text="Service Count", dtick=1, rangemode="tozero")
    return _apply_dark_plotly_layout(fig, title="Fleet Health Composition Over Cycles", height=320)


def build_action_distribution_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a bar chart summarizing decision triggers/actions across recorded audit history."""
    records = analytics.get_audit_records()
    fig = go.Figure()
    if records:
        counts: dict[str, int] = {}
        for r in records:
            counts[r.action] = counts.get(r.action, 0) + 1
        sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        actions = [kv[0] for kv in sorted_items]
        vals = [kv[1] for kv in sorted_items]
        bar_colors = [
            "#ef4444" if "EMERGENCY" in a or "NO_ELIGIBLE" in a or "REVOKED" in a
            else "#a855f7" if "MANUAL" in a
            else "#f59e0b" if "RETAINED_HYSTERESIS" in a or "RETAINED_COOLDOWN" in a
            else "#10b981"
            for a in actions
        ]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=actions,
                orientation="h",
                marker_color=bar_colors,
                text=vals,
                textposition="auto",
            )
        )
    fig.update_xaxes(title_text="Cycle Count", dtick=1, rangemode="tozero")
    return _apply_dark_plotly_layout(fig, title="Decision Trigger Frequency", height=280)


def build_availability_reliability_chart(
    registry: ServiceRegistry,
    category: str,
    sla_config: SLAConfig,
) -> go.Figure:
    """Create a grouped bar chart comparing service availability and reliability against SLA floors."""
    services = registry.list_services(category=category)
    ids = [s.service_id for s in services]
    avails = [s.availability for s in services]
    rels = [s.reliability for s in services]

    fig = go.Figure(
        data=[
            go.Bar(name="Availability (%)", x=ids, y=avails, marker_color="#38bdf8"),
            go.Bar(name="Reliability (%)", x=ids, y=rels, marker_color="#10b981"),
        ]
    )
    fig.add_hline(
        y=sla_config.min_availability_pct,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"Min Avail ({sla_config.min_availability_pct:.2f}%)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=sla_config.min_reliability_pct,
        line_dash="dot",
        line_color="#ef4444",
        annotation_text=f"Min Rel ({sla_config.min_reliability_pct:.2f}%)",
        annotation_position="bottom right",
    )
    low_y = max(0.0, min([sla_config.min_availability_pct, sla_config.min_reliability_pct, *avails, *rels], default=95.0) - 0.8)
    fig.update_layout(barmode="group", yaxis=dict(range=[low_y, 100.1], title="Percentage (%)"))
    return _apply_dark_plotly_layout(fig, title="Availability & Reliability vs. SLA Floors", height=320)


def build_qos_heatmap_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a normalized QoS dimension heatmap across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return _apply_dark_plotly_layout(fig, title="Normalized QoS Matrix Heatmap (None Eligible)", height=260)

    ordered = list(reversed(decision.ranked_candidates))
    y_labels = [
        f"★ {b.service_id}" if b.service_id == decision.selected_service_id else b.service_id
        for b in ordered
    ]
    x_labels = ["Norm Latency", "Norm Cost", "Norm Avail", "Norm Rel", "Total Q(s)"]
    z_matrix = [
        [
            b.normalized_scores["latency"],
            b.normalized_scores["cost"],
            b.normalized_scores["availability"],
            b.normalized_scores["reliability"],
            b.total_score,
        ]
        for b in ordered
    ]
    text_matrix = [[f"{val:.3f}" for val in row] for row in z_matrix]

    fig.add_trace(
        go.Heatmap(
            z=z_matrix,
            x=x_labels,
            y=y_labels,
            text=text_matrix,
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Score"),
        )
    )
    return _apply_dark_plotly_layout(
        fig,
        title="Eligible Candidates — Normalized Score Heatmap",
        height=max(260, 48 * len(ordered) + 100),
    )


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


def render_hero_and_strip(
    decision: RecommendationDecision,
    explanation: Any,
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


def render_benchmarks_tab() -> None:
    """Visualize reproducible experiment CSV outputs directly inside the dashboard."""
    if not EXPERIMENTS_DIR.exists():
        st.info("No `experiments/` outputs found. Run `python experiments/run_research_experiments.py`.")
        return

    col_b1, col_b2 = st.columns(2)
    base_csv = EXPERIMENTS_DIR / "baseline_comparison.csv"
    hyst_csv = EXPERIMENTS_DIR / "hysteresis_flapping_results.csv"
    lat_csv = EXPERIMENTS_DIR / "latency_degradation_results.csv"
    scale_csv = EXPERIMENTS_DIR / "scalability_results.csv"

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
                        text=(df_base["sla_compliance_rate_pct"]).round(1).astype(str) + "%",
                        textposition="auto",
                    ),
                ]
            )
            fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.12]))
            st.plotly_chart(
                _apply_dark_plotly_layout(fig, title="Baseline Policy Comparison (seed=42)", height=340),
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
                _apply_dark_plotly_layout(fig, title="Flapping Suppression vs. Hysteresis", height=340),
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
                    line=dict(color="#f97316", width=2.5),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_lat["target_latency_ms"],
                    y=df_lat["selected_qos_score"],
                    mode="lines+markers",
                    name="Active Selected Q(s)",
                    line=dict(color="#10b981", width=2.5),
                )
            )
            fig.update_xaxes(title_text="Injected Target Latency (ms)")
            fig.update_yaxes(title_text="QoS Utility Q(s)", range=[0, 1.0])
            st.plotly_chart(
                _apply_dark_plotly_layout(fig, title="QoS Continuity Under Latency Degradation", height=340),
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
                    line=dict(color="#a855f7", width=2.5),
                ),
                secondary_y=True,
            )
            fig.update_xaxes(title_text="Registry Size (Services)")
            fig.update_yaxes(title_text="Avg Cycle Time (ms)", secondary_y=False)
            fig.update_yaxes(title_text="Throughput (services/sec)", secondary_y=True)
            st.plotly_chart(
                _apply_dark_plotly_layout(fig, title="Scalability Profiling (10 - 1,000 Services)", height=340),
                use_container_width=True,
            )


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
                    {"Metric": "Availability (%)", "Baseline Min": bounds.availability.min_val, "Baseline Max": bounds.availability.max_val},
                    {"Metric": "Reliability (%)", "Baseline Min": bounds.reliability.min_val, "Baseline Max": bounds.reliability.max_val},
                ]
            )
            st.dataframe(bounds_df, use_container_width=True, hide_index=True)

    with tab_telemetry:
        t_col1, t_col2 = st.columns([1.0, 1.55])
        with t_col1:
            st.plotly_chart(build_health_distribution_chart(health_dist), use_container_width=True)
        with t_col2:
            st.plotly_chart(build_trend_chart(analytics), use_container_width=True)

        t_col3, t_col4 = st.columns(2)
        with t_col3:
            st.plotly_chart(
                build_pareto_scatter_chart(registry, category, decision, monitor, params["sla_config"]),
                use_container_width=True,
            )
        with t_col4:
            st.plotly_chart(
                build_sla_headroom_chart(registry, category, params["sla_config"], monitor),
                use_container_width=True,
            )

        t_col5, t_col6 = st.columns(2)
        with t_col5:
            st.plotly_chart(build_health_history_chart(analytics), use_container_width=True)
        with t_col6:
            st.plotly_chart(
                build_availability_reliability_chart(registry, category, params["sla_config"]),
                use_container_width=True,
            )

        t_col3, t_col4 = st.columns(2)
        with t_col3:
            st.plotly_chart(
                build_pareto_scatter_chart(registry, category, decision, monitor, params["sla_config"]),
                use_container_width=True,
            )
        with t_col4:
            st.plotly_chart(
                build_sla_headroom_chart(registry, category, params["sla_config"], monitor),
                use_container_width=True,
            )

        t_col5, t_col6 = st.columns(2)
        with t_col5:
            st.plotly_chart(build_health_history_chart(analytics), use_container_width=True)
        with t_col6:
            st.plotly_chart(
                build_availability_reliability_chart(registry, category, params["sla_config"]),
                use_container_width=True,
            )

        st.markdown(f"**Live {category} Service Fleet Telemetry**")
        render_fleet_cards(registry, category, decision, monitor)

    with tab_matrix:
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

    with tab_audit:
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

    with tab_bench:
        render_benchmarks_tab()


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
