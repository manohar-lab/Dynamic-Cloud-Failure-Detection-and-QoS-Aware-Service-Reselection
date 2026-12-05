"""Interactive Plotly chart builders for the Cloud Telemetry & QoS Decision Workbench."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import AnalyticsTracker
from src.monitoring_engine import HealthState, MonitoringEngine
from src.recommendation_engine import RecommendationDecision
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig

HEALTH_COLORS: dict[str, str] = {
    HealthState.HEALTHY.value: "#10b981",
    HealthState.DEGRADED.value: "#f59e0b",
    HealthState.CRITICAL.value: "#f97316",
    HealthState.DOWN.value: "#ef4444",
}


def apply_dark_plotly_layout(fig: go.Figure, *, title: str, height: int = 330) -> go.Figure:
    """Apply consistent dark-slate command center styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        title={"text": title, "font": {"size": 14, "color": "#f1f5f9"}},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font={"color": "#cbd5e1", "size": 12},
        height=height,
        margin={"l": 24, "r": 24, "t": 48, "b": 28},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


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
                marker={"colors": colors, "line": {"color": "#0b1120", "width": 2}},
                textinfo="label+value",
                sort=False,
            )
        ]
    )
    return apply_dark_plotly_layout(fig, title="Fleet Health Distribution", height=330)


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
    fig.update_layout(barmode="group", yaxis={"range": [0, 1.1], "title": "Utility (0.0 - 1.0)"})
    return apply_dark_plotly_layout(fig, title="Winner Per-Metric Utility Breakdown", height=330)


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
                line={"color": "#10b981", "width": 2.5},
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
                line={"color": "#a855f7", "width": 2, "dash": "dot"},
                fillcolor="rgba(168, 85, 247, 0.14)",
            )
        )

    fig.update_layout(
        polar={
            "bgcolor": "rgba(15, 23, 42, 0.45)",
            "radialaxis": {"visible": True, "range": [0, 1.0], "gridcolor": "rgba(148, 163, 184, 0.2)"},
            "angularaxis": {"gridcolor": "rgba(148, 163, 184, 0.2)"},
        }
    )
    return apply_dark_plotly_layout(fig, title="Selected vs. Best Alternative Radar", height=330)


def build_trend_chart(analytics: AnalyticsTracker) -> go.Figure:
    """Create a dual-axis trend chart of active latency and QoS utility over cycles."""
    points = analytics.get_trend_points()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if points:
        cycles = [p.cycle for p in points]
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=[p.active_qos_score for p in points],
                name="Active Q(s)",
                mode="lines+markers",
                line={"color": "#10b981", "width": 2.5},
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=[p.best_qos_score for p in points],
                name="Best Eligible Q(s)",
                mode="lines",
                line={"color": "#38bdf8", "dash": "dot", "width": 2},
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=cycles,
                y=[p.active_latency for p in points],
                name="Active Latency (ms)",
                mode="lines+markers",
                line={"color": "#f59e0b", "width": 2},
            ),
            secondary_y=True,
        )

    fig.update_xaxes(title_text="Decision Cycle")
    fig.update_yaxes(title_text="QoS Score Q(s)", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Latency (ms)", secondary_y=True)
    return apply_dark_plotly_layout(fig, title="Latency & QoS Utility Trends Across Cycles", height=330)


def build_candidate_ranking_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a horizontal stacked bar chart of weighted QoS utility across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return apply_dark_plotly_layout(fig, title="Eligible Candidate QoS Contributions (None Eligible)", height=320)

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
        xaxis={"range": [0, 1.08], "title": "Aggregate QoS Utility Q(s)"},
        yaxis={"title": ""},
    )
    return apply_dark_plotly_layout(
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
                marker={
                    "size": [18 if s.service_id == decision.selected_service_id else 12 for s in group],
                    "color": HEALTH_COLORS[state.value],
                    "symbol": ["star" if s.service_id == decision.selected_service_id else "circle" for s in group],
                    "line": {"color": "#f8fafc", "width": 1.2},
                },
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
    return apply_dark_plotly_layout(fig, title="Latency vs. Cost Trade-Off & SLA Boundary", height=340)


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
    return apply_dark_plotly_layout(fig, title="Service Latency vs. SLA Threshold", height=340)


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
                    line={"width": 1.5, "color": color},
                )
            )
    fig.update_xaxes(title_text="Decision Cycle")
    fig.update_yaxes(title_text="Service Count", dtick=1, rangemode="tozero")
    return apply_dark_plotly_layout(fig, title="Fleet Health Composition Over Cycles", height=320)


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
    low_y = max(
        0.0,
        min([sla_config.min_availability_pct, sla_config.min_reliability_pct, *avails, *rels], default=95.0) - 0.8,
    )
    fig.update_layout(barmode="group", yaxis={"range": [low_y, 100.1], "title": "Percentage (%)"})
    return apply_dark_plotly_layout(fig, title="Availability & Reliability vs. SLA Floors", height=320)


def build_qos_heatmap_chart(decision: RecommendationDecision) -> go.Figure:
    """Create a normalized QoS dimension heatmap across all eligible candidates."""
    fig = go.Figure()
    if not decision.ranked_candidates:
        return apply_dark_plotly_layout(fig, title="Normalized QoS Matrix Heatmap (None Eligible)", height=260)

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
            colorbar={"title": "Score"},
        )
    )
    return apply_dark_plotly_layout(
        fig,
        title="Eligible Candidates — Normalized Score Heatmap",
        height=max(260, 48 * len(ordered) + 100),
    )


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
            "#ef4444"
            if "EMERGENCY" in a or "NO_ELIGIBLE" in a or "REVOKED" in a
            else "#a855f7"
            if "MANUAL" in a
            else "#f59e0b"
            if "RETAINED_HYSTERESIS" in a or "RETAINED_COOLDOWN" in a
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
    return apply_dark_plotly_layout(fig, title="Decision Trigger Frequency", height=280)
