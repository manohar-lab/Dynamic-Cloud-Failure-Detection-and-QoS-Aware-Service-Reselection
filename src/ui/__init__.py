"""Modular UI components and Plotly chart builders for the Streamlit dashboard."""

from src.ui.charts import (
    HEALTH_COLORS,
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
from src.ui.components import (
    WORKBENCH_CSS,
    render_audit_tab,
    render_benchmarks_tab,
    render_hero_and_strip,
    render_matrix_tab,
    render_overview_tab,
    render_telemetry_tab,
)

__all__ = [
    "HEALTH_COLORS",
    "WORKBENCH_CSS",
    "apply_dark_plotly_layout",
    "build_action_distribution_chart",
    "build_availability_reliability_chart",
    "build_candidate_ranking_chart",
    "build_health_distribution_chart",
    "build_health_history_chart",
    "build_metric_breakdown_chart",
    "build_pareto_scatter_chart",
    "build_qos_heatmap_chart",
    "build_selected_vs_alternative_chart",
    "build_sla_headroom_chart",
    "build_trend_chart",
    "render_audit_tab",
    "render_benchmarks_tab",
    "render_hero_and_strip",
    "render_matrix_tab",
    "render_overview_tab",
    "render_telemetry_tab",
]
