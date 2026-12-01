"""Human-readable decision explainability, score margin analysis, and candidate comparison."""

from __future__ import annotations

from dataclasses import dataclass

from src.qos_evaluator import QoSScoreBreakdown
from src.recommendation_engine import DecisionAction, RecommendationDecision
from src.service_registry import CloudService, ServiceRegistry


@dataclass(frozen=True)
class CandidateComparisonRow:
    """Side-by-side comparison metrics for prior, selected, and best-alternative services."""

    role: str
    service_id: str
    service_name: str
    total_score: float | None
    latency: float | None
    cost: float | None
    availability: float | None
    reliability: float | None
    operational_status: str | None


@dataclass(frozen=True)
class DecisionExplanation:
    """Structured explanation for a recommendation or override decision."""

    cycle: int
    action: DecisionAction
    mode: str
    selected_service_id: str | None
    selected_service_name: str | None
    selected_score: float | None
    best_alternative_id: str | None
    best_alternative_score: float | None
    score_margin: float | None
    per_metric_normalized: dict[str, float]
    per_metric_weighted: dict[str, float]
    comparison_rows: list[CandidateComparisonRow]
    rationale: str
    rejection_summaries: dict[str, str]


def decision_trigger_label(action: DecisionAction) -> str:
    """Map DecisionAction enum to a clear operator-facing trigger classification."""
    labels = {
        DecisionAction.INITIAL_SELECTION: "Baseline Optimization",
        DecisionAction.RETAINED_BEST: "Baseline Optimization",
        DecisionAction.RETAINED_HYSTERESIS: "Hysteresis Hold",
        DecisionAction.RETAINED_COOLDOWN: "Cooldown Hold",
        DecisionAction.QOS_SWITCH: "Normal Reselection",
        DecisionAction.EMERGENCY_RESELECTION: "Emergency SLA/Outage Failover",
        DecisionAction.MANUAL_OVERRIDE_ACTIVE: "Manual Override Active",
        DecisionAction.OVERRIDE_REVOKED_FAILOVER: "Manual Override Revoked",
        DecisionAction.NO_ELIGIBLE_SERVICE: "No Eligible Service",
    }
    return labels.get(action, action.value)


class ExplainabilityEngine:
    """Generates transparent explanations and comparison tables from RecommendationDecision outputs."""

    @staticmethod
    def _row_from_breakdown(role: str, bd: QoSScoreBreakdown, status: str = "UP") -> CandidateComparisonRow:
        return CandidateComparisonRow(
            role=role,
            service_id=bd.service_id,
            service_name=bd.service_name,
            total_score=bd.total_score,
            latency=bd.raw_metrics["latency"],
            cost=bd.raw_metrics["cost"],
            availability=bd.raw_metrics["availability"],
            reliability=bd.raw_metrics["reliability"],
            operational_status=status,
        )

    @staticmethod
    def _row_from_service(role: str, svc: CloudService, score: float | None = None) -> CandidateComparisonRow:
        return CandidateComparisonRow(
            role=role,
            service_id=svc.service_id,
            service_name=svc.name,
            total_score=score,
            latency=svc.latency,
            cost=svc.cost,
            availability=svc.availability,
            reliability=svc.reliability,
            operational_status=svc.operational_status,
        )

    def explain(
        self,
        decision: RecommendationDecision,
        registry: ServiceRegistry | None = None,
    ) -> DecisionExplanation:
        """Build a complete DecisionExplanation from a RecommendationDecision."""
        sel_bd = decision.selected_breakdown
        alt_bd = decision.best_alternative_breakdown

        selected_score = sel_bd.total_score if sel_bd is not None else None
        alt_score = alt_bd.total_score if alt_bd is not None else None

        score_margin: float | None = None
        if selected_score is not None and alt_score is not None:
            score_margin = selected_score - alt_score

        comparison_rows: list[CandidateComparisonRow] = []
        if decision.prior_service_id is not None:
            prior_bd = next(
                (b for b in decision.ranked_candidates if b.service_id == decision.prior_service_id),
                None,
            )
            if prior_bd is not None:
                comparison_rows.append(self._row_from_breakdown("Prior Service", prior_bd))
            elif registry is not None and registry.has_service(decision.prior_service_id):
                prior_svc = registry.get_service(decision.prior_service_id)
                comparison_rows.append(self._row_from_service("Prior Service", prior_svc, score=None))

        if sel_bd is not None:
            comparison_rows.append(self._row_from_breakdown("Selected Service", sel_bd))

        if alt_bd is not None:
            comparison_rows.append(self._row_from_breakdown("Best Alternative", alt_bd))

        rejection_summaries = {
            sid: rec.summary for sid, rec in sorted(decision.disqualified_services.items())
        }

        rationale = self._build_rationale(decision, sel_bd, alt_bd, score_margin)

        return DecisionExplanation(
            cycle=decision.cycle,
            action=decision.action,
            mode=decision.mode,
            selected_service_id=decision.selected_service_id,
            selected_service_name=sel_bd.service_name if sel_bd is not None else None,
            selected_score=selected_score,
            best_alternative_id=alt_bd.service_id if alt_bd is not None else None,
            best_alternative_score=alt_score,
            score_margin=score_margin,
            per_metric_normalized=dict(sel_bd.normalized_scores) if sel_bd is not None else {},
            per_metric_weighted=dict(sel_bd.weighted_contributions) if sel_bd is not None else {},
            comparison_rows=comparison_rows,
            rationale=rationale,
            rejection_summaries=rejection_summaries,
        )

    @staticmethod
    def _build_rationale(
        decision: RecommendationDecision,
        sel_bd: QoSScoreBreakdown | None,
        alt_bd: QoSScoreBreakdown | None,
        score_margin: float | None,
    ) -> str:
        action = decision.action
        if action == DecisionAction.NO_ELIGIBLE_SERVICE:
            base = decision.no_eligible_reason or "No eligible services satisfy operational and SLA constraints."
            if decision.override_revoked and decision.override_revocation_reason:
                return f"Manual override revoked ({decision.override_revocation_reason}). {base}"
            return base

        sel_label = f"{sel_bd.service_name} ({sel_bd.service_id})" if sel_bd else str(decision.selected_service_id)
        sel_score_txt = f"{sel_bd.total_score:.4f}" if sel_bd else "N/A"
        margin_txt = f"{score_margin:+.4f}" if score_margin is not None else "N/A"
        alt_label = f"{alt_bd.service_name} ({alt_bd.service_id})" if alt_bd else "None"

        if action == DecisionAction.INITIAL_SELECTION:
            return (
                f"Initial selection chose {sel_label} with QoS score {sel_score_txt} "
                f"(margin {margin_txt} over {alt_label})."
            )
        if action == DecisionAction.RETAINED_BEST:
            return (
                f"Retained {sel_label} (QoS score {sel_score_txt}) as the highest-ranked eligible candidate "
                f"(margin {margin_txt} over {alt_label})."
            )
        if action == DecisionAction.RETAINED_HYSTERESIS:
            gain = decision.score_improvement or 0.0
            return (
                f"Retained {sel_label} (QoS score {sel_score_txt}) because {alt_label}'s improvement "
                f"(+{gain:.4f}) is below hysteresis threshold ({decision.hysteresis_threshold:.4f})."
            )
        if action == DecisionAction.RETAINED_COOLDOWN:
            gain = decision.score_improvement or 0.0
            return (
                f"Retained {sel_label} (QoS score {sel_score_txt}) due to active cooldown "
                f"({decision.cooldown_cycles} cycles) despite {alt_label} leading by +{gain:.4f}."
            )
        if action == DecisionAction.QOS_SWITCH:
            gain = decision.score_improvement or 0.0
            return (
                f"Switched from {decision.prior_service_id} to {sel_label} (QoS score {sel_score_txt}, "
                f"gain +{gain:.4f} >= hysteresis {decision.hysteresis_threshold:.4f})."
            )
        if action == DecisionAction.EMERGENCY_RESELECTION:
            prior_reason = ""
            if decision.prior_service_id and decision.prior_service_id in decision.disqualified_services:
                prior_reason = f" Reason: {decision.disqualified_services[decision.prior_service_id].summary}"
            return (
                f"Emergency reselection triggered: prior service {decision.prior_service_id} became ineligible. "
                f"Bypassed hysteresis/cooldown and failed over to {sel_label} (QoS score {sel_score_txt}).{prior_reason}"
            )
        if action == DecisionAction.MANUAL_OVERRIDE_ACTIVE:
            reason_suffix = f" Operator reason: {decision.override_reason}." if decision.override_reason else ""
            return (
                f"Manual override pinned {sel_label} (QoS score {sel_score_txt}, "
                f"margin vs. {alt_label}: {margin_txt}); operational and SLA checks passed.{reason_suffix}"
            )
        if action == DecisionAction.OVERRIDE_REVOKED_FAILOVER:
            return (
                f"Manual override for {decision.prior_service_id} was automatically revoked "
                f"({decision.override_revocation_reason}). Emergency failover selected {sel_label} "
                f"(QoS score {sel_score_txt})."
            )
        return f"Selected {sel_label} with QoS score {sel_score_txt}."
