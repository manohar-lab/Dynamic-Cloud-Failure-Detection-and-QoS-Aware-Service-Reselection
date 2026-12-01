"""Constraint-first QoS recommendation engine with hysteresis, cooldown, and emergency failover."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
import time

from src.qos_evaluator import QoSEvaluator, QoSScoreBreakdown, QoSWeights
from src.service_registry import CloudService, ServiceRegistry
from src.sla_config import DisqualificationRecord, EligibilityReport, SLAConfig


class DecisionAction(str, Enum):
    """Possible outcomes of a recommendation / reselection cycle."""

    INITIAL_SELECTION = "INITIAL_SELECTION"
    RETAINED_BEST = "RETAINED_BEST"
    RETAINED_HYSTERESIS = "RETAINED_HYSTERESIS"
    RETAINED_COOLDOWN = "RETAINED_COOLDOWN"
    QOS_SWITCH = "QOS_SWITCH"
    EMERGENCY_RESELECTION = "EMERGENCY_RESELECTION"
    MANUAL_OVERRIDE_ACTIVE = "MANUAL_OVERRIDE_ACTIVE"
    OVERRIDE_REVOKED_FAILOVER = "OVERRIDE_REVOKED_FAILOVER"
    NO_ELIGIBLE_SERVICE = "NO_ELIGIBLE_SERVICE"


@dataclass(frozen=True)
class RecommendationDecision:
    """Complete deterministic output of a service selection or reselection decision."""

    cycle: int
    category: str
    action: DecisionAction
    mode: str
    prior_service_id: str | None
    selected_service_id: str | None
    selected_breakdown: QoSScoreBreakdown | None
    best_alternative_breakdown: QoSScoreBreakdown | None
    ranked_candidates: list[QoSScoreBreakdown]
    disqualified_services: dict[str, DisqualificationRecord]
    switched: bool
    is_emergency: bool
    hysteresis_threshold: float
    cooldown_cycles: int
    score_improvement: float | None
    hysteresis_bypassed: bool
    cooldown_bypassed: bool
    cooldown_remaining_cycles: int = 0
    override_revoked: bool = False
    override_revocation_reason: str | None = None
    override_reason: str | None = None
    no_eligible_reason: str | None = None


def rank_breakdowns(breakdowns: list[QoSScoreBreakdown]) -> list[QoSScoreBreakdown]:
    """Deterministically rank candidate QoS breakdowns with strict multi-key tie-breaking."""
    return sorted(
        breakdowns,
        key=lambda b: (
            -round(b.total_score, 12),
            b.raw_metrics["latency"],
            b.raw_metrics["cost"],
            -b.raw_metrics["availability"],
            -b.raw_metrics["reliability"],
            b.service_id,
        ),
    )


class RecommendationEngine:
    """Constraint-first QoS-aware recommendation and reselection engine."""

    def __init__(
        self,
        registry: ServiceRegistry,
        evaluator: QoSEvaluator | None = None,
        *,
        hysteresis_threshold: float = 0.05,
        cooldown_cycles: int = 2,
        cooldown_seconds: float = 0.0,
    ) -> None:
        if not math.isfinite(hysteresis_threshold) or hysteresis_threshold < 0.0:
            raise ValueError(f"hysteresis_threshold must be >= 0, got {hysteresis_threshold!r}.")
        if cooldown_cycles < 0:
            raise ValueError(f"cooldown_cycles must be >= 0, got {cooldown_cycles!r}.")
        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0.0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown_seconds!r}.")

        self._registry = registry
        self._evaluator = evaluator if evaluator is not None else QoSEvaluator()
        self.hysteresis_threshold = float(hysteresis_threshold)
        self.cooldown_cycles = int(cooldown_cycles)
        self.cooldown_seconds = float(cooldown_seconds)

        self._lock = threading.RLock()
        self._decision_cycle: int = 0
        self._last_switch_cycle: int | None = None
        self._last_switch_time: float | None = None

    @property
    def decision_cycle(self) -> int:
        with self._lock:
            return self._decision_cycle

    @property
    def last_switch_cycle(self) -> int | None:
        with self._lock:
            return self._last_switch_cycle

    def reset_state(self) -> None:
        """Reset decision cycle counters and switch cooldown tracking."""
        with self._lock:
            self._decision_cycle = 0
            self._last_switch_cycle = None
            self._last_switch_time = None

    def evaluate_candidates(
        self,
        category: str,
        sla_config: SLAConfig,
        weights: QoSWeights | None = None,
    ) -> tuple[EligibilityReport, list[QoSScoreBreakdown]]:
        """Filter candidates by category and SLA constraints, then rank eligible ones."""
        candidates = self._registry.list_services(category=category)
        eligibility = sla_config.filter_candidates(candidates)
        if not eligibility.has_eligible:
            return eligibility, []

        bounds = self._registry.get_baseline_bounds(category)
        scored = self._evaluator.evaluate_many(eligibility.eligible_services, bounds, weights=weights)
        return eligibility, rank_breakdowns(scored)

    def _record_switch(self, cycle: int, now_monotonic: float) -> None:
        self._last_switch_cycle = cycle
        self._last_switch_time = now_monotonic

    def recommend(
        self,
        category: str,
        sla_config: SLAConfig,
        weights: QoSWeights | None = None,
        *,
        active_service_id: str | None = None,
        hysteresis_threshold: float | None = None,
        cooldown_cycles: int | None = None,
        cooldown_seconds: float | None = None,
        now_monotonic: float | None = None,
        force_emergency: bool = False,
    ) -> RecommendationDecision:
        """Select or reselect the optimal eligible service with hysteresis and emergency failover."""
        hyst = self.hysteresis_threshold if hysteresis_threshold is None else float(hysteresis_threshold)
        cd_cycles = self.cooldown_cycles if cooldown_cycles is None else int(cooldown_cycles)
        cd_secs = self.cooldown_seconds if cooldown_seconds is None else float(cooldown_seconds)
        now_t = time.monotonic() if now_monotonic is None else float(now_monotonic)

        if not math.isfinite(hyst) or hyst < 0.0:
            raise ValueError(f"hysteresis_threshold must be non-negative finite, got {hyst!r}.")
        if cd_cycles < 0:
            raise ValueError(f"cooldown_cycles must be >= 0, got {cd_cycles!r}.")

        with self._lock:
            self._decision_cycle += 1
            cycle = self._decision_cycle

            eligibility, ranked = self.evaluate_candidates(category, sla_config, weights=weights)

            if not ranked:
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.NO_ELIGIBLE_SERVICE,
                    mode="AUTOMATIC",
                    prior_service_id=active_service_id,
                    selected_service_id=None,
                    selected_breakdown=None,
                    best_alternative_breakdown=None,
                    ranked_candidates=[],
                    disqualified_services=eligibility.disqualified_services,
                    switched=active_service_id is not None,
                    is_emergency=active_service_id is not None,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=None,
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                    no_eligible_reason=eligibility.no_eligible_reason,
                )

            ranked_by_id = {b.service_id: b for b in ranked}
            best = ranked[0]

            # Case 1: Initial selection (no active service yet)
            if active_service_id is None:
                self._record_switch(cycle, now_t)
                best_alt = ranked[1] if len(ranked) > 1 else None
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.INITIAL_SELECTION,
                    mode="AUTOMATIC",
                    prior_service_id=None,
                    selected_service_id=best.service_id,
                    selected_breakdown=best,
                    best_alternative_breakdown=best_alt,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=True,
                    is_emergency=False,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=None,
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                )

            # Case 2: Active service is unavailable, SLA-violating, missing, or wrong category -> EMERGENCY
            active_bd = ranked_by_id.get(active_service_id)
            if active_bd is None or force_emergency:
                self._record_switch(cycle, now_t)
                best_alt = next((b for b in ranked if b.service_id != best.service_id), None)
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.EMERGENCY_RESELECTION,
                    mode="AUTOMATIC",
                    prior_service_id=active_service_id,
                    selected_service_id=best.service_id,
                    selected_breakdown=best,
                    best_alternative_breakdown=best_alt,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=best.service_id != active_service_id,
                    is_emergency=True,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=None,
                    hysteresis_bypassed=True,
                    cooldown_bypassed=True,
                )

            # Case 3: Active service is already the top-ranked eligible candidate
            if active_bd.service_id == best.service_id:
                best_alt = ranked[1] if len(ranked) > 1 else None
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.RETAINED_BEST,
                    mode="AUTOMATIC",
                    prior_service_id=active_service_id,
                    selected_service_id=active_bd.service_id,
                    selected_breakdown=active_bd,
                    best_alternative_breakdown=best_alt,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=False,
                    is_emergency=False,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=0.0,
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                )

            # Case 4: Active service is eligible, but another candidate scores higher
            improvement = best.total_score - active_bd.total_score

            # Hysteresis gate
            if improvement < hyst - 1e-12:
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.RETAINED_HYSTERESIS,
                    mode="AUTOMATIC",
                    prior_service_id=active_service_id,
                    selected_service_id=active_bd.service_id,
                    selected_breakdown=active_bd,
                    best_alternative_breakdown=best,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=False,
                    is_emergency=False,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=improvement,
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                )

            # Cooldown gate
            cycles_since_switch = (cycle - self._last_switch_cycle) if self._last_switch_cycle is not None else None
            in_cycle_cooldown = cd_cycles > 0 and cycles_since_switch is not None and cycles_since_switch <= cd_cycles
            in_time_cooldown = (
                cd_secs > 0.0 and self._last_switch_time is not None and (now_t - self._last_switch_time) < cd_secs
            )
            remaining_cd = (
                max(0, cd_cycles - cycles_since_switch + 1)
                if (cd_cycles > 0 and cycles_since_switch is not None and cycles_since_switch <= cd_cycles)
                else 0
            )
            if in_cycle_cooldown or in_time_cooldown:
                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.RETAINED_COOLDOWN,
                    mode="AUTOMATIC",
                    prior_service_id=active_service_id,
                    selected_service_id=active_bd.service_id,
                    selected_breakdown=active_bd,
                    best_alternative_breakdown=best,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=False,
                    is_emergency=False,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd_cycles,
                    score_improvement=improvement,
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                    cooldown_remaining_cycles=remaining_cd,
                )

            # Case 5: Normal QoS-aware switch
            self._record_switch(cycle, now_t)
            return RecommendationDecision(
                cycle=cycle,
                category=category,
                action=DecisionAction.QOS_SWITCH,
                mode="AUTOMATIC",
                prior_service_id=active_service_id,
                selected_service_id=best.service_id,
                selected_breakdown=best,
                best_alternative_breakdown=active_bd,
                ranked_candidates=ranked,
                disqualified_services=eligibility.disqualified_services,
                switched=True,
                is_emergency=False,
                hysteresis_threshold=hyst,
                cooldown_cycles=cd_cycles,
                score_improvement=improvement,
                hysteresis_bypassed=False,
                cooldown_bypassed=False,
                cooldown_remaining_cycles=cd_cycles,
            )
