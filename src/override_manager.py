"""Manual override validation, state management, and automatic SLA/outage revocation."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from enum import Enum

from src.qos_evaluator import QoSWeights
from src.recommendation_engine import (
    DecisionAction,
    RecommendationDecision,
    RecommendationEngine,
)
from src.service_registry import ServiceRegistry
from src.sla_config import SLAConfig


class ControlMode(str, Enum):
    """Active control mode for service selection."""

    AUTOMATIC = "AUTOMATIC"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


@dataclass(frozen=True)
class OverrideValidationResult:
    """Outcome of validating or applying a manual override request."""

    accepted: bool
    mode: ControlMode
    target_service_id: str | None
    reasons: tuple[str, ...] = ()


class OverrideManager:
    """Manages AUTOMATIC vs MANUAL_OVERRIDE modes with automatic safety revocation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._mode: ControlMode = ControlMode.AUTOMATIC
        self._manual_service_id: str | None = None
        self._manual_category: str | None = None
        self._manual_reason: str | None = None

    @property
    def mode(self) -> ControlMode:
        with self._lock:
            return self._mode

    @property
    def manual_service_id(self) -> str | None:
        with self._lock:
            return self._manual_service_id

    @property
    def manual_category(self) -> str | None:
        with self._lock:
            return self._manual_category

    @property
    def manual_reason(self) -> str | None:
        with self._lock:
            return self._manual_reason

    def validate_target(
        self,
        target_service_id: str | None,
        category: str,
        registry: ServiceRegistry,
        sla_config: SLAConfig,
    ) -> list[str]:
        """Validate target existence, category match, operational state, and SLA compliance."""
        if not target_service_id or not registry.has_service(target_service_id):
            return [f"Target service '{target_service_id}' does not exist in the service registry."]

        svc = registry.get_service(target_service_id)
        errors: list[str] = []
        if svc.category != category:
            errors.append(
                f"Service '{target_service_id}' belongs to category '{svc.category}', expected '{category}'."
            )

        sla_reasons = sla_config.check_service(svc)
        errors.extend(r.message for r in sla_reasons)
        return errors

    def request_manual_override(
        self,
        target_service_id: str,
        category: str,
        registry: ServiceRegistry,
        sla_config: SLAConfig,
        reason: str = "",
    ) -> OverrideValidationResult:
        """Attempt to switch to MANUAL_OVERRIDE for a validated candidate service."""
        with self._lock:
            errors = self.validate_target(target_service_id, category, registry, sla_config)
            if errors:
                return OverrideValidationResult(
                    accepted=False,
                    mode=self._mode,
                    target_service_id=self._manual_service_id,
                    reasons=tuple(errors),
                )

            cleaned_reason = reason.strip() if isinstance(reason, str) else ""
            self._mode = ControlMode.MANUAL_OVERRIDE
            self._manual_service_id = target_service_id
            self._manual_category = category
            self._manual_reason = cleaned_reason or None
            detail = (
                f"Manual override activated for '{target_service_id}' ({category})"
                + (f": {cleaned_reason}" if cleaned_reason else ".")
            )
            return OverrideValidationResult(
                accepted=True,
                mode=self._mode,
                target_service_id=self._manual_service_id,
                reasons=(detail,),
            )

    def release_manual_override(self) -> OverrideValidationResult:
        """Return control back to AUTOMATIC mode."""
        with self._lock:
            self._mode = ControlMode.AUTOMATIC
            self._manual_service_id = None
            self._manual_category = None
            self._manual_reason = None
            return OverrideValidationResult(
                accepted=True,
                mode=self._mode,
                target_service_id=None,
                reasons=("Control mode returned to AUTOMATIC.",),
            )

    def evaluate(
        self,
        engine: RecommendationEngine,
        registry: ServiceRegistry,
        category: str,
        sla_config: SLAConfig,
        weights: QoSWeights | None = None,
        *,
        active_service_id: str | None = None,
        hysteresis_threshold: float | None = None,
        cooldown_cycles: int | None = None,
        cooldown_seconds: float | None = None,
        now_monotonic: float | None = None,
    ) -> RecommendationDecision:
        """Execute decision cycle respecting MANUAL_OVERRIDE or auto-revoking on SLA/outage violation."""
        with self._lock:
            if self._mode == ControlMode.AUTOMATIC:
                return engine.recommend(
                    category=category,
                    sla_config=sla_config,
                    weights=weights,
                    active_service_id=active_service_id,
                    hysteresis_threshold=hysteresis_threshold,
                    cooldown_cycles=cooldown_cycles,
                    cooldown_seconds=cooldown_seconds,
                    now_monotonic=now_monotonic,
                )

            pinned_id = self._manual_service_id
            validation_errors = self.validate_target(pinned_id, category, registry, sla_config)

            if not validation_errors and pinned_id is not None:
                # Manual override remains valid: keep pinned service while producing full ranked comparison.
                with engine._lock:
                    engine._decision_cycle += 1
                    cycle = engine._decision_cycle

                eligibility, ranked = engine.evaluate_candidates(category, sla_config, weights=weights)
                ranked_by_id = {b.service_id: b for b in ranked}
                selected_bd = ranked_by_id.get(pinned_id)
                best_alt = next((b for b in ranked if b.service_id != pinned_id), None)
                hyst = engine.hysteresis_threshold if hysteresis_threshold is None else float(hysteresis_threshold)
                cd = engine.cooldown_cycles if cooldown_cycles is None else int(cooldown_cycles)

                return RecommendationDecision(
                    cycle=cycle,
                    category=category,
                    action=DecisionAction.MANUAL_OVERRIDE_ACTIVE,
                    mode=ControlMode.MANUAL_OVERRIDE.value,
                    prior_service_id=active_service_id,
                    selected_service_id=pinned_id,
                    selected_breakdown=selected_bd,
                    best_alternative_breakdown=best_alt,
                    ranked_candidates=ranked,
                    disqualified_services=eligibility.disqualified_services,
                    switched=active_service_id != pinned_id,
                    is_emergency=False,
                    hysteresis_threshold=hyst,
                    cooldown_cycles=cd,
                    score_improvement=(
                        (best_alt.total_score - selected_bd.total_score)
                        if (best_alt is not None and selected_bd is not None)
                        else 0.0
                    ),
                    hysteresis_bypassed=False,
                    cooldown_bypassed=False,
                    override_reason=self._manual_reason,
                )

            # Manual override is no longer valid -> revoke and perform immediate emergency failover!
            revocation_reason = "; ".join(validation_errors)
            self._mode = ControlMode.AUTOMATIC
            self._manual_service_id = None
            self._manual_category = None
            self._manual_reason = None

            failover_decision = engine.recommend(
                category=category,
                sla_config=sla_config,
                weights=weights,
                active_service_id=pinned_id,
                hysteresis_threshold=hysteresis_threshold,
                cooldown_cycles=cooldown_cycles,
                cooldown_seconds=cooldown_seconds,
                now_monotonic=now_monotonic,
                force_emergency=True,
            )

            final_action = (
                DecisionAction.OVERRIDE_REVOKED_FAILOVER
                if failover_decision.selected_service_id is not None
                else DecisionAction.NO_ELIGIBLE_SERVICE
            )
            return replace(
                failover_decision,
                action=final_action,
                mode=ControlMode.AUTOMATIC.value,
                prior_service_id=pinned_id,
                is_emergency=True,
                override_revoked=True,
                override_revocation_reason=revocation_reason,
            )
