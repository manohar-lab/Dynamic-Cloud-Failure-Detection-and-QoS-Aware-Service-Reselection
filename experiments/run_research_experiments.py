"""Reproducible research benchmark suite (seed=42) with psutil resource profiling."""

from __future__ import annotations

import gc
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.failure_simulator import FailureSimulator
from src.monitoring_engine import MonitoringEngine
from src.qos_evaluator import QoSEvaluator, QoSWeights
from src.recommendation_engine import DecisionAction, RecommendationEngine
from src.service_registry import (
    ServiceCategory,
    ServiceRegistry,
    generate_synthetic_services,
)
from src.sla_config import SLAConfig

SEED: int = 42
OUTPUT_DIR = Path(__file__).resolve().parent


def _apply_deterministic_workload_step(
    registry: ServiceRegistry,
    simulator: FailureSimulator,
    rng: np.random.Generator,
    cycle: int,
    compute_ids: list[str],
) -> None:
    """Apply deterministic telemetry jitter and scheduled fault events for a simulation cycle."""
    simulator.reset_all()
    for sid in compute_ids:
        base = registry.get_baseline_service(sid)
        jitter = float(rng.normal(0.0, 6.0))
        avail_jitter = float(rng.uniform(-0.15, 0.03))
        registry.update_service(
            sid,
            latency=max(5.0, round(base.latency + jitter, 3)),
            availability=min(100.0, max(90.0, round(base.availability + avail_jitter, 4))),
        )

    # Periodic deterministic fault injections
    if 10 <= cycle <= 16:
        simulator.inject_latency_spike("SVC-C02", delta_ms=140.0)
    elif 24 <= cycle <= 29:
        simulator.trigger_outage("SVC-C01")
    elif 38 <= cycle <= 43:
        simulator.degrade_availability("SVC-C02", target_availability_pct=97.8)
    elif 50 <= cycle <= 54:
        simulator.trigger_outage("SVC-C04")


def run_baseline_comparison(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Experiment 1: Compare proposed QoS+Hysteresis strategy against single-metric and static baselines."""
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    reference_weights = QoSWeights(latency=0.30, cost=0.25, availability=0.25, reliability=0.20)
    category = ServiceCategory.COMPUTE.value

    strategies = [
        ("Proposed_QoS_Hysteresis", reference_weights, 0.05, 2, False),
        ("Latency_Greedy", QoSWeights(1.0, 0.0, 0.0, 0.0), 0.0, 0, False),
        ("Cost_Greedy", QoSWeights(0.0, 1.0, 0.0, 0.0), 0.0, 0, False),
        ("Availability_Greedy", QoSWeights(0.0, 0.0, 1.0, 0.0), 0.0, 0, False),
        ("Static_No_Reselection", reference_weights, 0.0, 0, True),
    ]

    total_cycles = 60
    rows = []

    for name, strat_weights, hyst, cd, is_static in strategies:
        rng = np.random.default_rng(SEED)
        registry = ServiceRegistry()
        simulator = FailureSimulator(registry)
        ref_eval = QoSEvaluator(reference_weights)
        strat_eval = QoSEvaluator(strat_weights)
        engine = RecommendationEngine(registry, strat_eval, hysteresis_threshold=hyst, cooldown_cycles=cd)
        bounds = registry.get_baseline_bounds(category)
        compute_ids = [s.service_id for s in registry.list_services(category=category)]

        active_id: str | None = None
        qos_scores: list[float] = []
        latencies: list[float] = []
        costs: list[float] = []
        avails: list[float] = []
        sla_ok = 0
        switches = 0
        emergencies = 0

        t0 = time.perf_counter()
        for cycle in range(1, total_cycles + 1):
            _apply_deterministic_workload_step(registry, simulator, rng, cycle, compute_ids)

            if is_static and active_id is not None:
                # Static strategy sticks to the initial service even under degradation/outage
                chosen_id = active_id
            else:
                decision = engine.recommend(
                    category=category,
                    sla_config=sla,
                    weights=strat_weights,
                    active_service_id=active_id,
                )
                chosen_id = decision.selected_service_id
                if decision.switched and active_id is not None:
                    switches += 1
                if decision.is_emergency:
                    emergencies += 1
                active_id = chosen_id

            if chosen_id is not None:
                svc = registry.get_service(chosen_id)
                compliant = len(sla.check_service(svc)) == 0
                if compliant:
                    sla_ok += 1
                bd = ref_eval.evaluate_service(svc, bounds, weights=reference_weights)
                qos_scores.append(bd.total_score if svc.operational_status == "UP" else 0.0)
                latencies.append(svc.latency)
                costs.append(svc.cost)
                avails.append(svc.availability)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "strategy": name,
                "total_cycles": total_cycles,
                "avg_qos_score": round(float(np.mean(qos_scores)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "avg_cost": round(float(np.mean(costs)), 4),
                "avg_availability_pct": round(float(np.mean(avails)), 4),
                "sla_compliance_rate_pct": round((sla_ok / total_cycles) * 100.0, 2),
                "total_switches": switches,
                "emergency_failovers": emergencies,
                "execution_time_ms": round(elapsed_ms, 3),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "baseline_comparison.csv", index=False)
    return df


def run_hysteresis_flapping_experiment(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Experiment 2: Measure switch flapping reduction across hysteresis thresholds and cooldowns."""
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    weights = QoSWeights(latency=0.30, cost=0.25, availability=0.25, reliability=0.20)
    category = ServiceCategory.COMPUTE.value
    thresholds = [0.00, 0.02, 0.05, 0.08, 0.10, 0.15]
    cooldowns = [0, 2]
    total_cycles = 100

    rows = []
    baseline_zero_switches: int | None = None

    for cd in cooldowns:
        for hyst in thresholds:
            rng = np.random.default_rng(SEED)
            registry = ServiceRegistry()
            evaluator = QoSEvaluator(weights)
            engine = RecommendationEngine(registry, evaluator, hysteresis_threshold=hyst, cooldown_cycles=cd)
            compute_ids = [s.service_id for s in registry.list_services(category=category)]

            active_id: str | None = None
            prev_active: str | None = None
            seen_history: list[str] = []
            switches = 0
            flapping = 0
            hyst_retentions = 0
            cd_retentions = 0
            scores: list[float] = []

            for cycle in range(1, total_cycles + 1):
                registry.reset_all()
                # Oscillating perturbation around the crossover point to induce potential ping-pong flapping
                osc = 6.5 * np.sin(cycle * 0.9) + 2.0 * np.cos(cycle * 1.7)
                base_c1 = registry.get_baseline_service("SVC-C01")
                base_c2 = registry.get_baseline_service("SVC-C02")
                registry.update_service(
                    "SVC-C01",
                    latency=max(5.0, round(base_c1.latency - 10.0 - osc + float(rng.normal(0.0, 2.0)), 3)),
                )
                registry.update_service(
                    "SVC-C02",
                    latency=max(5.0, round(base_c2.latency + 10.0 + osc + float(rng.normal(0.0, 2.0)), 3)),
                )
                for sid in compute_ids:
                    if sid not in ("SVC-C01", "SVC-C02"):
                        b = registry.get_baseline_service(sid)
                        registry.update_service(sid, latency=max(5.0, round(b.latency + float(rng.normal(0.0, 2.5)), 3)))

                decision = engine.recommend(
                    category=category,
                    sla_config=sla,
                    weights=weights,
                    active_service_id=active_id,
                )
                if active_id is not None and decision.switched:
                    switches += 1
                    if len(seen_history) >= 2 and decision.selected_service_id == seen_history[-2]:
                        flapping += 1
                if decision.action == DecisionAction.RETAINED_HYSTERESIS:
                    hyst_retentions += 1
                elif decision.action == DecisionAction.RETAINED_COOLDOWN:
                    cd_retentions += 1

                if decision.selected_service_id is not None:
                    if prev_active != decision.selected_service_id:
                        seen_history.append(decision.selected_service_id)
                        prev_active = decision.selected_service_id
                    active_id = decision.selected_service_id
                if decision.selected_breakdown is not None:
                    scores.append(decision.selected_breakdown.total_score)

            if hyst == 0.0 and cd == 0:
                baseline_zero_switches = max(1, switches)

            reduction_pct = (
                ((baseline_zero_switches - switches) / baseline_zero_switches) * 100.0
                if baseline_zero_switches
                else 0.0
            )
            rows.append(
                {
                    "hysteresis_threshold": hyst,
                    "cooldown_cycles": cd,
                    "total_cycles": total_cycles,
                    "total_switches": switches,
                    "flapping_switches": flapping,
                    "hysteresis_retentions": hyst_retentions,
                    "cooldown_retentions": cd_retentions,
                    "avg_qos_score": round(float(np.mean(scores)), 4),
                    "switch_reduction_pct": round(reduction_pct, 2),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "hysteresis_flapping_results.csv", index=False)
    return df


def run_latency_degradation_experiment(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Experiment 3: Track QoS score, health state, and failover across progressive latency degradation."""
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    weights = QoSWeights(latency=0.30, cost=0.25, availability=0.25, reliability=0.20)
    category = ServiceCategory.COMPUTE.value

    registry = ServiceRegistry()
    simulator = FailureSimulator(registry)
    monitor = MonitoringEngine(registry, sla)
    evaluator = QoSEvaluator(weights)
    engine = RecommendationEngine(registry, evaluator, hysteresis_threshold=0.05, cooldown_cycles=0)
    bounds = registry.get_baseline_bounds(category)

    # Initial selection establishes SVC-C02 as active service
    init_decision = engine.recommend(category=category, sla_config=sla, weights=weights, active_service_id=None)
    target_id = init_decision.selected_service_id or "SVC-C02"
    active_id = target_id

    rows = []
    for step, delta_ms in enumerate(range(0, 210, 10)):
        simulator.restore_service(target_id)
        if delta_ms > 0:
            simulator.inject_latency_spike(target_id, delta_ms=float(delta_ms))

        snapshot = monitor.assess_once(sla)
        target_svc = registry.get_service(target_id)
        target_bd = evaluator.evaluate_service(target_svc, bounds, weights=weights)
        target_sla_ok = len(sla.check_service(target_svc)) == 0

        decision = engine.recommend(
            category=category,
            sla_config=sla,
            weights=weights,
            active_service_id=active_id,
        )
        active_id = decision.selected_service_id or active_id

        rows.append(
            {
                "step": step,
                "injected_delta_ms": delta_ms,
                "target_service_id": target_id,
                "target_latency_ms": round(target_svc.latency, 2),
                "target_normalized_latency": round(target_bd.normalized_scores["latency"], 4),
                "target_qos_score": round(target_bd.total_score, 4),
                "target_health_state": snapshot.states[target_id].value,
                "target_sla_compliant": target_sla_ok,
                "selected_service_id": decision.selected_service_id,
                "selected_qos_score": round(decision.selected_breakdown.total_score, 4)
                if decision.selected_breakdown
                else None,
                "decision_action": decision.action.value,
                "is_emergency": decision.is_emergency,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "latency_degradation_results.csv", index=False)
    return df


def run_scalability_experiment(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Experiment 4: Profile latency, throughput, and psutil RSS memory from 10 to 1,000 services."""
    sizes = [10, 25, 50, 100, 250, 500, 1000]
    sla = SLAConfig(max_latency_ms=150.0, min_availability_pct=99.0, min_reliability_pct=99.0)
    weights = QoSWeights(latency=0.30, cost=0.25, availability=0.25, reliability=0.20)
    process = psutil.Process(os.getpid())
    eval_cycles = 20

    rows = []
    for n in sizes:
        gc.collect()
        rss_before_mb = process.memory_info().rss / (1024 * 1024)

        services = generate_synthetic_services(n, seed=SEED)
        registry = ServiceRegistry(services)
        monitor = MonitoringEngine(registry, sla)
        evaluator = QoSEvaluator(weights)
        engine = RecommendationEngine(registry, evaluator, hysteresis_threshold=0.05, cooldown_cycles=2)

        active_id: str | None = None
        t0 = time.perf_counter()
        for _ in range(eval_cycles):
            monitor.assess_once(sla)
            decision = engine.recommend(
                category=ServiceCategory.COMPUTE.value,
                sla_config=sla,
                weights=weights,
                active_service_id=active_id,
            )
            active_id = decision.selected_service_id
        total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_cycle_ms = total_elapsed_ms / eval_cycles
        throughput_svc_per_sec = (n * eval_cycles) / (total_elapsed_ms / 1000.0)

        rss_after_mb = process.memory_info().rss / (1024 * 1024)
        rows.append(
            {
                "registry_size": n,
                "cycles_profiled": eval_cycles,
                "avg_cycle_time_ms": round(avg_cycle_ms, 4),
                "total_elapsed_ms": round(total_elapsed_ms, 3),
                "throughput_services_per_sec": round(throughput_svc_per_sec, 1),
                "rss_before_mb": round(rss_before_mb, 3),
                "rss_after_mb": round(rss_after_mb, 3),
                "rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 3),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "scalability_results.csv", index=False)
    return df


def main() -> None:
    """Run all four deterministic research experiments and export CSV files."""
    random.seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_base = run_baseline_comparison(OUTPUT_DIR)
    df_hyst = run_hysteresis_flapping_experiment(OUTPUT_DIR)
    df_lat = run_latency_degradation_experiment(OUTPUT_DIR)
    df_scale = run_scalability_experiment(OUTPUT_DIR)

    print("Exported baseline_comparison.csv:", df_base.shape)
    print("Exported hysteresis_flapping_results.csv:", df_hyst.shape)
    print("Exported latency_degradation_results.csv:", df_lat.shape)
    print("Exported scalability_results.csv:", df_scale.shape)


if __name__ == "__main__":
    main()
