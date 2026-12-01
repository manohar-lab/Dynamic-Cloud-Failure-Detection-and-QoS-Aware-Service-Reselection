# Dynamic Cloud Failure Detection and QoS-Aware Service Reselection

A deterministic, modular simulation framework and interactive Streamlit dashboard for dynamic cloud service health monitoring, constraint-first SLA enforcement, QoS-aware service ranking, hysteresis/cooldown stabilization, manual override governance, and emergency failover.

## Project Structure

- `app.py` — Streamlit dashboard with SLA/QoS controls, failure injection, manual override, KPIs, Plotly visualizations, ranked candidate tables, and audit logs.
- `src/`
  - `service_registry.py` — `CloudService` model, synthetic Compute/Storage seeding (`SVC-C01` NovaCompute Standard, `SVC-C02` Aether Compute HighPerf, etc.), and immutable baseline reference bounds.
  - `qos_evaluator.py` — Cost/benefit min-max normalization against immutable baseline bounds and weighted utility scoring `Q(s)`.
  - `sla_config.py` — Constraint-first SLA & operational eligibility filtering with structured disqualification reasons and explicit no-eligible-service handling.
  - `failure_simulator.py` — Controlled in-memory fault injection (latency spikes, availability degradation, outages, restoration, global reset).
  - `monitoring_engine.py` — Thread-safe 4-state health monitor (`HEALTHY`, `DEGRADED`, `CRITICAL`, `DOWN`) with cycle tracking and event deduplication.
  - `recommendation_engine.py` — Deterministic ranking, hysteresis & cooldown gating, and immediate emergency reselection.
  - `override_manager.py` — `AUTOMATIC` and `MANUAL_OVERRIDE` governance with automatic SLA/outage revocation.
  - `explainability.py` & `analytics.py` — Score breakdowns, margins, prior-vs-new-vs-alternative comparisons, human-readable rationales, trend tracking, and audit logs.
- `experiments/run_research_experiments.py` — Reproducible benchmarks (`seed=42`, `psutil` profiling) generating CSV outputs under `experiments/`.
- `tests/` — Comprehensive `pytest` suite including unit, integration, boundary/invalid input, override revocation, and Streamlit `AppTest` UI checks.

## Quick Start

```bash
streamlit run app.py
pytest -v
python experiments/run_research_experiments.py
```
