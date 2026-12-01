"""Streamlit AppTest UI integration tests for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.override_manager import ControlMode
from src.recommendation_engine import DecisionAction


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_initial_render_and_category_switch() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Initial Compute selection
    assert at.session_state["active_service_id"] == "SVC-C02"
    assert len(at.metric) >= 5

    # Switch category to Storage
    at.selectbox(key="category_select").set_value("Storage").run()
    assert not at.exception
    assert at.session_state["active_category"] == "Storage"
    assert at.session_state["active_service_id"] is not None
    assert at.session_state["active_service_id"].startswith("SVC-S")


def test_streamlit_fault_injection_emergency_failover_and_reset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_service_id"] == "SVC-C02"

    # Target SVC-C02 and trigger outage
    at.selectbox(key="fault_target_select").set_value("SVC-C02 — Aether Compute HighPerf").run()
    at.button(key="fault_outage_btn").click().run()
    assert not at.exception

    decision = at.session_state["last_decision"]
    assert decision.action == DecisionAction.EMERGENCY_RESELECTION
    assert decision.selected_service_id != "SVC-C02"
    assert "SVC-C02" in decision.disqualified_services

    # Global reset restores SVC-C02 as active
    at.button(key="reset_all_btn").click().run()
    assert not at.exception
    assert at.session_state["active_service_id"] == "SVC-C02"


def test_streamlit_manual_override_and_zero_weights_fallback() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Apply manual override to SVC-C05
    at.selectbox(key="override_target_select").set_value("SVC-C05 — Helios Balanced VM").run()
    at.button(key="apply_override_btn").click().run()
    assert not at.exception
    assert at.session_state["override_manager"].mode == ControlMode.MANUAL_OVERRIDE
    assert at.session_state["active_service_id"] == "SVC-C05"

    # Release override
    at.button(key="release_override_btn").click().run()
    assert not at.exception
    assert at.session_state["override_manager"].mode == ControlMode.AUTOMATIC

    # Set all weights to zero -> equal-weight fallback without crashing
    at.slider(key="weight_latency").set_value(0.0)
    at.slider(key="weight_cost").set_value(0.0)
    at.slider(key="weight_availability").set_value(0.0)
    at.slider(key="weight_reliability").set_value(0.0).run()
    assert not at.exception
    assert at.session_state["last_decision"].selected_breakdown.weights_used.latency == 0.25
