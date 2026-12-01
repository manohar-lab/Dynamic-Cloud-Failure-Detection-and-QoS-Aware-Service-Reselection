"""Streamlit AppTest UI integration tests for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.override_manager import ControlMode
from src.recommendation_engine import DecisionAction


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _click_button(at: AppTest, label: str) -> None:
    btn = next((b for b in at.button if b.label == label), None)
    assert btn is not None, f"Button '{label}' not found in UI."
    btn.click()


def test_app_initial_render_and_category_switch() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Default Compute category selects SVC-C02
    assert at.session_state["active_service_id"] == "SVC-C02"
    assert at.session_state["last_decision"].action == DecisionAction.INITIAL_SELECTION

    # Switch category to Storage
    cat_box = next(sb for sb in at.selectbox if sb.label == "Service Category")
    cat_box.set_value("Storage")
    at.run()
    assert not at.exception
    assert at.session_state["active_service_id"].startswith("SVC-S")


def test_app_outage_failover_and_global_reset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_service_id"] == "SVC-C02"

    # Fault target defaults to SVC-C01; set it to active SVC-C02 and trigger outage
    fault_box = next(sb for sb in at.selectbox if sb.label == "Target Service for Fault")
    fault_box.set_value("SVC-C02")
    at.run()
    assert not at.exception

    _click_button(at, "Trigger Outage")
    at.run()
    assert not at.exception
    assert at.session_state["last_decision"].action == DecisionAction.EMERGENCY_RESELECTION
    assert at.session_state["active_service_id"] != "SVC-C02"
    assert at.session_state["active_service_id"] is not None

    # Global reset restores SVC-C02 as initial optimal selection
    _click_button(at, "Global Reset to Baseline")
    at.run()
    assert not at.exception
    assert at.session_state["active_service_id"] == "SVC-C02"


def test_app_manual_override_and_auto_revocation_on_outage() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    ov_box = next(sb for sb in at.selectbox if sb.label == "Override Target Service")
    ov_box.set_value("SVC-C05")
    reason_input = next(ti for ti in at.text_input if ti.label == "Override Reason")
    reason_input.set_value("Operator pinned for canary validation")
    at.run()

    _click_button(at, "Apply Override")
    at.run()
    assert not at.exception
    assert at.session_state["override_manager"].mode == ControlMode.MANUAL_OVERRIDE
    assert at.session_state["active_service_id"] == "SVC-C05"
    assert at.session_state["last_decision"].action == DecisionAction.MANUAL_OVERRIDE_ACTIVE
    assert at.session_state["last_decision"].override_reason == "Operator pinned for canary validation"
    assert "Operator pinned for canary validation" in at.session_state["last_explanation"].rationale

    # Trigger outage on pinned SVC-C05 -> override must auto-revoke and fail over
    fault_box = next(sb for sb in at.selectbox if sb.label == "Target Service for Fault")
    fault_box.set_value("SVC-C05")
    at.run()

    _click_button(at, "Trigger Outage")
    at.run()
    assert not at.exception
    assert at.session_state["override_manager"].mode == ControlMode.AUTOMATIC
    assert at.session_state["last_decision"].override_revoked is True
    assert at.session_state["last_decision"].action == DecisionAction.OVERRIDE_REVOKED_FAILOVER
    assert at.session_state["active_service_id"] != "SVC-C05"


def test_app_zero_weights_and_strict_sla_no_eligible_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Set all QoS weight sliders to 0.0 -> equal-weight fallback without error
    for sl in at.slider:
        if sl.label.endswith("Weight"):
            sl.set_value(0.0)
    at.run()
    assert not at.exception
    assert at.session_state["active_service_id"] is not None

    # Tighten Max Allowed Latency below all Compute candidates (10.0 ms < min 18.0 ms)
    lat_slider = next(sl for sl in at.slider if sl.label == "Max Allowed Latency (ms)")
    lat_slider.set_value(10.0)
    at.run()
    assert not at.exception
    assert at.session_state["last_decision"].action == DecisionAction.NO_ELIGIBLE_SERVICE
    assert at.session_state["active_service_id"] is None
