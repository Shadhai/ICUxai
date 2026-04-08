"""Explainability utilities for ICU action selection."""

from __future__ import annotations

from typing import Any, Dict

from app.models import ActionType, ExplainabilityTrace


class ExplainabilityModule:
    def build_trace(self, action: ActionType, state: Dict[str, Any]) -> ExplainabilityTrace:
        vitals = state["vitals"]
        if action == ActionType.adjust_ventilator:
            reason = "SpO2 trend indicates oxygenation risk; ventilatory support is prioritized."
            risk = "If not adjusted now, hypoxemia may reduce survival probability rapidly."
            outcome = "SpO2 should improve over the next transition with moderate survival gain."
        elif action == ActionType.administer_drug:
            reason = "Hypotension profile suggests immediate hemodynamic support is needed."
            risk = "Excess dosing could overshoot BP and increase cardiovascular stress."
            outcome = "BP is expected to increase and HR may decrease slightly."
        elif action == ActionType.request_lab:
            reason = "Clinical uncertainty remains around lactate/pH trajectory."
            risk = "Delaying corrective intervention may allow hidden deterioration."
            outcome = "Refreshed lab context improves subsequent intervention precision."
        else:
            reason = "Patient trajectory indicates severe risk and need for higher level intervention."
            risk = "Escalation can consume scarce ICU resources and may limit future options."
            outcome = "Short-term survival probability should improve if resources are available."

        if vitals["BP"] < 70:
            risk += " Critically low BP is an immediate mortality concern."
        if vitals["SpO2"] < 88:
            risk += " Severe desaturation increases risk of organ injury."

        return ExplainabilityTrace(
            decision_reason=reason,
            risk_assessment=risk,
            expected_outcome=outcome,
        )
