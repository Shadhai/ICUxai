"""Action effects and validation for the ICU simulator."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from app.models import ActionType


class ActionHandler:
    def apply(self, state: Dict[str, Any], action: ActionType) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        info: Dict[str, Any] = {"invalid_action": False, "resource_exhausted": False}
        state["flags"]["harmful_action"] = False
        state["flags"]["invalid_action"] = False

        if not state.get("alive", True):
            info["invalid_action"] = True
            state["flags"]["invalid_action"] = True
            return state, info

        if action == ActionType.administer_drug:
            state["vitals"]["BP"] += 8.0
            state["vitals"]["HR"] -= 4.0
            state["survival_probability"] += 0.04
            if state["vitals"]["BP"] > 150:
                state["flags"]["harmful_action"] = True
                state["survival_probability"] -= 0.05
        elif action == ActionType.adjust_ventilator:
            if state["resources"]["ventilators"] <= 0:
                info["resource_exhausted"] = True
                state["flags"]["invalid_action"] = True
            else:
                state["vitals"]["SpO2"] += 4.0
                state["survival_probability"] += 0.05
        elif action == ActionType.request_lab:
            state["flags"]["labs_pending"] = True
            state["survival_probability"] += 0.01
        elif action == ActionType.escalate_care:
            if state["resources"]["icu_beds"] <= 0:
                info["resource_exhausted"] = True
                state["flags"]["invalid_action"] = True
            else:
                state["resources"]["icu_beds"] -= 1
                state["flags"]["escalated"] = True
                state["survival_probability"] += 0.08
        else:
            info["invalid_action"] = True
            state["flags"]["invalid_action"] = True

        care_team = state.get("care_team", {})
        specialty = care_team.get("specialty", "")
        experience = care_team.get("experience_level", "standard")
        doctor_bonus = 0.0

        # Doctor role influence: clearer treatment quality impact for jury demo.
        if specialty == "Pulmonology" and action == ActionType.adjust_ventilator:
            state["vitals"]["SpO2"] += 1.5
            doctor_bonus += 0.015
        if specialty == "Critical Care" and action in (ActionType.administer_drug, ActionType.escalate_care):
            state["vitals"]["BP"] += 1.5
            doctor_bonus += 0.015
        if specialty == "Infectious Disease" and action == ActionType.request_lab:
            state["labs"]["WBC"] = max(2.0, state["labs"]["WBC"] - 0.4)
            doctor_bonus += 0.012

        if experience == "expert":
            doctor_bonus += 0.01
        elif experience == "senior":
            doctor_bonus += 0.006

        state["survival_probability"] += doctor_bonus
        info["doctor_bonus"] = round(doctor_bonus, 4)
        info["assigned_doctor"] = care_team.get("doctor_name", "Unassigned")
        return state, info
