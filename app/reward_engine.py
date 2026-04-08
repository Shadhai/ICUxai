"""Reward shaping for multi-objective ICU optimization."""

from __future__ import annotations

from typing import Any, Dict


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


class RewardEngine:
    def compute(self, prev_state: Dict[str, Any], state: Dict[str, Any], action_info: Dict[str, Any]) -> float:
        pv = prev_state["vitals"]
        cv = state["vitals"]
        plabs = prev_state["labs"]
        clabs = state["labs"]

        # Stability improvement.
        prev_instability = (
            abs(pv["HR"] - 90) / 140.0
            + abs(pv["BP"] - 100) / 120.0
            + abs(pv["SpO2"] - 98) / 60.0
            + abs(plabs["pH"] - 7.4) / 1.0
        ) / 4.0
        curr_instability = (
            abs(cv["HR"] - 90) / 140.0
            + abs(cv["BP"] - 100) / 120.0
            + abs(cv["SpO2"] - 98) / 60.0
            + abs(clabs["pH"] - 7.4) / 1.0
        ) / 4.0
        stability_gain = _bounded(0.5 + (prev_instability - curr_instability))

        # Survival objective.
        survival_component = _bounded(state["survival_probability"])

        # Resource efficiency objective.
        total_resources = state["resources"]["icu_beds"] + state["resources"]["ventilators"]
        resource_component = _bounded(total_resources / 20.0)

        # Harm / invalid penalties.
        harmful_penalty = 0.15 if state["flags"].get("harmful_action", False) else 0.0
        invalid_penalty = 0.2 if action_info.get("invalid_action", False) or state["flags"].get("invalid_action", False) else 0.0
        death_penalty = 0.5 if not state.get("alive", True) else 0.0

        raw_reward = 0.45 * stability_gain + 0.35 * survival_component + 0.20 * resource_component
        normalized = _bounded(raw_reward - harmful_penalty - invalid_penalty - death_penalty)
        return normalized
