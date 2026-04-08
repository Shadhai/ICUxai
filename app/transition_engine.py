"""ICU physiological transitions with deterministic + stochastic behavior."""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


class TransitionEngine:
    def apply(self, state: Dict[str, Any], rng) -> Dict[str, Any]:
        vitals = state["vitals"]
        labs = state["labs"]
        flags = state["flags"]

        # Baseline physiological drift.
        vitals["HR"] += rng.uniform(-2.0, 2.0)
        vitals["BP"] += rng.uniform(-3.0, 1.0)
        vitals["Temp"] += rng.uniform(-0.1, 0.2)
        vitals["SpO2"] += rng.uniform(-1.5, 0.5)
        labs["lactate"] += rng.uniform(-0.1, 0.2)
        labs["pH"] += rng.uniform(-0.02, 0.01)

        # SpO2 drops faster without active ventilator care.
        if vitals["SpO2"] < 93.0:
            vitals["SpO2"] -= 1.0
            state["survival_probability"] -= 0.03

        # Random ICU events.
        if not flags["infection"] and rng.random() < 0.08:
            flags["infection"] = True
            logger.debug("Infection event triggered.")

        if flags["infection"]:
            labs["WBC"] += rng.uniform(0.8, 1.8)
            vitals["Temp"] += rng.uniform(0.2, 0.5)
            state["survival_probability"] -= 0.02

        if not flags["cardiac_arrest"] and rng.random() < 0.03:
            flags["cardiac_arrest"] = True
            logger.debug("Cardiac arrest event triggered.")

        if flags["cardiac_arrest"]:
            vitals["BP"] -= rng.uniform(20.0, 35.0)
            vitals["HR"] += rng.uniform(10.0, 20.0)
            state["survival_probability"] -= 0.15

        # Low BP strongly impacts survival probability.
        if vitals["BP"] < 70.0:
            state["survival_probability"] -= 0.08

        # Resolve pending lab requests.
        if flags["labs_pending"]:
            labs["lactate"] += rng.uniform(0.0, 0.3)
            flags["labs_pending"] = False

        vitals["HR"] = _clamp(vitals["HR"], 20.0, 220.0)
        vitals["BP"] = _clamp(vitals["BP"], 30.0, 220.0)
        vitals["SpO2"] = _clamp(vitals["SpO2"], 40.0, 100.0)
        vitals["Temp"] = _clamp(vitals["Temp"], 32.0, 43.0)
        labs["lactate"] = _clamp(labs["lactate"], 0.5, 12.0)
        labs["WBC"] = _clamp(labs["WBC"], 2.0, 45.0)
        labs["pH"] = _clamp(labs["pH"], 6.8, 7.6)
        state["survival_probability"] = _clamp(state["survival_probability"], 0.0, 1.0)

        if state["survival_probability"] <= 0.03 or vitals["SpO2"] <= 55.0 or vitals["BP"] <= 45.0:
            state["alive"] = False

        return state
