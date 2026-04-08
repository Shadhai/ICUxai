"""Easy ICU task: stabilize basic vitals."""

from __future__ import annotations

from typing import Any, Dict


def initial_state(rng) -> Dict[str, Any]:
    return {
        "vitals": {
            "HR": 112.0 + rng.uniform(-4.0, 4.0),
            "BP": 88.0 + rng.uniform(-5.0, 5.0),
            "SpO2": 91.0 + rng.uniform(-2.0, 2.0),
            "Temp": 37.8 + rng.uniform(-0.2, 0.2),
        },
        "labs": {
            "lactate": 2.4 + rng.uniform(-0.2, 0.2),
            "WBC": 11.5 + rng.uniform(-0.6, 0.6),
            "pH": 7.33 + rng.uniform(-0.02, 0.02),
        },
        "resources": {"icu_beds": 12, "ventilators": 8},
        "survival_probability": 0.74,
        "task": "stabilize_vitals",
        "difficulty": "easy",
    }


def success(state: Dict[str, Any]) -> bool:
    v = state["vitals"]
    return (
        state["alive"]
        and 65 <= v["HR"] <= 105
        and v["BP"] >= 92
        and v["SpO2"] >= 95
        and 36.0 <= v["Temp"] <= 38.2
    )


def score(state: Dict[str, Any]) -> float:
    v = state["vitals"]
    objective = (
        max(0.0, 1.0 - abs(v["HR"] - 85) / 80.0)
        + max(0.0, 1.0 - abs(v["BP"] - 105) / 70.0)
        + max(0.0, 1.0 - abs(v["SpO2"] - 98) / 20.0)
        + state["survival_probability"]
    ) / 4.0
    return max(0.0, min(1.0, objective))
