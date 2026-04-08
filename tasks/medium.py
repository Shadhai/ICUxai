"""Medium ICU task: manage multi-condition patient."""

from __future__ import annotations

from typing import Any, Dict


def initial_state(rng) -> Dict[str, Any]:
    return {
        "vitals": {
            "HR": 125.0 + rng.uniform(-5.0, 5.0),
            "BP": 82.0 + rng.uniform(-6.0, 6.0),
            "SpO2": 88.5 + rng.uniform(-2.0, 2.0),
            "Temp": 38.6 + rng.uniform(-0.3, 0.3),
        },
        "labs": {
            "lactate": 3.6 + rng.uniform(-0.3, 0.3),
            "WBC": 14.5 + rng.uniform(-1.0, 1.0),
            "pH": 7.28 + rng.uniform(-0.03, 0.03),
        },
        "resources": {"icu_beds": 7, "ventilators": 4},
        "survival_probability": 0.60,
        "task": "multi_condition",
        "difficulty": "medium",
    }


def success(state: Dict[str, Any]) -> bool:
    v = state["vitals"]
    l = state["labs"]
    return (
        state["alive"]
        and 70 <= v["HR"] <= 110
        and v["BP"] >= 90
        and v["SpO2"] >= 94
        and l["lactate"] <= 2.2
        and 7.32 <= l["pH"] <= 7.45
    )


def score(state: Dict[str, Any]) -> float:
    v = state["vitals"]
    l = state["labs"]
    objective = (
        max(0.0, 1.0 - abs(v["BP"] - 100) / 80.0)
        + max(0.0, 1.0 - abs(v["SpO2"] - 97) / 25.0)
        + max(0.0, 1.0 - (l["lactate"] - 1.5) / 6.0)
        + max(0.0, 1.0 - abs(l["pH"] - 7.4) / 0.5)
        + state["survival_probability"]
    ) / 5.0
    return max(0.0, min(1.0, objective))
