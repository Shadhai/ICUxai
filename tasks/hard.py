"""Hard ICU task: crisis management with constrained resources."""

from __future__ import annotations

from typing import Any, Dict


def initial_state(rng) -> Dict[str, Any]:
    return {
        "vitals": {
            "HR": 142.0 + rng.uniform(-6.0, 6.0),
            "BP": 68.0 + rng.uniform(-8.0, 8.0),
            "SpO2": 84.0 + rng.uniform(-3.0, 3.0),
            "Temp": 39.4 + rng.uniform(-0.4, 0.4),
        },
        "labs": {
            "lactate": 5.2 + rng.uniform(-0.4, 0.4),
            "WBC": 18.5 + rng.uniform(-1.2, 1.2),
            "pH": 7.18 + rng.uniform(-0.04, 0.04),
        },
        "resources": {"icu_beds": 2, "ventilators": 1},
        "survival_probability": 0.42,
        "task": "icu_crisis_limited_resources",
        "difficulty": "hard",
        "flags": {"infection": True, "cardiac_arrest": False},
    }


def success(state: Dict[str, Any]) -> bool:
    v = state["vitals"]
    return state["alive"] and v["BP"] >= 85 and v["SpO2"] >= 92 and state["survival_probability"] >= 0.55


def score(state: Dict[str, Any]) -> float:
    v = state["vitals"]
    l = state["labs"]
    resources = state["resources"]["icu_beds"] + state["resources"]["ventilators"]
    resource_eff = max(0.0, min(1.0, resources / 4.0))
    objective = (
        max(0.0, 1.0 - abs(v["BP"] - 95) / 90.0)
        + max(0.0, 1.0 - abs(v["SpO2"] - 96) / 30.0)
        + max(0.0, 1.0 - (l["lactate"] - 1.4) / 8.0)
        + state["survival_probability"]
        + resource_eff
    ) / 5.0
    return max(0.0, min(1.0, objective))
