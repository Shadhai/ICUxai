"""State lifecycle and deterministic initialization for ICU tasks."""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, Optional


class StateManager:
    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed if seed is not None else 42)
        self._seed = seed if seed is not None else 42
        self._state: Dict[str, Any] = {}

    @property
    def rng(self) -> random.Random:
        return self._rng

    def reseed(self, seed: Optional[int] = None) -> None:
        self._seed = seed if seed is not None else self._seed
        self._rng.seed(self._seed)

    def initialize(self, initial_state: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
        state = copy.deepcopy(initial_state)
        state["step"] = 0
        state["max_steps"] = max_steps
        state.setdefault("alive", True)
        state.setdefault("flags", {})
        state.setdefault("care_team", {})
        state["care_team"].setdefault("doctor_id", "unassigned")
        state["care_team"].setdefault("doctor_name", "Unassigned")
        state["care_team"].setdefault("specialty", "General ICU")
        state["care_team"].setdefault("experience_level", "standard")
        state["flags"].setdefault("infection", False)
        state["flags"].setdefault("cardiac_arrest", False)
        state["flags"].setdefault("labs_pending", False)
        state["flags"].setdefault("harmful_action", False)
        state["flags"].setdefault("invalid_action", False)
        state["flags"].setdefault("escalated", False)
        state["flags"].setdefault("auto_doctor_assigned", False)
        self._state = state
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        return copy.deepcopy(self._state)

    def update(self, state: Dict[str, Any]) -> None:
        self._state = state

    def increment_step(self) -> None:
        self._state["step"] += 1
