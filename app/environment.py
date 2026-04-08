"""OpenEnv-compatible ICU environment controller."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

from app.action_handler import ActionHandler
from app.models import ActionType
from app.reward_engine import RewardEngine
from app.state_manager import StateManager
from app.transition_engine import TransitionEngine
from tasks import easy, hard, medium

logger = logging.getLogger(__name__)

DOCTOR_REGISTRY: Dict[str, Dict[str, str]] = {
    "dr_aditi": {
        "doctor_id": "dr_aditi",
        "doctor_name": "Dr. Aditi Rao",
        "specialty": "Critical Care",
        "experience_level": "expert",
    },
    "dr_kabir": {
        "doctor_id": "dr_kabir",
        "doctor_name": "Dr. Kabir Sen",
        "specialty": "Pulmonology",
        "experience_level": "senior",
    },
    "dr_meera": {
        "doctor_id": "dr_meera",
        "doctor_name": "Dr. Meera Iqbal",
        "specialty": "Infectious Disease",
        "experience_level": "senior",
    },
    "dr_omar": {
        "doctor_id": "dr_omar",
        "doctor_name": "Dr. Omar Khan",
        "specialty": "Emergency Medicine",
        "experience_level": "standard",
    },
}

TASK_REGISTRY = {
    "easy": easy,
    "medium": medium,
    "hard": hard,
}


class ICUEnvironment:
    def __init__(self, seed: Optional[int] = 42, max_steps: int = 30) -> None:
        self.state_manager = StateManager(seed=seed)
        self.action_handler = ActionHandler()
        self.transition_engine = TransitionEngine()
        self.reward_engine = RewardEngine()
        self.max_steps = max_steps
        self.episode_id = ""
        self.task_name = "easy"
        self.current_task_module = TASK_REGISTRY[self.task_name]

    def _apply_doctor_profile(self, state: Dict[str, Any], profile: Dict[str, str], apply_bonus: bool = True) -> Dict[str, Any]:
        state["care_team"] = dict(profile)
        if apply_bonus:
            if profile["experience_level"] == "expert":
                state["survival_probability"] = min(1.0, state["survival_probability"] + 0.03)
            elif profile["experience_level"] == "senior":
                state["survival_probability"] = min(1.0, state["survival_probability"] + 0.02)
            else:
                state["survival_probability"] = min(1.0, state["survival_probability"] + 0.01)
        return state

    def _critical_reason(self, state: Dict[str, Any]) -> Optional[str]:
        vitals = state["vitals"]
        labs = state["labs"]
        flags = state["flags"]
        if not state.get("alive", True):
            return "patient_death_risk"
        if flags.get("cardiac_arrest", False):
            return "cardiac_arrest"
        if vitals["SpO2"] < 86.0:
            return "severe_hypoxemia"
        if vitals["BP"] < 70.0:
            return "severe_hypotension"
        if flags.get("infection", False) and (vitals["Temp"] > 39.2 or labs["WBC"] > 16.0):
            return "severe_infection"
        if state["survival_probability"] < 0.35:
            return "low_survival_probability"
        return None

    def _doctor_for_reason(self, reason: str) -> str:
        mapping = {
            "severe_hypoxemia": "dr_kabir",
            "cardiac_arrest": "dr_aditi",
            "severe_hypotension": "dr_aditi",
            "severe_infection": "dr_meera",
            "low_survival_probability": "dr_aditi",
            "patient_death_risk": "dr_aditi",
        }
        return mapping.get(reason, "dr_omar")

    def _auto_assign_doctor_if_critical(self, state: Dict[str, Any]) -> Dict[str, Any]:
        reason = self._critical_reason(state)
        state["flags"]["auto_doctor_assigned"] = False
        if not reason:
            return {"state": state, "auto_assigned": False, "reason": ""}

        recommended = self._doctor_for_reason(reason)
        current = state.get("care_team", {}).get("doctor_id", "unassigned")
        changed = current != recommended
        if changed:
            state = self._apply_doctor_profile(state, DOCTOR_REGISTRY[recommended], apply_bonus=False)
            state["flags"]["auto_doctor_assigned"] = True
            logger.debug("Auto-assigned doctor=%s due to %s", recommended, reason)
        return {
            "state": state,
            "auto_assigned": changed,
            "reason": reason,
            "doctor_id": state["care_team"]["doctor_id"],
            "doctor_name": state["care_team"]["doctor_name"],
        }

    def reset(self, task: str = "easy", seed: Optional[int] = None) -> Dict[str, Any]:
        if task not in TASK_REGISTRY:
            raise ValueError(f"Unknown task '{task}'.")
        if seed is not None:
            self.state_manager.reseed(seed)
        self.task_name = task
        self.current_task_module = TASK_REGISTRY[task]
        self.episode_id = str(uuid.uuid4())
        initial = self.current_task_module.initial_state(self.state_manager.rng)
        state = self.state_manager.initialize(initial, max_steps=self.max_steps)
        logger.debug("Environment reset: episode_id=%s task=%s", self.episode_id, task)
        return {"episode_id": self.episode_id, "state": state}

    def step(self, action: ActionType) -> Dict[str, Any]:
        state = self.state_manager.snapshot()
        if not state:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        prev_state = self.state_manager.snapshot()
        state, action_info = self.action_handler.apply(state, action)
        state = self.transition_engine.apply(state, self.state_manager.rng)
        auto_assignment = self._auto_assign_doctor_if_critical(state)
        state = auto_assignment["state"]
        self.state_manager.update(state)
        self.state_manager.increment_step()
        state = self.state_manager.snapshot()

        done = (
            not state["alive"]
            or state["step"] >= state["max_steps"]
            or self.current_task_module.success(state)
        )
        reward = self.reward_engine.compute(prev_state, state, action_info)
        final_score = self.current_task_module.score(state) if done else None
        info: Dict[str, Any] = {
            "episode_id": self.episode_id,
            "task": self.task_name,
            "success": self.current_task_module.success(state),
            "action_info": action_info,
            "auto_assignment": {
                "triggered": auto_assignment.get("auto_assigned", False),
                "reason": auto_assignment.get("reason", ""),
                "doctor_id": auto_assignment.get("doctor_id", state["care_team"]["doctor_id"]),
                "doctor_name": auto_assignment.get("doctor_name", state["care_team"]["doctor_name"]),
            },
            "final_score": final_score,
        }
        logger.debug(
            "Transition: step=%s action=%s reward=%.4f done=%s survival=%.3f",
            state["step"],
            action.value,
            reward,
            done,
            state["survival_probability"],
        )
        return {"state": state, "reward": reward, "done": done, "info": info}

    def state(self) -> Dict[str, Any]:
        state = self.state_manager.snapshot()
        if not state:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return {"state": state}

    def assign_doctor(self, doctor_id: str) -> Dict[str, Any]:
        state = self.state_manager.snapshot()
        if not state:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if doctor_id not in DOCTOR_REGISTRY:
            raise ValueError(f"Unknown doctor '{doctor_id}'.")
        profile = dict(DOCTOR_REGISTRY[doctor_id])
        state = self._apply_doctor_profile(state, profile, apply_bonus=True)

        self.state_manager.update(state)
        return {"state": self.state_manager.snapshot(), "assigned_doctor": profile}
