"""Policy module that combines deterministic heuristic RL with optional LLM reasoning."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Tuple

from openai import OpenAI

from agent.xai_module import ExplainabilityModule
from app.models import ActionType, ExplainabilityTrace

logger = logging.getLogger(__name__)


class PolicyAgent:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.use_llm = bool(os.getenv("OPENAI_API_KEY"))
        self.client = OpenAI(max_retries=0, timeout=10.0) if self.use_llm else None
        self.xai = ExplainabilityModule()
        self._llm_disabled_reason = ""

    def _heuristic_action(self, state: Dict[str, Any]) -> ActionType:
        v = state["vitals"]
        l = state["labs"]
        resources = state["resources"]

        if v["SpO2"] < 92 and resources["ventilators"] > 0:
            return ActionType.adjust_ventilator
        if v["BP"] < 85:
            return ActionType.administer_drug
        if l["lactate"] > 3.0 or l["pH"] < 7.25:
            return ActionType.escalate_care if resources["icu_beds"] > 0 else ActionType.administer_drug
        if state["flags"].get("infection", False):
            return ActionType.request_lab
        return ActionType.administer_drug

    def _llm_action(self, state: Dict[str, Any], fallback: ActionType) -> ActionType:
        assert self.client is not None
        prompt = {
            "instructions": "Pick one ICU action. Respond ONLY JSON: {'action': '<allowed_action>'}.",
            "allowed_actions": [a.value for a in ActionType],
            "state": state,
        }
        if hasattr(self.client, "responses"):
            response = self.client.responses.create(
                model=self.model_name,
                input=[{"role": "user", "content": json.dumps(prompt)}],
                temperature=0.0,
                max_output_tokens=80,
            )
            text = response.output_text.strip()
        else:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": json.dumps(prompt)}],
                temperature=0.0,
                max_tokens=80,
            )
            text = (response.choices[0].message.content or "").strip()
        try:
            payload = json.loads(text)
            candidate = payload.get("action", fallback.value)
            return ActionType(candidate)
        except Exception:
            logger.warning("Falling back to heuristic action due to parse error.")
            return fallback

    def decide(self, state: Dict[str, Any]) -> Tuple[ActionType, ExplainabilityTrace]:
        action = self._heuristic_action(state)
        if self.use_llm:
            try:
                action = self._llm_action(state, fallback=action)
            except Exception as exc:
                msg = str(exc)
                if "insufficient_quota" in msg or "429" in msg:
                    self.use_llm = False
                    self._llm_disabled_reason = "quota_or_rate_limit"
                logger.warning("LLM policy failed, using heuristic: %s", exc)
        trace = self.xai.build_trace(action, state)
        return action, trace
