"""Episode inference runner with strict logging format and retry logic."""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any, Dict

from agent.policy import PolicyAgent
from app.environment import ICUEnvironment

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def run_episode(task: str, seed: int, max_retries: int = 3) -> Dict[str, Any]:
    env = ICUEnvironment(seed=seed, max_steps=30)
    agent = PolicyAgent()

    reset_payload = env.reset(task=task, seed=seed)
    episode_id = reset_payload["episode_id"]
    state = reset_payload["state"]
    logger.info("[START] episode_id=%s task=%s difficulty=%s", episode_id, state["task"], state["difficulty"])

    done = False
    retries = 0
    last_response: Dict[str, Any] = {}
    while not done:
        try:
            action, trace = agent.decide(state)
            response = env.step(action)
            response["info"]["explainability"] = trace.model_dump()
            state = response["state"]
            done = response["done"]
            logger.info("[STEP] step=%s action=%s reward=%.4f", state["step"], action.value, response["reward"])
            last_response = response
            retries = 0
        except Exception as exc:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(f"Episode failed after retries: {exc}") from exc
            time.sleep(0.3 * retries)

    final_score = last_response["info"].get("final_score", 0.0)
    survival = state["survival_probability"]
    logger.info("[END] final_score=%.4f survival=%.4f", float(final_score), float(survival))
    return last_response


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ICU environment episode inference.")
    parser.add_argument("--task", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_episode(task=args.task, seed=args.seed)
