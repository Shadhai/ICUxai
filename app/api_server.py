"""FastAPI app exposing OpenEnv-compatible ICU endpoints."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from agent.policy import PolicyAgent
from app.environment import DOCTOR_REGISTRY, ICUEnvironment
from app.models import (
    AssignDoctorRequest,
    AssignDoctorResponse,
    AutoStepResponse,
    ResetRequest,
    ResetResponse,
    StateResponse,
    StepRequest,
    StepResponse,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(title="AI-Powered ICU Monitoring Environment", version="1.0.0")
env = ICUEnvironment(seed=42, max_steps=30)
policy_agent = PolicyAgent()
UI_PATH = Path(__file__).resolve().parent / "ui" / "index.html"


@app.get("/")
def root() -> dict:
    return {
        "message": "ICU Monitoring API is running.",
        "dashboard": "/app",
        "docs": "/docs",
        "endpoints": ["/reset", "/step", "/state", "/auto_step", "/assign_doctor", "/doctors"],
    }


@app.get("/app", include_in_schema=False)
def dashboard() -> FileResponse:
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(UI_PATH)


@app.post("/reset", response_model=ResetResponse)
def reset(request: ResetRequest) -> ResetResponse:
    try:
        payload = env.reset(task=request.task, seed=request.seed)
        return ResetResponse(**payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/step", response_model=StepResponse)
def step(request: StepRequest) -> StepResponse:
    try:
        payload = env.step(request.action)
        return StepResponse(**payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/state", response_model=StateResponse)
def state() -> StateResponse:
    try:
        payload = env.state()
        return StateResponse(**payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/auto_step", response_model=AutoStepResponse)
def auto_step() -> AutoStepResponse:
    try:
        current_state = env.state()["state"]
        action, trace = policy_agent.decide(current_state)
        payload = env.step(action)
        payload["info"]["policy"] = {
            "llm_enabled": policy_agent.use_llm,
            "llm_disabled_reason": getattr(policy_agent, "_llm_disabled_reason", ""),
        }
        return AutoStepResponse(
            action=action,
            explainability=trace,
            state=payload["state"],
            reward=payload["reward"],
            done=payload["done"],
            info=payload["info"],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/doctors")
def doctors() -> dict:
    return {"doctors": list(DOCTOR_REGISTRY.values())}


@app.post("/assign_doctor", response_model=AssignDoctorResponse)
def assign_doctor(request: AssignDoctorRequest) -> AssignDoctorResponse:
    try:
        payload = env.assign_doctor(request.doctor_id)
        return AssignDoctorResponse(**payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
