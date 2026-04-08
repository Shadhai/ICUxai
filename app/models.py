"""Pydantic models and shared constants for the ICU environment API."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ActionType(str, Enum):
    administer_drug = "administer_drug"
    adjust_ventilator = "adjust_ventilator"
    request_lab = "request_lab"
    escalate_care = "escalate_care"


class ExplainabilityTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_reason: str = Field(..., min_length=3)
    risk_assessment: str = Field(..., min_length=3)
    expected_outcome: str = Field(..., min_length=3)


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ActionType


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Literal["easy", "medium", "hard"] = "easy"
    seed: Optional[int] = None


class ICUState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    max_steps: int
    alive: bool
    survival_probability: float
    vitals: Dict[str, float]
    labs: Dict[str, float]
    resources: Dict[str, int]
    flags: Dict[str, bool]
    care_team: Dict[str, str]
    task: str
    difficulty: str


class ResetResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    state: ICUState


class StepResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: ICUState
    reward: float = Field(..., ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any]


class StateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: ICUState


class AutoStepResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ActionType
    explainability: ExplainabilityTrace
    state: ICUState
    reward: float = Field(..., ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any]


class AssignDoctorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_id: Literal["dr_aditi", "dr_kabir", "dr_meera", "dr_omar"]


class AssignDoctorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: ICUState
    assigned_doctor: Dict[str, str]
