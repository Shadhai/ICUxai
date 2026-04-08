# AI-Powered ICU Patient Monitoring & Intervention Environment

## Problem Statement
ICU decision support is difficult because patient physiology changes rapidly, resources are limited, and interventions carry risk. This project provides a realistic, reproducible simulation environment for testing intelligent intervention policies that combine reinforcement learning style control with LLM-guided clinical reasoning and transparent explainability traces.

## Architecture
```text
+---------------------------- Deployment Layer ----------------------------+
| Docker + Hugging Face Spaces                                            |
|  exposes REST API: POST /reset, POST /step, GET /state                 |
+-----------------------------------+-------------------------------------+
                                    |
+---------------------------- API Layer -----------------------------------+
| FastAPI + Pydantic strict schemas (OpenEnv-compatible contracts)        |
+-----------------------------------+-------------------------------------+
                                    |
+---------------------------- Agent Layer ---------------------------------+
| PolicyAgent: deterministic baseline + optional OpenAI reasoning         |
| ExplainabilityModule: decision_reason, risk_assessment, expected_outcome|
+-----------------------------------+-------------------------------------+
                                    |
+---------------------------- OpenEnv Core --------------------------------+
| ICUEnvironment Controller (reset/step/state, episode lifecycle)         |
| StateManager | ActionHandler | TransitionEngine | RewardEngine          |
+-----------------------------------+-------------------------------------+
                                    |
+---------------------------- Task Module ---------------------------------+
| easy (stabilize vitals), medium (multi-condition), hard (ICU crisis)   |
| each provides: initial state, success condition, scoring function       |
+---------------------------------------------------------------------------+
```

## Features
- Deterministic baseline policy with optional LLM-enhanced decisions.
- Explainability for every action: decision rationale, risk, and expected outcome.
- Realistic ICU effects:
  - SpO2 degradation without adequate ventilator management
  - Infection events raising WBC and temperature
  - Low BP reducing survival probability
- Edge-case safety handling:
  - Invalid actions
  - Resource exhaustion
  - Patient death and terminal episodes
- Multi-objective normalized reward in `[0, 1]`:
  - Stability improvement
  - Survival probability
  - Resource efficiency
  - Harmful/invalid action penalties
- CPU-friendly runtime with deterministic seed support.

## Project Structure
```text
project/
├── app/
│   ├── api_server.py
│   ├── environment.py
│   ├── state_manager.py
│   ├── reward_engine.py
│   ├── transition_engine.py
│   ├── action_handler.py
│   └── models.py
├── agent/
│   ├── policy.py
│   └── xai_module.py
├── tasks/
│   ├── easy.py
│   ├── medium.py
│   └── hard.py
├── inference.py
├── openenv.yaml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup
### Local (CPU)
```bash
cd project
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Optional environment variables
```bash
set OPENAI_API_KEY=your_key_here
set MODEL_NAME=gpt-4o-mini
set LOG_LEVEL=DEBUG
```

If `OPENAI_API_KEY` is not set, the system runs a deterministic heuristic policy baseline.

## Run API Server
```bash
cd project
uvicorn app.api_server:app --host 0.0.0.0 --port 7860
```

Open:
- Dashboard UI: `http://localhost:7860/app`
- API docs: `http://localhost:7860/docs`

## API Usage
### Reset episode
```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d "{\"task\":\"medium\",\"seed\":42}"
```

### Step episode
```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d "{\"action\":\"adjust_ventilator\"}"
```

### Get state
```bash
curl http://localhost:7860/state
```

### List doctors
```bash
curl http://localhost:7860/doctors
```

### Assign doctor (key clinical role)
```bash
curl -X POST http://localhost:7860/assign_doctor \
  -H "Content-Type: application/json" \
  -d "{\"doctor_id\":\"dr_aditi\"}"
```

### Automatic doctor assignment on critical rise
During `POST /step` and `POST /auto_step`, the environment auto-assigns the best doctor when critical risk is detected
(e.g., severe hypoxemia, severe hypotension, cardiac arrest, severe infection, low survival probability).
The response includes `info.auto_assignment` with trigger status, reason, and assigned doctor.

## Inference Script
Run a full episode loop:
```bash
cd project
python inference.py --task hard --seed 42
```

Logging format is strictly:
```text
[START] episode_id=... task=... difficulty=...
[STEP] step=... action=... reward=...
[END] final_score=... survival=...
```

## Example Output
```text
[START] episode_id=2f6... task=icu_crisis_limited_resources difficulty=hard
[STEP] step=1 action=adjust_ventilator reward=0.6125
[STEP] step=2 action=administer_drug reward=0.5874
[STEP] step=3 action=escalate_care reward=0.6408
[END] final_score=0.7021 survival=0.6914
```

## Docker / Hugging Face Spaces
Build and run:
```bash
cd project
docker build -t icu-openenv .
docker run -p 7860:7860 icu-openenv
```

The container uses a lightweight `python:3.11-slim` image and exposes port `7860`, which is compatible with Hugging Face Spaces container deployments.

## Why This Stands Out
- Combines policy control and LLM reasoning instead of relying on either alone.
- Uses strict API and schema contracts suitable for hackathon demo judges and production integration.
- Provides clinically intuitive transition dynamics and explainability traces for every decision.
- Includes deterministic reproducibility, robust error handling, and resource-aware ICU crisis modeling.
- Production-oriented architecture (modular core, containerized deployment, clear interfaces) with runtime suitable for constrained CPU environments.
