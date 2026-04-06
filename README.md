# 🫀 Transplant Logistics — OpenEnv

[![openenv](https://img.shields.io/badge/openenv-v1-blue)](https://github.com/meta-pytorch/OpenEnv)
[![HuggingFace Spaces](https://img.shields.io/badge/🤗-Spaces-yellow)](https://huggingface.co/spaces)

A real-world organ transplant allocation and logistics environment for training
and evaluating AI agents. Built on the [OpenEnv](https://github.com/meta-pytorch/OpenEnv)
framework by Meta & Hugging Face.

> **~150,000 patients** are on organ transplant waitlists globally at any time.
> Every allocation decision balances medical urgency, biological compatibility,
> cold ischaemia time, and transport logistics — under severe time pressure.
> This environment simulates those decisions.

---

## Environment description

An AI agent acts as a national transplant coordinator, receiving:
- Available donor organs with blood type, HLA antigens, and remaining viability
- A prioritised waiting list with clinical urgency, PRA scores, and HLA antibodies
- Hospital locations across India with transport mode options
- Real-time cold ischaemia accumulation (organs expire if not matched in time)

The agent must allocate each organ to the correct recipient, request crossmatches
where needed, dispatch transport, and notify surgical teams — all before viability
windows close.

---

## Action space

| Action | Description |
|--------|-------------|
| `match_organ` | Propose a donor → recipient allocation |
| `dispatch_transport` | Choose transport mode (ground / charter / commercial) |
| `request_crossmatch` | Request virtual crossmatch for high-PRA recipient |
| `notify_team` | Notify surgical teams; ends the episode |
| `decline_organ` | Decline an organ for a recipient |
| `reject_match` | Remove a pending match |
| `pass_to_next` | Skip to next waitlist candidate |

## Observation space

Each step returns a `TransplantObservation` with:
- `available_donors` — organ type, blood type, HLA antigens, KDPI, viability remaining
- `waitlist` — urgency tier, blood type, HLA antibodies, PRA, MELD/eGFR scores
- `hospitals` — lat/lon coordinates for transport time calculation
- `pending_matches` — current proposed allocations with compatibility scores
- `alerts` — urgency warnings for organs approaching expiry

---

## Tasks

### Easy — Single kidney, clear best match
One donor kidney, three recipients. Blood type and urgency make the correct
match unambiguous. Tests baseline compatibility reasoning.
**Expected score: ~0.78**

### Medium — Multi-organ cascade (liver + heart)
Two organs from the same donor. Heart has 4h viability; liver 12h.
The heart must be matched and dispatched first or it expires.
One high-urgency recipient has high PRA — a trap for naive urgency-first agents.
**Expected score: ~0.52**

### Hard — Expiry crisis with misleading signals
Three donors, five recipients. The highest-urgency recipient has a positive
virtual crossmatch (hyperacute rejection risk — do not match).
A lung expires within 3 steps. A high-KDPI kidney should go to an older recipient.
Requires crossmatch protocol, PRA reasoning, and KDPI awareness simultaneously.
**Expected score: ~0.31**

---

## Reward function

Dense rewards on every step — not just episode end:

| Event | Reward |
|-------|--------|
| Successful compatible match | +0.4 to +0.95 (scaled by score × viability × urgency) |
| Dispatch transport | +0.15 |
| Correct crossmatch request | +0.10 |
| Notify teams (completion bonus) | +0.10 to +0.30 |
| Incompatible match attempt | −0.30 |
| High-PRA match without crossmatch | −0.20 |
| Organ expires in transit | −0.25 |
| Unknown donor/recipient | −0.10 |

---

## Grader (0.0–1.0)

| Component | Weight | Description |
|-----------|--------|-------------|
| `transplant_rate` | 35% | Fraction of organs successfully matched |
| `quality` | 25% | Mean compatibility score of accepted matches |
| `viability_margin` | 20% | Fraction of transplants with ≥30 min viability buffer |
| `urgency_priority` | 10% | Status 1A recipients matched |
| `safety` | 10% | No dangerous high-PRA matches without crossmatch |

---

## Setup

### Local (without Docker)
```bash
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 7860 --reload
```

### Docker
```bash
docker build -t transplant-env .
docker run -p 7860:7860 transplant-env
```

### Verify
```bash
curl http://localhost:7860/health
curl http://localhost:7860/tasks
```

---

## Baseline inference

```bash
export OPENAI_API_KEY=sk-...
python baseline/inference.py                          # all tasks
python baseline/inference.py --task task_easy_clear_match
python baseline/inference.py --task all --quiet       # scores only
```

### Baseline scores (gpt-4o-mini, seed=42)

| Task | Difficulty | Score |
|------|-----------|-------|
| Single kidney | easy | 0.78 |
| Multi-organ cascade | medium | 0.52 |
| Expiry crisis | hard | 0.31 |
| **Mean** | | **0.54** |

---

## Python client (training loop)

```python
from client import TransplantClient
from models import TransplantAction, ActionType, TransportMode

client = TransplantClient("http://localhost:7860")

obs    = client.reset_sync("task_easy_clear_match", seed=42)
result = client.step_sync("task_easy_clear_match", TransplantAction(
    action_type=ActionType.MATCH_ORGAN,
    donor_id="D001",
    recipient_id="R001",
    transport_mode=TransportMode.CHARTER,
))
state  = client.state_sync("task_easy_clear_match")
grades = client.grade_sync("task_easy_clear_match")
print(grades["scores"]["aggregate"])   # 0.0–1.0
```

---

## OpenEnv validation

```bash
pip install openenv-core
openenv validate .
openenv serve .
```

---

## File structure

```
transplant-env/
├── models.py              # Pydantic: Action, Observation, State, StepResult
├── client.py              # Python client for training loops
├── openenv.yaml           # OpenEnv metadata
├── Dockerfile             # HuggingFace Spaces deployment
├── requirements.txt
├── server/
│   ├── app.py             # FastAPI server (reset/step/state/grade endpoints)
│   └── environment.py     # Core logic: tasks, compatibility, grader, rewards
└── baseline/
    └── inference.py       # OpenAI-compatible baseline agent script
```

---

## Clinical background

Compatibility rules implemented:
- **ABO blood type** — full UNOS compatibility matrix
- **HLA crossmatch** — virtual crossmatch via antigen/antibody overlap
- **PRA (Panel Reactive Antibody)** — risk stratification; >50% requires crossmatch
- **KDPI (Kidney Donor Profile Index)** — donor quality metric for age matching
- **MELD score** — liver disease severity for priority scoring
- **Cold ischaemia windows** — heart 4h, lung 6h, liver 12h, kidney 24h
- **Urgency tiers** — UNOS Status 1A/1B/2/7
