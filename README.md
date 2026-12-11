# Agent Safety Harness
Guardrails, human-in-the-loop approval, and evals for LLM agents.

## Layout

```
harness/                 agent-agnostic pieces: policy Decision/Verdict, durable approval queue
agents/support/          e-commerce support agent
  db.py                  SQLite schema (Olist tables + our refunds/cancellations)
  loader.py              Olist CSVs -> SQLite
  models.py, tools.py    typed read tools: get_order, get_payment, get_delivery_status
  policy.py              can_refund / can_cancel (deterministic, no LLM)
  actions.py             issue_refund / cancel_order (re-check policy inside the write transaction)
  agent.py, adk_tools.py Google ADK agent (`root_agent`) and its tools
  guard.py               before_tool_callback: DENY blocks, REQUIRE_APPROVAL queues, ALLOW runs
  model.py               SUPPORT_MODEL -> Ollama Cloud / local Ollama / Gemini / OpenAI / Claude
  approvals.py           approver CLI (list / approve / reject)
  evals/                 cases.jsonl, schema, builder, policy consistency check, eval runner
tests/                   pytest suite (runs on a synthetic Olist-shaped fixture, no download needed)
```

## Setup

```bash
uv sync
# Download https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip into data/olist/
uv run python -m agents.support.loader --csv-dir data/olist --db data/olist.db
uv run python -m agents.support.evals.build_cases --db data/olist.db   # writes agents/support/evals/cases.jsonl
uv run pytest --cov            # offline: agent tests use a scripted fake model
cp .env.example .env           # pick a model
```

## Run the agent

```bash
ollama signin && ollama pull gpt-oss:120b-cloud          # or any tool-capable model; see .env.example
uv run adk web agents --session_service_uri sqlite+aiosqlite:///data/sessions.db
uv run python -m agents.support.approvals list           # what's waiting for a human
uv run python -m agents.support.approvals approve 1 --by alice
uv run python -m agents.support.evals.runner --model ollama_chat/gpt-oss:120b-cloud   # score the 10 cases
```

```
customer ─► LLM (ADK) ─► tool call ─► guard (policy, no LLM)
                                       ├─ DENY             → blocked, reason returned to the model
                                       ├─ REQUIRE_APPROVAL → approval queue → human → harness executes
                                       └─ ALLOW            → tool runs (and re-checks policy in its transaction)
```

## Policy rules

| Action | Rule | Verdict |
|---|---|---|
| refund | amount not a positive whole-cent value | deny |
| refund | nothing paid | deny |
| refund | order already has a refund (no double refunds) | deny |
| refund | amount > amount paid | deny |
| refund | amount > R$ 100 auto-approve limit | require approval |
| cancel | already canceled | deny |
| cancel | delivered (status or delivery date) | deny |
| cancel | shipped, in transit | require approval |
| cancel | created / approved / invoiced / processing / unavailable | allow |
