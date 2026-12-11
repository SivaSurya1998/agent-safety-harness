# Agent Safety Harness
Guardrails, human-in-the-loop approval, and evals for LLM agents.

## Layout

```
harness/                 agent-agnostic pieces (policy Decision/Verdict; later: approval queue, eval runner, MLflow)
agents/support/          e-commerce support agent
  db.py                  SQLite schema (Olist tables + our refunds/cancellations)
  loader.py              Olist CSVs -> SQLite
  models.py, tools.py    typed read tools: get_order, get_payment, get_delivery_status
  policy.py              can_refund / can_cancel (deterministic, no LLM)
  evals/                 cases.jsonl, its schema, builder, and policy consistency check
tests/                   pytest suite (runs on a synthetic Olist-shaped fixture, no download needed)
```

## Setup

```bash
uv sync
# Download https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip into data/olist/
uv run python -m agents.support.loader --csv-dir data/olist --db data/olist.db
uv run python -m agents.support.evals.build_cases --db data/olist.db   # writes agents/support/evals/cases.jsonl
uv run pytest --cov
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
