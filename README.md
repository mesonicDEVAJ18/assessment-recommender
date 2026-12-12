# Assessment Recommender

A conversational agent that takes a hiring manager from a vague intent ("I'm hiring a Java developer") to a grounded shortlist of assessments from a product catalog, through dialogue.

## What it does

- **Clarify**: asks follow-up questions when a query is too vague to act on.
- **Recommend**: returns 1–10 catalog assessments with names, URLs and test types once it has enough context. It also accepts pasted job descriptions.
- **Refine**: updates the shortlist when constraints change mid-conversation ("Actually, add personality tests").
- **Compare**: answers "What's the difference between X and Y?" from catalog data, not general model knowledge.
- **Stay in scope**: refuses general hiring advice, legal questions and prompt-injection attempts. Every URL it returns comes from the catalog.

## Repository layout

```
.env.example                    # the only env vars: OPENAI_API_KEY, OPENAI_BASE_URL, PORT
CONTRACT.md                     # repo layout, runtime rules, API schema, limits
data/shl_product_catalog.json   # the product catalog (Individual Test Solutions)
sample_cases/                   # sample conversations (C1–C10)
scripts/validate_submission.sh  # contract validator
```

## API

A stateless service: each request carries the full conversation history. The full schema is in [CONTRACT.md](CONTRACT.md).

- `GET /health` returns `{"status": "ok"}`.
- `POST /chat` takes `{"messages": [{"role": "...", "content": "..."}]}` and returns `reply`, `recommendations` (empty or 1–10 items of `name`, `url`, `test_type`) and `end_of_conversation`.

Limits: at most 8 turns per conversation, 30 seconds per call.

## Models

These models are available on the OpenAI-compatible endpoint at `OPENAI_BASE_URL`:

| Model ID | Use |
|----------|-----|
| `claude-haiku-5.5` | Chat / LLM |
| `azure_ai/Microsoft-Decision-1` | Decision model |
| `text-embedding-3-small` | Embeddings (the only embedding model allowed) |

## Running locally

```bash
cp .env.example .env   # fill in OPENAI_API_KEY and OPENAI_BASE_URL
```

Start commands will be added with the implementation.

## Validation

```bash
./scripts/validate_submission.sh                            # full Docker check
./scripts/validate_submission.sh --url http://localhost:8000  # against a running local server
```

Requires `docker`, `curl` and `jq`. It makes no LLM calls.

## Status

Work in progress. Design notes will go in `APPROACH.md`.
