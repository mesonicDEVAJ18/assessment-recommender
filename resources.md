# Resources

What SHL provides for this assignment, and how the service uses it.

## Provided by SHL

| Resource | Details |
|----------|---------|
| LiteLLM API key | 5 USD credit. Stored in `.env` as `OPENAI_API_KEY` (not committed). |
| LiteLLM base URL | `https://labs.shl.com/litellm-ai-hiring-drive` (OpenAI-compatible). Stored in `.env` as `OPENAI_BASE_URL`. |
| Product catalog | `data/shl_product_catalog.json` (Individual Test Solutions only; Pre-packaged Job Solutions are out of scope) |
| Sample conversations | `sample_cases/C1.md` – `C10.md` (persona, facts, expected shortlist) |
| Contract | `CONTRACT.md` (repo layout, runtime rules, API schema, limits) |
| Validator | `scripts/validate_submission.sh` (needs `docker`, `curl`, `jq`; makes no LLM calls) |
| Assignment brief | `docs/` PDFs (proprietary, git-ignored; do not commit) |

## Models (via the LiteLLM base URL)

| Model ID | Use |
|----------|-----|
| `claude-haiku-5.5` | Chat / LLM (`CHAT_MODEL` in `app/config.py`) |
| `azure_ai/Microsoft-Decision-1` | Decision model |
| `text-embedding-3-small` | Embeddings; the only embedding model allowed (`EMBEDDING_MODEL`) |

Budget is 5 USD total, so cache embeddings for the catalog instead of recomputing them on every run, and mock LLM calls in tests.

## Environment variables

These are the only variables the service may read. At evaluation time SHL injects its own values.

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | LiteLLM key |
| `OPENAI_BASE_URL` | LiteLLM base URL; all LLM and embedding calls must go through it |
| `PORT` | Server port, bound on `0.0.0.0` (default `8000`) |

Local setup: `.env` is already filled in. To recreate it, copy `.env.example` to `.env` and fill in the key and URL.

## Hard constraints

- `GET /health` → `{"status": "ok"}` with HTTP 200.
- `POST /chat` is stateless: the full history comes in every request. The response schema (`reply`, `recommendations`, `end_of_conversation`) is fixed.
- `recommendations` are empty while clarifying or refusing, otherwise 1–10 items. Every item must come from the catalog.
- At most 8 turns per conversation; 30 s timeout per call.
- Must build and start through the repo's `Dockerfile`.

## Scoring

- Hard evals: builds and starts, schema-valid on every response, catalog-only items, turn cap respected.
- Mean Recall@5 on the final shortlist (public + holdout traces). Order matters: only the first 5 count.
- Behaviour probes: clarifies vague queries, refines, compares from catalog data, refuses off-topic / legal / prompt injection, no hallucinations.

## Submission

- Public GitHub repo on your own account.
- `APPROACH.md` in the repo root, ≤ 1000 words: stack justification, retrieval, prompts, evaluation, what didn't work, AI tools used.
