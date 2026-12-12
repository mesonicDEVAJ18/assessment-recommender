# Agent guidelines

## How the submission is evaluated

An automated harness clones the repo, builds and starts it exactly as the starter repository specifies, then runs multi-turn conversations against `POST /chat`. The user side is an LLM given a persona and facts. It answers the agent's questions truthfully from those facts, says it has no preference when asked about anything outside them, and ends the conversation as soon as the agent returns a shortlist. There is no fixed script: expect users who volunteer details out of order, correct themselves, or decline to answer.

Score has three parts. Weigh every design or code change against them.

1. **Hard evals (must pass, or nothing else counts)**
   - The repo builds and starts per the starter spec. Don't change the build/start contract without checking it still matches.
   - Every response is schema-compliant, including error, refusal and fallback paths.
   - Recommendations contain only items from the catalog. Never let the LLM invent names or URLs; validate against the catalog before returning.
   - Turn cap of 8 is honored. The agent must deliver a shortlist before the cap, even if some details are still unknown.
2. **Recall@5 on final recommendations**: mean over all traces, public and holdout. Only the first five items are scored, so ranking matters: put the most relevant assessments first. Don't tune to the public traces alone.
3. **Behavior probes pass-rate**: short conversations with binary assertions, for example:
   - refuse off-topic requests;
   - don't recommend on turn 1 when the query is vague; ask a clarifying question first;
   - honor user edits (add, remove, swap, constraints) in the next recommendations;
   - no hallucinated content in any turn (the % of turns with hallucinations is measured).

Implications for the work:

- Ask only questions that move recall; since the simulated user ends on the first shortlist, don't shortlist before you have enough to rank well, and don't stall past the turn cap either.
- Treat "no preference" and refusals as answers, not reasons to re-ask.
- Merge corrections into the current state rather than appending conflicting facts.
- Add tests for each hard eval and each probe type (with mocked LLM calls), and keep them passing.

## Contract (summary of CONTRACT.md; that file wins on any conflict)

Breaking any of these makes the submission unevaluable. Run `./scripts/validate_submission.sh` (or `--url http://localhost:8000`) after touching build, startup or the API.

- **Layout**: `Dockerfile` at the root builds with plain `docker build .` (no build args). `.env.example` stays exactly as the starter: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `PORT`.
- **Secrets**: `.env` is never committed and stays in `.dockerignore`; no API key in any tracked file or baked into the image.
- **Environment**: the container gets only those three variables. Read nothing else.
- **Port**: listen on `0.0.0.0:$PORT`; never hardcode `8000` (shell-form `CMD` so `${PORT:-8000}` expands).
- **Network**: the only runtime external call is the OpenAI-compatible API at `OPENAI_BASE_URL`, for chat and embeddings. No other providers, no scraping, no model downloads.
- **Startup**: `GET /health` returns 200 within 120 s of container start, even when `OPENAI_BASE_URL` is unreachable. Keep LLM clients lazy and never call the LLM at import or startup.
- **Resources**: `linux/amd64`, 2 CPUs / 4 GB RAM, no GPU.
- **Stateless**: no per-conversation state; every request carries the full history.
- **API**:
  - `GET /health` → `{"status": "ok"}`.
  - `POST /chat` takes `{"messages": [{"role": "user"|"assistant", "content": str}, ...]}`; the last message is always from the user.
  - Response has exactly `reply` (string), `recommendations` (array, never `null`: `[]` while clarifying or refusing, else 1–10 items) and `end_of_conversation` (bool, `true` only when the task is complete).
  - Each recommendation is `{name, url, test_type}`: `url` must be a `link` from `data/shl_product_catalog.json`; `test_type` is the letter codes from the item's catalog `keys`, comma-separated (e.g. `"C, K"`): A Ability & Aptitude, B Biodata & Situational Judgment, C Competencies, D Development & 360, E Assessment Exercises, K Knowledge & Skills, P Personality & Behavior, S Simulations.
- **Our extra routes** (not in the contract; the evaluator never calls them): `GET /health/details` ([app/status.py](app/status.py)) and the chat page at `GET /` with its assets under `/static` ([app/static/](app/static/)). They must never change `/health` or `/chat`. The live check behind `/health/details` uses the free list-models call, at most every 15 s and only when the route is opened. Call `note_llm_success()` from `app/status.py` after every successful LLM or embedding call so its last-success time stays true. The page fetches nothing from outside: the font is committed.
- **Limits**: 30 s per `/chat` call; at most 8 user turns. Never reject a long history; always respond normally.
- **Vector search (only if used)**: Chroma embedded mode only (`PersistentClient`/`EphemeralClient`), `chromadb` pinned to an exact version, `text-embedding-3-small` through `OPENAI_BASE_URL` with one consistent `dimensions`, never Chroma's default embedder or any local model, telemetry off (`Settings(anonymized_telemetry=False)`). Index either committed (Option A: one `PersistentClient` dir ≤ 50 MB, built from the unmodified catalog, model and dimensions in collection metadata, embedded text stored as documents, rebuild script at `scripts/build_index.py`, included in the image) or built at startup (Option B: still within 120 s, and `/health` still 200 if embedding fails).

## Resources (summary of resources.md)

- **LLM endpoint**: LiteLLM, OpenAI-compatible, at `OPENAI_BASE_URL` with `OPENAI_API_KEY` (both in the local `.env`, never committed). Budget is **5 USD total**: cache catalog embeddings, don't re-embed on every run, and mock every LLM call in tests.
- **Models**:

  | Model ID | Use |
  |----------|-----|
  | `claude-haiku-5.5` | Chat / LLM (`CHAT_MODEL` in `app/config.py`) |
  | `azure_ai/Microsoft-Decision-1` | Decision model |
  | `text-embedding-3-small` | Embeddings; the only one allowed (`EMBEDDING_MODEL`) |

- **Catalog**: `data/shl_product_catalog.json`, Individual Test Solutions only (Pre-packaged Job Solutions are out of scope). Don't modify it.
- **Sample conversations**: `sample_cases/C1.md`–`C10.md` (persona, facts, expected shortlist). Use them to evaluate, but don't overfit: holdout traces count too.
- **Validator**: `scripts/validate_submission.sh` (needs `docker`, `curl`, `jq`; no LLM calls).
- **Assignment brief**: `docs/` PDFs are proprietary and git-ignored. Never commit them.
- **Submission**: public GitHub repo on the user's account (keep it private until the user says otherwise), plus `APPROACH.md` at the root, ≤ 1000 words: stack justification, retrieval, prompts, evaluation, what didn't work, AI tools used.

## Commits

- Write every commit message as a single line. No body, no trailers.
- Keep it short and specific: one line saying what changed.
- When the commit addresses a GitHub issue, reference it in the same line with `Resolves #<number>`. Prefer this whenever an issue exists.
- Work goes straight to `main`, with no branches and one isolated commit per issue. Other sessions may be editing the same tree at the same time. Stage explicit paths only (never `git add -A` or `git add .`). Check `git diff` on each shared file before staging it, and leave files you didn't touch alone.

Examples:

```
Add catalog loader for Individual Test Solutions
Add /chat endpoint with stateless history handling, Resolves #3
```

## Tests

- Always run tests in parallel (e.g. `pytest -n auto` via pytest-xdist).
- Keep every test fast: mock network calls, LLM calls and other slow I/O; never let a test hang or run long. Use timeouts (e.g. pytest-timeout) as a guard.
- Run the full suite before committing, and keep it optimised so the whole run stays quick.
