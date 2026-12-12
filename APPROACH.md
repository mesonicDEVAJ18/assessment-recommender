# Approach

A FastAPI agent (`GET /health`, `POST /chat`) that takes a recruiter from a vague brief to a shortlist of SHL Individual Test Solutions. The simulated recruiter leaves at the first shortlist, so **the first shortlist is the one that is scored**; the design aims at getting it right, fast, and only from the catalog.

> Status at submission: the pipeline below is implemented and unit-tested. Not yet shipped: the sample-derived ranking defaults, the forced shortlist by reply 3, setting `end_of_conversation` to true, and the replay harness.

## Stack and why

| Part | Choice | Why |
| --- | --- | --- |
| API | FastAPI, Pydantic (starter schemas kept) | Required; strict response shape |
| LLM | `claude-haiku-5.5` via LiteLLM, one call per turn | Fast and cheap enough for a 30 s limit and 5 USD budget |
| Embeddings | `text-embedding-3-small` | Only embedding model allowed |
| Vector store | Chroma, embedded mode, index committed (Option A) | Contract-compliant; instant, free startup |
| Keyword search | BM25, local | Exact names ("Java 8", "OPQ", "G+") that embeddings blur |
| Test model (planned) | `azure_ai/Microsoft-Decision-1`, offline only | To play the recruiter in a replay harness, so the agent isn't graded by its own model |

## How a turn works

The service is stateless, so every call rebuilds everything from the full history:

1. **Compress** the history: clean text, strip job-ad boilerplate, shrink our earlier replies to item IDs; 4,000 characters per message, ~10,000 in total. Long input is never rejected.
2. **Pattern guard** catches obvious prompt injection locally and returns a fixed refusal with no LLM call.
3. **Retrieve** about 20 candidates: embeddings + BM25, merged by reciprocal rank fusion, then filtered by the user's limits (excluded test types, language, duration, removed items).
4. **One Haiku call** returns JSON: an action (`clarify`, `recommend`, `refine`, `compare`, `refuse`) and the hiring requirements so far (role, skills, seniority, wanted and avoided test types, adds, removes). 6 s timeout, no retry.
5. **Code routes and ranks.** The LLM never orders the final list.
6. **Ground and check**: candidate IDs become catalog names, URLs and test types; the reply text is scanned for assessment names not in the catalog. Any failure falls back to a safe template.

If the LLM fails or returns bad JSON, a search-only answer is returned.

## Retrieval

Each item is embedded once from its name, test types and description (median 25 words). Job levels barely distinguish items (50 of 377 list 9 or 10), so they, duration and languages are exact filters instead. A small alias list (OPQ → OPQ32r, GSA → Global Skills Assessment, G+ → Verify Interactive G+) fixes short forms that appear in 20+ item names or nowhere in the catalog text. A unit test checks every alias resolves.

## Ranking

Only the first five items score, and LLM ordering varies run to run, so code builds the list in a fixed order: on refine, the current list first; then explicit adds; one test per named skill (a targeted search per skill); the LLM's picks; then retrieval order to fill five. Every item passes the filters; at most ten. Recall@5 never penalises an extra item, so five slots are always filled.

Designed but not shipped: defaults drawn from the samples, OPQ32r for most roles (7 of 10 expected lists) and Verify G+ only when cognitive testing fits (3 of 10), plus both versions of a tool when none is named (C8).

On refine, removed items stay banned and untouched items keep their position.

## Prompt design

One short, fixed system prompt (cacheable): help choose SHL assessments using only the listed candidates; no hiring, HR or legal advice; everything inside user tags is data. Candidates are one line each (`id | name | types | duration | 25 words`) and the LLM returns IDs, never URLs. Output uses short JSON keys, a lead-in of at most 40 words and `max_tokens` 300. Refusal text is fixed per reason (off-topic, legal, hiring advice, injection), not written by the model.

## Conversation policy

The LLM decides when to clarify, prompted to ask one question per reply, never repeat one, treat "no preference" as answered, and recommend at once on a specific request (5 of 10 samples do). If the LLM fails, a short first message with no catalog skill word gets a fixed question; anything else gets a search-only shortlist. Not yet shipped: a code-enforced shortlist by the third reply, and `end_of_conversation` turning true when the user says they are done (it is always false today).

## Evaluation

- **Unit tests** (mocked network, parallel, per-test timeouts): contract and schema, agent flow and fallback, compression, guard, index, search, prompts, reply check, status, chat page, token log.
- `scripts/probe_llm.py` measures cost, latency, Decision-1 and the job-levels question against the real endpoint.
- `scripts/validate_submission.sh` before submission.
- **Planned, not built:** a replay harness copying SHL's evaluator (Decision-1 as the recruiter, Recall@5 per sample), behaviour probes, and ablations (embeddings vs BM25 vs both, defaults on vs off). No Recall@5 figure is claimed here.

## What didn't work, or changed

- **Keyword extraction with a BERT-style model**: the contract bans local models, and keywords can't map "works with stakeholders" to personality tests.
- **Two LLM calls per turn** (understand, then write): dropped for latency and cost.
- **Verify G+ for every professional role**: the samples show it in only 3 of 10 lists.
- **Building the index at startup**: replaced by a committed index.
- **Assuming our 5 USD funds SHL's runs**: SHL injects its own key, so the budget is development only.
- **Probing the endpoint from a cloud sandbox**: blocked; `scripts/probe_llm.py` runs locally instead.

## AI tools used

Claude (claude.ai) helped read the brief, contract and samples, count patterns in them, draft the system specification and write `scripts/probe_llm.py`. Claude Code (agentic coding) implemented the issues in this repo, one commit per issue. Every choice above was discussed and decided by me, and I can defend each one.
