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

## Commits

- Write every commit message as a single line. No body, no trailers.
- Keep it short and specific: one line saying what changed.
- When the commit addresses a GitHub issue, reference it in the same line with `Resolves #<number>`. Prefer this whenever an issue exists.

Examples:

```
Add catalog loader for Individual Test Solutions
Add /chat endpoint with stateless history handling, Resolves #3
```

## Tests

- Always run tests in parallel (e.g. `pytest -n auto` via pytest-xdist).
- Keep every test fast: mock network calls, LLM calls and other slow I/O; never let a test hang or run long. Use timeouts (e.g. pytest-timeout) as a guard.
- Run the full suite before committing, and keep it optimised so the whole run stays quick.
