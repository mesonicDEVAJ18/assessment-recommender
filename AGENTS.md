# Agent guidelines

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
