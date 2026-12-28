# Agent waste

Single-file, stdlib-only Python 3.9+ CLI that reports avoidable token cost across coding agents.

- Run: `python agent_waste.py --days 90`
- Test: `python -m unittest -q`

## Rules
- Read-only and offline. Output is totals only: never print prompts, code, paths, project names, unknown model names or raw error messages.
- A reader turns one log format into `Session`/`Request`; all analysis stays in the pure core. New tool = one reader plus one line in `sources()`.
- `Request` token fields must not overlap. Codex and Gemini count cached tokens inside input; Claude Code and OpenCode do not.
- Forked and resumed sessions repeat history, so a request is counted once by its id.
- Never guess a price: a model missing from `PRICES` is reported as not counted.
