#!/usr/bin/env python3
"""Find where your coding agents waste tokens.

Usage: python agent_waste.py [--days 90]

Reads the local logs of Claude Code, Codex, OpenCode, Kilo and Gemini CLI.
Read-only and offline. Prints totals only: no prompts, code, paths or project names.
Needs Python 3.9+, no packages.
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import NamedTuple, Optional

LONG_CONTEXT = 150_000
MIN_LOST = 20_000  # smaller cache misses are noise
SUMMARY_TOKENS = 5_000  # assumed size of a /compact summary
RESTART_TOKENS = 40_000  # assumed context after /compact (system, tools, summary)


class Price(NamedTuple):
    """USD per 1M tokens. Above tier_at context tokens, prices are multiplied."""
    input: float
    read: float
    write: float
    output: float
    tier_at: Optional[int] = None
    tier_in: float = 1
    tier_out: float = 1


def _gpt(i, r, o):
    return Price(i, r, i * 1.25, o, 272_000, 2, 1.5)


# API list prices, models.dev, 2026-12-28.
PRICES = {
    "claude-fable-5-2": Price(8, .2, 10, 40), "claude-fable-5-1": Price(10, .25, 12.5, 50),
    "claude-fable-5": Price(10, 1, 12.5, 50),
    "claude-opus-5-6": Price(4, .2, 5, 20), "claude-opus-5-5": Price(4, .2, 5, 20),
    "claude-opus-5": Price(5, .5, 6.25, 25), "claude-opus-4-8": Price(5, .5, 6.25, 25),
    "claude-opus-4-7": Price(5, .5, 6.25, 25), "claude-opus-4-6": Price(5, .5, 6.25, 25),
    "claude-sonnet-5-6": Price(2, .1, 2.5, 10), "claude-sonnet-5-5": Price(2, .1, 2.5, 10),
    "claude-sonnet-5": Price(2, .2, 2.5, 10), "claude-sonnet-4-6": Price(3, .3, 3.75, 15),
    "claude-haiku-5-5": Price(.1, .01, .125, .5, 100_000, 5, 5),
    "claude-haiku-4-5": Price(1, .1, 1.25, 5), "claude-haiku-4-5-20251001": Price(1, .1, 1.25, 5),
    "gpt-6.3-astra": _gpt(8, .4, 40), "gpt-6.2-astra": _gpt(8, .4, 40), "gpt-6-astra": _gpt(10, 1, 50),
    "gpt-6.2-sol": _gpt(2, .1, 10), "gpt-6.1-sol": _gpt(2, .1, 10), "gpt-6-sol": _gpt(2, .2, 10),
    "gpt-6.1-terra": _gpt(1, .05, 5), "gpt-6-luna": _gpt(.1, .01, .5),
    "gpt-5.6-sol": _gpt(5, .5, 30), "gpt-5.6": _gpt(5, .5, 30),
    "gpt-5.6-terra": _gpt(2, .2, 12), "gpt-5.6-luna": _gpt(.2, .02, 1.2),
    "deepseek-v4-pro": Price(.66, .022, .66, 1.98), "deepseek-v4-flash": Price(.15, .003, .15, .6),
    "kimi-k3": Price(3, .3, 3, 15), "k3": Price(3, .3, 3, 15), "kimi-k3.1-pro": Price(2, .2, 2, 10),
    "gemini-4-argon": Price(4, .2, 4, 20), "gemini-4-carbon": Price(4, .2, 4, 20),
    "gemini-4-neon": Price(3, .15, 3, 15), "gemini-4-hydrogen": Price(1.5, .075, 1.5, 7.5),
    "gemini-3.8-flash": Price(1.5, .15, 1.5, 7.5),
    "gemini-3.1-pro-preview": Price(2, .2, 2, 12, 200_000, 2, 1.5),
    "gemini-3-flash-preview": Price(.5, .05, .5, 3), "gemini-2.5-pro": Price(1.5, .15, 1.5, 7.5),
}


class Request(NamedTuple):
    """One model call. fresh, read, write5m and write1h never overlap."""
    id: object
    ts: float
    model: str
    effort: str
    fresh: int
    read: int
    write5m: int
    write1h: int
    output: int

    @property
    def refilled(self):
        return self.fresh + self.write5m + self.write1h

    @property
    def context(self):
        return self.refilled + self.read


class Session(NamedTuple):
    tool: str
    is_subagent: bool
    is_copy: bool  # a fork that repeats another session's history
    requests: list


# ---------- core: pure ----------

def rates(req):
    """Price after the long-context tier, or None when the model has no known price."""
    p = PRICES.get(req.model)
    if p and p.tier_at and req.context > p.tier_at:
        return Price(p.input * p.tier_in, p.read * p.tier_in, p.write * p.tier_in, p.output * p.tier_out)
    return p


def refill_cost(req, p):
    return (req.fresh * p.input + req.write5m * p.write + req.write1h * p.input * 2) / 1e6


def cost(req, p):
    return refill_cost(req, p) + (req.read * p.read + req.output * p.output) / 1e6


def cache_loss(prev, req):
    """Tokens that were in the previous request but had to be paid for again."""
    lost = min(req.refilled, prev.context - req.read)
    same_conversation = req.context > .7 * prev.context  # otherwise it was compacted
    return lost if same_conversation and req.read < .6 * prev.context and lost > MIN_LOST else 0


def loss_cause(prev, req):
    ttl = 3600 if prev.write1h else 300
    if req.ts - prev.ts > ttl:
        return "idle"
    if (prev.model, prev.effort) != (req.model, req.effort):
        return "switch"
    return "wait" if req.ts - prev.ts >= 60 else "other"


def compact_saving(prev, req, p):
    """Net saving had the user compacted before the break, while the cache was warm."""
    before = rates(prev)
    if not before:
        return 0
    paid = (prev.context * before.read + SUMMARY_TOKENS * before.output) / 1e6
    avoided = max(0, req.refilled - RESTART_TOKENS) / max(1, req.refilled) * refill_cost(req, p)
    return max(0, avoided - paid)


def analyze(sessions, since=0):
    """Per tool: total cost, cost and count per cause, and tokens with no known price."""
    out = defaultdict(lambda: {"cost": 0., "requests": 0, "unpriced": 0, "tokens": 0,
                               "usd": Counter(), "n": Counter(), "compact": 0., "models": Counter()})
    seen = set()
    for s in sorted(sessions, key=lambda s: (s.is_copy, s.requests[0].ts)):
        t, prev = out[s.tool], None
        for i, r in enumerate(s.requests):
            before, prev = prev, r
            if (s.tool, r.id) in seen:
                continue
            seen.add((s.tool, r.id))
            if r.ts < since:
                continue
            t["requests"] += 1
            t["tokens"] += r.context + r.output
            p = rates(r)
            if not p:
                t["unpriced"] += r.context + r.output
                continue
            t["cost"] += cost(r, p)
            t["models"][r.model] += cost(r, p)

            def add(cause, usd):
                t["usd"][cause] += usd
                t["n"][cause] += 1
            lost = cache_loss(before, r) if before else 0
            if lost:
                cause = loss_cause(before, r)
                add(cause, lost * (refill_cost(r, p) / r.refilled - p.read / 1e6))
                if cause == "idle":
                    t["compact"] += compact_saving(before, r, p)
            if s.is_subagent and i == 0:
                add("subagent", refill_cost(r, p) + r.read * p.read / 1e6)
            elif not s.is_subagent and r.read > LONG_CONTEXT:
                add("long", (r.read - LONG_CONTEXT) * p.read / 1e6)
    return dict(out)


# ---------- readers: one per log format ----------

def _num(v):
    return int(v) if isinstance(v, (int, float)) and v > 0 else 0


def _ts(v):
    return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()


def _json_lines(path, *needles):
    """Parse only lines that contain a needle; a half-written last line is normal."""
    with open(path, "rb") as f:
        for line in f:
            if any(n in line for n in needles):
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def read_claude(path):
    found, is_copy = {}, False
    for d in _json_lines(path, b'"assistant"'):
        m = d.get("message")
        if d.get("type") != "assistant" or not isinstance(m, dict) or not m.get("id"):
            continue
        u = m.get("usage")
        if not isinstance(u, dict) or m.get("model") == "<synthetic>":
            continue
        is_copy = is_copy or bool(d.get("forkedFrom"))
        write = _num(u.get("cache_creation_input_tokens"))
        hour = min(write, _num((u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens")))
        old = found.get(m["id"])  # one message is logged once per content block
        found[m["id"]] = Request(
            m["id"], old.ts if old else _ts(d["timestamp"]), m.get("model") or "", d.get("effort") or "",
            _num(u.get("input_tokens")), _num(u.get("cache_read_input_tokens")), write - hour, hour,
            max(_num(u.get("output_tokens")), old.output if old else 0))
    return [Session("Claude Code", "subagents" in path, is_copy, list(found.values()))]


def read_codex(path):
    reqs, model, effort, sub, copy = {}, "", "", False, False
    for d in _json_lines(path, b'"token_count"', b'"turn_context"', b'"session_meta"'):
        p = d.get("payload") or {}
        if d.get("type") == "turn_context":
            model, effort = p.get("model") or "", p.get("effort") or ""
        elif d.get("type") == "session_meta":
            sub = sub or p.get("thread_source") == "subagent" or "subagent" in str(p.get("source"))
            copy = copy or bool(p.get("forked_from_id"))
        elif p.get("type") == "token_count" and p.get("info"):
            u, total = p["info"].get("last_token_usage") or {}, p["info"].get("total_token_usage") or {}
            # The running total identifies a call: repeats and forked history keep the same one.
            key = tuple(_num(total.get(k)) for k in ("input_tokens", "cached_input_tokens", "output_tokens"))
            read, write = _num(u.get("cached_input_tokens")), _num(u.get("cache_write_input_tokens"))
            reqs.setdefault(key, Request(key, _ts(d["timestamp"]), model, effort,
                                         max(0, _num(u.get("input_tokens")) - read - write), read, write, 0,
                                         _num(u.get("output_tokens"))))
    return [Session("Codex", sub, copy, list(reqs.values()))]


def _read_opencode(path, tool):
    db = sqlite3.connect("file:" + path.replace("\\", "/").replace("?", "%3f").replace("#", "%23") + "?mode=ro", uri=True)
    try:
        rows = db.execute("""
            select m.id, m.session_id, s.parent_id, m.time_created,
              json_extract(m.data,'$.modelID'), json_extract(m.data,'$.variant'),
              json_extract(m.data,'$.tokens.input'), json_extract(m.data,'$.tokens.cache.read'),
              json_extract(m.data,'$.tokens.cache.write'), json_extract(m.data,'$.tokens.output'),
              json_extract(m.data,'$.tokens.reasoning')
            from message m join session s on s.id = m.session_id
            where json_extract(m.data,'$.role') = 'assistant' order by m.time_created""")
        by_session = defaultdict(list)
        for id_, sid, parent, ts, model, variant, fresh, read, write, output, thinking in rows:
            if _num(fresh) + _num(read) + _num(write):  # failed calls have no usage
                by_session[sid, bool(parent)].append(Request(
                    id_, ts / 1000, model or "", variant or "", _num(fresh), _num(read), _num(write), 0,
                    _num(output) + _num(thinking)))
    finally:
        db.close()
    return [Session(tool, sub, False, reqs) for (_, sub), reqs in by_session.items()]


def read_opencode(path):
    return _read_opencode(path, "OpenCode")


def read_kilo(path):
    return _read_opencode(path, "Kilo")


def read_gemini(path):
    with open(path, encoding="utf-8") as f:
        messages = json.load(f).get("messages") or []
    reqs = []
    for m in messages:
        u = m.get("tokens")
        if isinstance(u, dict):
            read = _num(u.get("cached"))
            reqs.append(Request(m.get("id"), _ts(m["timestamp"]), m.get("model") or "", "",
                                max(0, _num(u.get("input")) - read), read, 0, 0,
                                _num(u.get("output")) + _num(u.get("thoughts"))))
    return [Session("Gemini CLI", False, False, reqs)]


# ---------- edge: files, processes, printing ----------

def sources():
    """(reader, file pattern) per supported tool."""
    home = os.path.expanduser("~")
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    claude = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(home, ".claude")
    codex = os.environ.get("CODEX_HOME") or os.path.join(home, ".codex")
    return [
        (read_claude, os.path.join(claude, "projects", "**", "*.jsonl")),
        (read_codex, os.path.join(codex, "sessions", "**", "*.jsonl")),
        (read_codex, os.path.join(codex, "archived_sessions", "**", "*.jsonl")),
        (read_opencode, os.path.join(data, "opencode", "opencode*.db")),
        (read_kilo, os.path.join(data, "kilo", "kilo.db")),
        (read_gemini, os.path.join(home, ".gemini", "tmp", "*", "chats", "*.json")),
    ]


def unsupported():
    """Installed tools whose local logs lack input tokens per request."""
    home = os.path.expanduser("~")
    app = os.environ.get("APPDATA") or (os.path.join(home, "Library", "Application Support")
                                        if sys.platform == "darwin" else os.path.join(home, ".config"))
    places = {"Copilot CLI": os.path.join(home, ".copilot", "session-state"),
              "Cursor": os.path.join(app, "Cursor"), "Windsurf": os.path.join(app, "Windsurf"),
              "Antigravity": os.path.join(home, ".gemini", "antigravity*")}
    return [name for name, place in places.items() if glob.glob(place)]


def load(job):
    reader, path = job
    try:
        return [s for s in reader(path) if s.requests], None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as e:
        return [], f"{reader.__name__[5:]}: {type(e).__name__}"  # never the message: it can hold paths


CAUSES = {"long": "Carrying context above 150k", "idle": "Resuming after the cache expired",
          "switch": "Switching model or effort mid-session", "wait": "Cache lost during a 1+ minute wait",
          "other": "Cache lost, unknown reason",
          "subagent": "Starting subagents"}


def report(result, days, errors, missing):
    lines = [f"Agent token waste, last {days} days. Cost = API list prices, not what you paid.", ""]
    for tool, t in sorted(result.items(), key=lambda x: -x[1]["cost"]):
        if not t["requests"]:
            continue
        lines.append(f"{tool}: {t['requests']:,} requests, {t['tokens'] / 1e6:,.0f}M tokens, ~${t['cost']:,.0f}")
        for cause, usd in t["usd"].most_common():
            lines.append(f"  {usd / t['cost']:6.1%}  ${usd:8,.2f}  {t['n'][cause]:6,}x  {CAUSES[cause]}")
        if t["compact"]:
            lines.append(f"  -> /compact before long breaks would save about ${t['compact']:,.0f} ({t['compact'] / t['cost']:.1%})")
        if t["models"]:
            lines.append("  models: " + ", ".join(f"{m} {c / t['cost']:.0%}" for m, c in t["models"].most_common(4)))
        if t["unpriced"]:
            lines.append(f"  not counted: {t['unpriced'] / 1e6:,.0f}M tokens on models with no known price")
        lines.append("")
    total = sum(t["cost"] for t in result.values())
    if total:
        low = sum(t["compact"] for t in result.values())
        high = sum(t["usd"][c] for t in result.values() for c in ("long", "idle", "switch"))
        lines.append(f"ALL TOOLS: ~${total:,.0f}. Avoidable: about {low / total:.0%}, at most {high / total:.0%}.")
    else:
        lines.append("No priced usage found in this period.")
    if missing:
        lines.append("Installed, but their logs have no usable token counts: " + ", ".join(missing))
    if errors:
        lines.append("Files skipped: " + ", ".join(f"{e} x{n}" for e, n in Counter(errors).items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Find where your coding agents waste tokens.")
    ap.add_argument("--days", type=int, default=90)
    days = ap.parse_args().days
    if days < 1:
        ap.error("--days must be at least 1")
    since = time.time() - days * 86400
    jobs = [(r, p) for r, pattern in sources() for p in glob.glob(pattern, recursive=True)
            if p.endswith(".db") or os.path.getmtime(p) >= since]
    jobs.sort(key=lambda j: -os.path.getsize(j[1]))
    sessions, errors = [], []
    if jobs:
        with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
            for found, error in pool.map(load, jobs):
                sessions += found
                if error:
                    errors.append(error)
    print(report(analyze(sessions, since), days, errors, unsupported()))


if __name__ == "__main__":
    main()
