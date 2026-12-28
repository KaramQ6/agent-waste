# agent-waste

See where your coding agents waste tokens. One Python file, no packages, runs offline.

## Run it

Needs Python 3.9+.

**macOS / Linux**

```bash
curl -O https://raw.githubusercontent.com/KaramQ6/agent-waste/main/agent_waste.py
python3 agent_waste.py
```

**Windows (PowerShell)**

```powershell
curl.exe -O https://raw.githubusercontent.com/KaramQ6/agent-waste/main/agent_waste.py
python agent_waste.py
```

It covers the last 90 days. Use `--days 30` to change that.

## Example (made-up numbers)

```
Claude Code: 9,000 requests, 1,500M tokens, ~$600
   12.0%  $   72.00   4,000x  Carrying context above 150k
    9.0%  $   54.00      60x  Resuming after the cache expired
  -> /compact before long breaks would save about $42 (7.0%)

ALL TOOLS: ~$600. Avoidable: about 7%, at most 21%.
```

## Privacy

- It only reads your logs. It changes nothing and sends nothing.
- It prints totals and public model names. It never prints prompts, code, file paths or project names.

## Supported tools

| Tool | Status |
|---|---|
| Claude Code, Codex, OpenCode, Gemini CLI | Supported |
| Kilo | Supported, not yet tested on real data |
| Copilot CLI, Cursor, Windsurf, Antigravity | Not supported: no usable token counts found in their local logs |

## Read the numbers with care

- Cost uses today's API list prices. It is not what you paid, and your plan's limits may weigh tokens differently.
- "About" is what `/compact` before long breaks would have saved. "At most" also counts long context and model switches, some of which you needed.
- Models with no known price are listed as not counted.

## Share your result

Ran it? Send the output, or [open an issue](https://github.com/KaramQ6/agent-waste/issues/new) with it. Issues are public.
