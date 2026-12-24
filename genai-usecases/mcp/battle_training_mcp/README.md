# battle.training Remote MCP Client (Zero-Key Streamable HTTP + Client-Side Safety Gate)

A minimal Python client for [battle.training](https://battle.training/)'s public remote MCP server (`https://api.battle.training/mcp`).

Unlike `floo_mcp` and `magic_hour_mcp`, this server needs **no API key** to inspect rules, ladders, bots, cups, and matches, returns **SSE (`text/event-stream`)** frames over Streamable HTTP, and does **not** set MCP `readOnlyHint` annotations on its 21 tools. The example shows how to:

1. Speak raw MCP JSON-RPC 2.0 over Streamable HTTP (handling both `text/event-stream` and `application/json` replies) with **Python stdlib only**.
2. Enforce an explicit client-side `READ_ONLY_TOOLS` allowlist when a remote server omits `readOnlyHint`, blocking mutating tools (`create_account`, `upload_version`, `set_payout_wallet`, etc.) unless `--allow-write` is passed.
3. Wire the filtered MCP tools into a bounded Gemini function-calling loop (`--ask`).

## Quickstart (zero dependencies, zero API keys)

List the 13 read-only tools exposed in default mode (or add `--allow-write` to see all 21):

```bash
python client.py --list-tools
```

Call a live read-only MCP tool directly:

```bash
python client.py --call get_ladder
python client.py --call get_rules
python client.py --call get_bot --args '{"name": "house-starter"}'
```

## Optional: natural-language queries with Gemini

Install the optional dependencies and set `GEMINI_API_KEY`:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-gemini-key"
python client.py --ask "Who are the top 5 bots on the public Armor ladder and what are their ratings?"
```

To use authenticated write tools (such as uploading a bot controller), also set `BATTLE_TRAINING_API_KEY="bt_..."` and pass `--allow-write`.

## Tests

```bash
python -m unittest test_client.py -v
```

## What was verified

- **Live against `https://api.battle.training/mcp`**: `initialize`, `tools/list` (13 read-only / 21 total tools), and live `tools/call` (`get_ladder`, `get_rules`) over `text/event-stream`.
- **Unit tests (`test_client.py`)**: SSE + JSON response parsing, client-side read-only gating, and a scripted two-round Gemini tool-calling loop verifying both allowed and blocked tool responses.
- **Not tested with a live `GEMINI_API_KEY`**: the Gemini API call itself is exercised via mocked responses in `test_client.py`.
