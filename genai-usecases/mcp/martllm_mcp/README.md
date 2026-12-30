# Gemini MCP client with a dollar cap, on MartLLM's remote MCP server

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastMCP](https://img.shields.io/badge/FastMCP-2.11+-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B)

**A Streamlit client that lets Gemini make pictures and video through
MartLLM's hosted MCP server, and never lets one request cost more than the
budget you set.**

---

## 1. What this shows

[`magic_hour_mcp`](../magic_hour_mcp/) hides the tools that spend money until
you allow them. Once they are allowed, any call goes through. This example
puts a limit on each paid call, and the limit is enforced by the client and
the server, not by the prompt:

| | `magic_hour_mcp` | `martllm_mcp` (this project) |
|---|---|---|
| Paid tools hidden | until you tick a box | while the budget is 0 |
| Limit on one paid call | none | your budget, written into `max_cost` by the client |
| Checked before it runs | no | the client prices it with the free `quote` tool and refuses it when it does not fit |
| A repeated call | runs again | same arguments, same `idempotency_key`, so it never starts or pays twice |

[MartLLM](https://martllm.com/docs/mcp?ref=agent:genieincodebottle) sells
image, video, music and speech models behind one key. Its MCP server is at
`https://api.martllm.com/mcp` (Streamable HTTP, Bearer key). A second server,
`https://api.martllm.com/mcp/public`, needs no key and only looks things up:
`list_models`, `get_model` and `quote`. This client uses it for the price check.

## 2. Run it

### Install

```bash
git clone https://github.com/genieincodebottle/generative-ai.git
cd generative-ai/genai-usecases/mcp/martllm_mcp

pip install uv
uv venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell or cmd

uv pip install -r requirements.txt
```

### Keys

Create a `.env` file in this directory:

```bash
# https://martllm.com/signup?ref=agent:genieincodebottle&next=/dashboard/keys
MARTLLM_API_KEY=your-martllm-api-key

# Free key: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your-gemini-api-key
```

### Start the client

```bash
streamlit run gemini_mcp_client.py
```

Open http://localhost:8501. With the budget at 0, ask "Which models make a 5
second video, and what does each cost?", which spends nothing. Then set a
budget, for example 0.25, and ask for a picture or a short video.

## 3. How it works

1. `list_tools()` on the paid server returns every tool. The client offers
   Gemini a short list: the free lookups (`balance`, `list_models`,
   `get_model`, `quote`, `get_job`, `wait_job`), plus `generate_image` and
   `start_video` when the budget is above 0.
2. When Gemini calls a paid tool, the client replaces its `max_cost` with your
   budget, whatever Gemini sent. The server refuses a request whose cost can
   go above `max_cost` before it spends anything.
3. The client also sends the same arguments to `quote` on the keyless server.
   The answer has `cost_usd`, `max_cost_usd` (what is held while it runs) and
   `within_max_cost`. When `within_max_cost` is false the call never leaves the
   client, and Gemini gets the price so it can pick a cheaper model or tell you.
4. For a tool that takes an `idempotency_key` (`start_video`), the client makes
   one from a hash of the arguments, so the same call asked twice is one video.
5. `start_video` returns a job id. Gemini calls `wait_job` with it until the
   video is done, then gives you the link.

## 4. If something goes wrong

| symptom | cause | fix |
|---|---|---|
| `... environment variable not set` | no key in `.env` | add both keys as above |
| `Task failed: ... Invalid, revoked, or expired API key` | wrong MartLLM key | check the key. A wrong key is refused when the session opens |
| "Refused before spending: ... over the $X budget" | the request costs more than your budget | raise the budget, or ask for a cheaper model, a shorter clip or a lower resolution |
| `generate_image is not available` | the budget is 0 | set a budget above 0 |
| A video takes minutes | expected | wait. Gemini waits on the same job id and does not start it again |

## 5. Limitations

- **The budget is per request, not per task.** A task that makes three
  pictures can spend up to three times the budget. To cap a whole task, add up
  the `usage.cost_usd` the paid tools return and stop when it reaches your limit.
- **Only two paid tools are offered.** Music, speech and picture editing work
  the same way: add the tool name to `PAID_TOOLS`. `quote` prices those too.
- **Not run end to end with real keys.** The tool list, the budget check and the
  loop were run against the live servers with scripted model replies and no
  MartLLM key: a $0.001 budget refused a picture priced $0.01836 and a $0.01
  budget refused a 5 second 720p Kling video priced $0.1872, both before
  anything was sent to the paid server; a $1 budget reached it with `max_cost`
  set to 1 and got its sign-in error back as a tool error.
