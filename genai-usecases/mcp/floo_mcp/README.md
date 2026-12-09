# Gemini MCP client with Floo's remote MCP server

> **Learn how to build these projects step-by-step on [AI-ML Companion](https://aimlcompanion.ai/)**. Interactive ML learning platform with guided walkthroughs, architecture decisions, and hands-on challenges.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastMCP](https://img.shields.io/badge/FastMCP-2.8+-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B)

**A Streamlit client that lets Gemini call Floo's hosted MCP server, so an
agent can ship and run a real web app instead of only answering questions.**

---

## 1. What this shows

The [`web_search_mcp`](../web_search_mcp/) example runs its own MCP server
locally. This one shows the other half of MCP: pointing a client at a
**remote, hosted** server that someone else runs.

[Floo](https://getfloo.com/docs/guides/mcp) is a platform for building and
running production web apps with your agent: hosting, Postgres, auth,
scheduled jobs and storage, managed through MCP. Its MCP server is hosted at
`https://api.getfloo.com/mcp` (Streamable HTTP) and exposes 40 tools for
creating apps, databases and deploys, setting env vars and secrets, and
reading logs. The client here owns only the conversation: it passes Floo's
tool definitions to Gemini, Gemini decides a tool is needed and returns a
tool call, and the client routes it to Floo's server.

That is the same shape as `web_search_mcp`, with two differences that matter:

| | `web_search_mcp` | `floo_mcp` (this project) |
|---|---|---|
| Server | you run it locally | Floo hosts it |
| Auth | none (localhost) | `Authorization: Bearer <FLOO_KEY>`, or OAuth |
| Tools | `web_search` and friends | Floo's app, database, deploy and log tools |

## 2. Run it

### Install

```bash
git clone https://github.com/genieincodebottle/generative-ai.git
cd generative-ai/genai-usecases/mcp/floo_mcp

pip install uv
uv venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell or cmd

uv pip install -r requirements.txt
```

### Keys

Create a `.env` file in this directory:

```bash
# Your Floo API key, sent as a Bearer header to the MCP server.
FLOO_KEY=your-floo-api-key

# For the Streamlit client, which asks Gemini to drive the tools.
# Free key: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=<redacted>
```

Floo's server also supports OAuth for interactive clients; the Bearer key
above is the simple path for a script or a local client like this one.

### One terminal

There is no local server to start. Just run the client:

```bash
streamlit run gemini_mcp_client.py
```

Then open http://localhost:8501, describe an app or an operations task
(for example, "list my Floo apps and their deploy status"), and Gemini will
call Floo's tools to do it.

### Talk to the server without the UI

Useful for checking the connection on its own, and it needs no Gemini key:

```python
import asyncio, os
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

async def main():
    transport = StreamableHttpTransport(
        url="https://api.getfloo.com/mcp",
        headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
    )
    async with Client(transport) as c:
        tools = await c.list_tools()
        print(len(tools), [t.name for t in tools][:10])

asyncio.run(main())
```

## 3. Layout

```
gemini_mcp_client.py   Streamlit UI + Gemini function calling, pointed at
                       Floo's remote server with a Bearer FLOO_KEY header
requirements.txt       client-only dependencies; Floo hosts the server
```

## 4. If something goes wrong

| symptom | cause | fix |
|---|---|---|
| `FLOO_KEY environment variable not set` | no key in `.env` | add `FLOO_KEY` as above |
| `401` / `403` from the MCP server | key wrong, revoked, or header missing | check the key; the header is `Authorization: Bearer <FLOO_KEY>` |
| Client hangs or connection refused | wrong URL | the URL is `https://api.getfloo.com/mcp` (Streamable HTTP) |
| `400 Bad Request` opening the URL in a browser | expected | MCP needs a handshake; a plain GET is not one |
| Gemini errors about the model | a retired model ID | the client uses rolling aliases like `gemini-flash-latest` |

## 5. Honest limitations

- **These tools change real infrastructure.** Unlike a search tool, Floo's
  tools create, deploy and modify production apps and databases. Review what
  the model proposes, and gate destructive tools behind human approval.
- **A tool description is untrusted text** once a client points at a server
  it did not write. Descriptions go straight into the model's context, so
  treat them as data.
- **The exact tool list can change** as Floo ships; the client asks the
  server with `list_tools()` at connect time rather than hardcoding names.
- **Not verified end to end here.** The client follows the documented Floo
  MCP connection (Streamable HTTP plus Bearer auth, see
  https://getfloo.com/docs/guides/mcp) and the same FastMCP client pattern
  as `web_search_mcp`; a live run needs your own `FLOO_KEY`.
