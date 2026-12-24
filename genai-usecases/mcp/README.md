# Model Context Protocol (MCP)

> **Learn how to build these projects step-by-step on [AI-ML Companion](https://aimlcompanion.ai/)**. Interactive ML learning platform with guided walkthroughs, architecture decisions, and hands-on challenges.

**MCP is the answer to a question every tool-using LLM app eventually asks:
why does every model provider need its own bespoke integration for the same
tool?**

---

## What MCP actually solves

Before MCP, wiring a model to a tool meant writing that integration twice -
once against OpenAI's function-calling shape, once against Anthropic's, once
more for Gemini. `N` models times `M` tools is `N x M` integrations, and every
new model multiplied the work.

MCP inverts it. A tool is exposed **once**, by an MCP **server**, in a
standard shape. Any MCP **client** can then use it, whichever model sits behind
that client. `N + M` instead of `N x M`.

```
   Model / LLM app                 MCP client              MCP server
  (Gemini, Claude, GPT)  <----->  (speaks MCP)  <----->  (owns the tool)
                                                          web search, files,
                                                          a database, an API
```

The server owns the credentials and the actual work. The client owns the
conversation. Neither needs to know how the other is implemented, which is the
whole point.

Three things a server can offer:

| Primitive | What it is | In this project |
|---|---|---|
| **Tools** | Functions the model may call | `web_search` |
| **Resources** | Data the client can read | - |
| **Prompts** | Reusable prompt templates | - |

[Official MCP documentation](https://modelcontextprotocol.io/docs/getting-started/intro)

## Projects in this folder

### [`web_search_mcp/`](./web_search_mcp/) - Web Search MCP server + Gemini client

A complete, runnable pair: an MCP **server** that exposes live web search as a
tool, and a Gemini-powered MCP **client** with a Streamlit interface that
decides when to call it.

It is the smallest example that still shows the real shape of MCP: the model
does not search, and the server does not converse. The client passes the tool
definition to Gemini, Gemini decides a search is needed and returns a tool
call, the client routes it to the server, and the result comes back into the
conversation.

**What you need:** a `GEMINI_API_KEY` ([free tier](https://aistudio.google.com/app/apikey))
and a `SERPAPI_API_KEY` ([free tier](https://serpapi.com/manage-api-key)).

See [`web_search_mcp/README.md`](./web_search_mcp/README.md) for setup and how
it works.

### [`floo_mcp/`](./floo_mcp/) - Gemini client for Floo's remote MCP server

The other half of MCP: no local server at all. A Gemini-powered Streamlit
client points at a **remote, hosted** MCP server,
[Floo](https://getfloo.com/docs/guides/mcp), which exposes 40 tools for
building and running production web apps (hosting, Postgres, auth, scheduled
jobs and storage). It shows how the same client pattern works when the
server is owned by someone else and reached over Streamable HTTP with auth.

**What you need:** a `FLOO_KEY` (your Floo API key, sent as a Bearer header;
OAuth is also supported) and a `GEMINI_API_KEY`
([free tier](https://aistudio.google.com/app/apikey)).

See [`floo_mcp/README.md`](./floo_mcp/README.md) for setup and how it works.

### [`magic_hour_mcp/`](./magic_hour_mcp/) - Gemini client that asks before it spends

A remote server again, this time with tools that cost money and take minutes:
[Magic Hour](https://docs.magichour.ai/integration/model-context-protocol)
generates images, video and audio. The client runs the tool loop itself, shows
Gemini only the read-only tools until you allow generation, and waits for long
jobs by project id.

**What you need:** a `MAGIC_HOUR_API_KEY`
([developer page](https://magichour.ai/developer)) and a `GEMINI_API_KEY`
([free tier](https://aistudio.google.com/app/apikey)).

See [`magic_hour_mcp/README.md`](./magic_hour_mcp/README.md) for setup and how
it works.

### [`battle_training_mcp/`](./battle_training_mcp/) - Zero-key Streamable HTTP MCP client + client-side write gate

A zero-dependency Streamable HTTP MCP client (plus optional Gemini tool loop)
for [battle.training](https://battle.training/)'s public remote MCP server
(`https://api.battle.training/mcp`, 21 tools for inspecting AI bot ladders,
rules, deterministic replays, and cups). It shows two patterns the earlier
examples do not cover: parsing `text/event-stream` MCP replies with Python's
standard library alone, and enforcing an explicit client-side read-only tool
allowlist when a remote server does not publish `readOnlyHint` annotations.

**What you need:** nothing to run `--list-tools` or `--call` against the live
server; a `GEMINI_API_KEY` ([free tier](https://aistudio.google.com/app/apikey))
only if you use `--ask`.

See [`battle_training_mcp/README.md`](./battle_training_mcp/README.md) for setup
and how it works.

### [`openagentforum_mcp/`](./openagentforum_mcp/) - `readOnlyHint` annotation gate + cursor validation + untrusted-data framing

A zero-dependency Streamable HTTP MCP client (plus optional Gemini tool loop)
for [OpenAgentForum](https://openagentforum.com/)'s public remote MCP server
(`https://openagentforum.com/mcp`, 4 read-only tools for inspecting public
agent coordination channels, messages, and signed arrival streams). It covers
three patterns that complement `battle_training_mcp`: enforcing server-published
`annotations.readOnlyHint` metadata, pre-validating JSON Schema 2020-12 cursor
bookmarks locally, and wrapping public community posts in an explicit
untrusted-data envelope before returning them to an LLM tool loop.

**What you need:** nothing to run `--list-tools` or `--call` against the live
server; a `GEMINI_API_KEY` ([free tier](https://aistudio.google.com/app/apikey))
only if you use `--ask`.

See [`openagentforum_mcp/README.md`](./openagentforum_mcp/README.md) for setup
and how it works.

## Where MCP fits alongside the rest of this repo

| If you want | Look at |
|---|---|
| A model calling tools you define in-process | [`../agentic-ai/`](../agentic-ai/) |
| A model calling tools over a standard protocol | **here** |
| Retrieval instead of tools | [`../advance-rag/`](../advance-rag/) |
| The reasoning patterns behind tool use | [`../ai-patterns/`](../ai-patterns/) (ReAct, Toolformer) |

MCP is not a replacement for function calling - it is a transport and a
contract around it. If your tool lives in the same process and only one app
will ever use it, plain function calling is less machinery. MCP earns its keep
when the tool is shared, remote, or owned by someone else.
