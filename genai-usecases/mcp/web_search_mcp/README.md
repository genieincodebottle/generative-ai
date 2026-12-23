# Gemini MCP client with a remote web-search MCP server

> **Learn how to build this project step-by-step on [AI-ML Companion](https://aimlcompanion.ai/)**. Interactive ML learning platform with guided walkthroughs, architecture decisions, and hands-on challenges.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastMCP](https://img.shields.io/badge/FastMCP-2.8+-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B)
![Key](https://img.shields.io/badge/search-no%20key%20needed-brightgreen)

**A remote MCP server that exposes web search as a tool, and a Streamlit client
that lets Gemini call it. The search half needs no API key at all.**

![The MCP flow](images/mcp_flow.png)

---

## 1. What this shows

MCP separates the thing that *owns a tool* from the thing that *talks to a
model*. The server here owns web search; the client here owns the conversation.
Neither knows how the other is implemented, which is the entire point - point a
different client at this server and it still works.

Concretely, the server exposes three tools:

| Tool | Purpose |
|---|---|
| `web_search` | Search the web, returning formatted results |
| `list_providers` | Which search backends this server can currently use |
| `health_check` | Liveness, naming the provider that would actually be used |

## 2. Search providers - the default needs no key

When no provider is specified, the server uses Tavily if its key is set, then
SerpApi if its key is set, otherwise DuckDuckGo. Parallel, Keenable,
Context.dev, SpecStream, SearchApi and TinyFish are opt-in only:

| Provider | Needs | Notes |
|---|---|---|
| **DuckDuckGo** | **nothing** | the default when no key is set |
| Parallel | nothing | opt-in Unified MCP search with source excerpts |
| Keenable | nothing | opt-in REST search with snippets; a key lifts the hourly limit |
| Context.dev | nothing | opt-in web search with source URLs and descriptions |
| Tavily | a free key | better snippets, and returns a synthesised answer |
| SerpApi | a paid key | real Google SERP features |
| SpecStream | a paid key | opt-in REST search; never the default, even with a key |
| SearchApi | a key | opt-in Google results over REST; never the default, even with a key |
| TinyFish | a key | opt-in TinySearch, a web search API for agents; never the default, even with a key |

An earlier version of this project supported **SerpApi only** and refused to do
anything without `SERPAPI_API_KEY`. That is a hard stop before you have seen a
demo about *MCP* work even once - and API keys get revoked, so the failure
arrives later without warning. DuckDuckGo removes that dependency entirely.

Pick one explicitly if you want to:

```python
# Also available: "parallel", "keenable", "contextdev", "tavily", "serpapi", "specstream",
# "searchapi", "tinyfish"
web_search(query="...", provider="duckduckgo")
```

For example, in the MCP client example below, select Parallel explicitly:

```python
r = await c.call_tool("web_search", {
    "query": "Python asyncio documentation", "num_results": 3,
    "provider": "parallel",
})
print(r.content[0].text)
```

This calls [Parallel's Unified MCP endpoint](https://mcp.parallel.ai/mcp) and
returns source links and excerpts in the same format as the other providers.
No key is required. [Unified MCP search defaults to Fast mode](https://docs.parallel.ai/integrations/mcp).
The result limit is applied locally to the returned sources. Only search is
exposed here, not Parallel's fetch or research tools.

If you explicitly set `PARALLEL_API_KEY`, it is sent as a Bearer credential;
rejected credentials, quota limits and network errors are returned to the
caller. There is no retry with anonymous access or another provider. Selecting
another provider makes no requests to Parallel. Existing explicit choices and
the default selection remain unchanged.

`provider="keenable"` calls [Keenable](https://docs.keenable.ai)'s search API
the same way: no key needed, same result format. Keyless requests allow 1,000
per hour per IP ([rate limits](https://docs.keenable.ai/rate-limits)) and are
logged with the query and IP. Set `KEENABLE_API_KEY` to send it as `X-API-Key`
and lift the hourly limit. Errors are returned to the caller, never retried
with another provider.

`provider="specstream"` calls [SpecStream](https://specstream.ai)'s
`/v1/web-search` endpoint and needs `SPECSTREAM_API_KEY`, sent as a Bearer
credential. It asks for the fast tier (`speed=fast`) and up to 20 results, and
uses each source's snippet, or its highlights when there is no snippet. Setting
the key only makes it available: the default stays as above. A missing key, a
rejected key (401), no credit left (402) or a busy server (429) comes back as a
`Search error` with SpecStream's own message, never retried with another
provider.

`provider="searchapi"` calls [SearchApi](https://www.searchapi.io/docs/google)'s
Google search endpoint and needs `SEARCHAPI_API_KEY`, sent as a Bearer
credential. Google returns up to 10 organic results per page, so asking for
more reads the next pages (at most 3). `location` is passed through, as with
SerpApi, and a featured answer becomes the `Answer` line. Many links come back
as `google.com/goto?url=...` redirects; for those the result title ends with
the publisher's domain, so you can still see the source. Setting the key only
makes it available: the default stays as above. A missing or rejected key
(401) or a rate limit (429) comes back as a `Search error` with SearchApi's own
message, never retried with another provider.

`provider="tinyfish"` calls [TinySearch](https://docs.tinyfish.ai/tinysearch/api/search),
TinyFish's web search API for agents, and needs `TINYFISH_API_KEY`, sent in the
`X-API-Key` header. The API has no result-count parameter, so asking for more
results than one page holds reads the next pages (at most 3). Queries accept up to
2,000 characters. `location` is ignored and results default to US/English.
Requests also send `X-TF-Client-Name: genai-web-search-mcp` so TinyFish can
see where traffic comes from. Setting the key only makes it available: the
default stays as above. A rejected key (401), no credits (402), a refused
request (403) or a rate limit (429) comes back as a `Search error`, never
retried with another provider.

### Try Context.dev without starting a server

[Context.dev](https://docs.context.dev/api-reference/web-scraping/search) is a
search API for finding public web pages. Select `provider="contextdev"` when
you want the MCP tool to return titles, links and short descriptions from its
web index. The tool sends your query and requested result count to Context.dev.
Use public search terms and keep private data out of the query.

After the installation step below, run this example from the
`web_search_mcp` directory. It calls the registered tool in-process, so you
can inspect its output without Gemini or Streamlit.

```python
import asyncio
from fastmcp import Client
from web_search_mcp_server import mcp

async def main():
    async with Client(mcp) as client:
        result = await client.call_tool("web_search", {
            "query": "Python asyncio task groups",
            "provider": "contextdev",
            "num_results": 3,
        })
        print(result.content[0].text)

asyncio.run(main())
```

Look for `(via contextdev)` followed by up to three numbered sources.
[Keyless search](https://docs.context.dev/keyless) is rate limited, free and
capped at 10 results. To use your account credits and request up to the tool's
25-result limit, set `CONTEXT_DEV_API_KEY` in `.env`. Queries may contain up
to 500 characters in either mode. If a request fails, the tool returns a
`Search error`. It never retries anonymously or switches providers.

## 3. Run it

### Install

```bash
git clone https://github.com/genieincodebottle/generative-ai.git
cd generative-ai/genai-usecases/mcp/web_search_mcp

pip install uv
uv venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell or cmd

uv pip install -r requirements.txt
```

### Keys

```bash
cp .env.example .env
```

**The server needs no key.** `GEMINI_API_KEY` is only for the Streamlit client,
which asks Gemini to decide when to call the tool. Free key:
[aistudio.google.com/apikey](https://aistudio.google.com/apikey).

### Two terminals

**Terminal 1 - the MCP server:**

```bash
python web_search_mcp_server.py --host localhost --port 8000
```

It prints the provider it will use, so you know before you send a query:

```
Default provider : duckduckgo
Available        : duckduckgo, parallel, keenable, contextdev
No API key is required - DuckDuckGo is used when no key is set.
```

**Terminal 2 - the Streamlit client:**

```bash
streamlit run gemini_mcp_client.py
```

Then open http://localhost:8501.

![The app](images/app.png)

### Talk to the server without the UI

Useful for checking the server on its own, and it needs no Gemini key:

```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("http://localhost:8000/mcp/") as c:
        print([t.name for t in await c.list_tools()])
        r = await c.call_tool("web_search",
                              {"query": "what is MCP", "num_results": 3})
        print(r.content[0].text)

asyncio.run(main())
```

## 4. Layout

```
web_search_mcp_server.py   the MCP server - THIN, tools only
services/search.py         all the search logic; imports no web framework
gemini_mcp_client.py       Streamlit UI + Gemini function calling
requirements.txt  .env.example
```

`services/search.py` importing no web framework is the rule that matters: it
means the search layer can be exercised with nothing running, and that swapping
MCP for another transport would not touch it.

## 5. If something goes wrong

| symptom | cause | fix |
|---|---|---|
| `Search error: ... 401` on Tavily or SerpApi | key revoked or wrong | drop the key entirely; DuckDuckGo needs none |
| `ModuleNotFoundError: ddgs` | partial install | `uv pip install -r requirements.txt` |
| Client hangs or connection refused | server not running, or wrong port | start Terminal 1 first; the URL ends `/mcp/` |
| `400 Bad Request` opening the URL in a browser | expected | MCP needs a handshake; a plain GET is not one |
| `Search error: The query is empty.` | blank query | that is the guard working |
| `Search error: num_results must be between 1 and 25` | out of range | pick a number in range |
| Gemini errors about the model | a retired model ID | the client uses rolling aliases like `gemini-flash-latest` |

## 6. Honest limitations

- **DuckDuckGo results are scraped, not an official API.** They are fine for a
  demo and can be rate-limited or shaped differently over time. Tavily is the
  better choice for anything real, and its free tier is generous.
- **The server trusts its caller.** There is no auth, no rate limiting and no
  spend guard. It is meant to run on localhost.
- **A tool description is untrusted text** once a client points at a server it
  did not write. Descriptions go straight into the model's context, so treat
  them as data, and gate destructive tools behind human approval.
- **The SerpApi path has not been verified end to end.** It follows the
  documented API but was not run - the key
  available for testing was rejected with a 401, which is what prompted the
  provider chain in the first place.
- **One search per call, no caching.** Repeated identical queries repeat the
  work.

## 7. Service checks

From this directory, run `python -m unittest discover -s tests -v`.
The focused tests use synthetic HTTP responses to check routing, credentials,
MCP errors, JSON/SSE parsing, result limits and request headers. Use the direct
MCP client example above to check live results through the registered tool.
