"""Web search providers, with no MCP or web framework in sight.

Import nothing from `fastmcp`, `streamlit` or `fastapi` here. That rule is what
lets the whole search layer be tested with no server running, and it is why the
MCP tool in `web_search_mcp_server.py` is a thin wrapper over these functions.

Nine providers, with different setup requirements:

    DuckDuckGo   no key at all        <- the default
    Parallel     no key, opt-in       <- Unified MCP search
    Keenable     no key, opt-in       <- REST search, optional key
    Context.dev  no key, opt-in       <- web search, optional key
    Tavily       free key             <- better snippets, built for RAG
    SerpApi      paid key             <- real Google SERP features
    SpecStream   paid key, opt-in     <- REST search with dated sources
    SearchApi    key, opt-in          <- Google results over REST
    TinyFish     key, opt-in          <- TinySearch, a search API for agents

The original server supported SerpApi only, and refused to do anything without
`SERPAPI_API_KEY`. That is a hard stop before a reader has seen the project
work even once, which is the wrong first experience for a demo about MCP
rather than about search.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field


class SearchError(RuntimeError):
    """No provider could answer, with a reason worth reading."""


@dataclass
class SearchResult:
    title: str
    link: str
    snippet: str


@dataclass
class SearchResponse:
    query: str
    provider: str
    results: list[SearchResult] = field(default_factory=list)
    answer: str = ""


# --------------------------------------------------------------------------
# Provider availability
# --------------------------------------------------------------------------

def tavily_key() -> str | None:
    return os.getenv("TAVILY_API_KEY") or None


def serpapi_key() -> str | None:
    return os.getenv("SERPAPI_API_KEY") or None


def specstream_key() -> str | None:
    return os.getenv("SPECSTREAM_API_KEY") or None


def searchapi_key() -> str | None:
    return os.getenv("SEARCHAPI_API_KEY") or None


def tinyfish_key() -> str | None:
    return os.getenv("TINYFISH_API_KEY", "").strip() or None


def available_providers() -> list[str]:
    """Which providers can actually run right now.

    DuckDuckGo is always listed: it needs no key. That is the point.
    """
    providers = ["duckduckgo", "parallel", "keenable", "contextdev"]
    if tavily_key():
        providers.append("tavily")
    if serpapi_key():
        providers.append("serpapi")
    if specstream_key():
        providers.append("specstream")
    if searchapi_key():
        providers.append("searchapi")
    if tinyfish_key():
        providers.append("tinyfish")
    return providers


def default_provider() -> str:
    """Prefer a real search API when a key exists, else DuckDuckGo."""
    for name in ("tavily", "serpapi"):
        if name in available_providers():
            return name
    return "duckduckgo"


# --------------------------------------------------------------------------
# Providers. Each is synchronous and blocking; `search()` runs them off-thread.
# --------------------------------------------------------------------------

def _search_duckduckgo(query: str, num_results: int) -> SearchResponse:
    try:
        from ddgs import DDGS
    except ImportError as exc:                       # pragma: no cover
        raise SearchError(
            "DuckDuckGo search needs the `ddgs` package: pip install ddgs"
        ) from exc

    hits = list(DDGS().text(query, max_results=num_results))
    return SearchResponse(
        query=query,
        provider="duckduckgo",
        results=[
            SearchResult(
                title=h.get("title", ""),
                link=h.get("href", "") or h.get("link", ""),
                snippet=h.get("body", ""),
            )
            for h in hits
        ],
    )


# The endpoint is fixed: caller-supplied URLs or transports are not accepted.
PARALLEL_MCP_URL = "https://mcp.parallel.ai/mcp"
PARALLEL_USER_AGENT = (
    "generative-ai-web-search-mcp/1.0 "
    "(https://github.com/genieincodebottle/generative-ai)"
)


def _parallel_sse_messages(response):
    """Yield complete SSE messages without waiting for EOF or a full chunk."""
    import json

    line = bytearray()
    data = []
    event = "message"
    skip_lf = False
    # A larger requests chunk can wait for more bytes on a still-open stream.
    # Decode complete lines, so UTF-8 characters can span arbitrary reads.
    for chunk in response.iter_content(chunk_size=1):
        for byte in chunk:
            if skip_lf and byte == 10:
                skip_lf = False
                continue
            skip_lf = byte == 13
            if byte not in (10, 13):
                line.append(byte)
                continue
            text = line.decode("utf-8")
            line.clear()
            if not text:
                if data and event in ("", "message"):
                    yield json.loads("\n".join(data))
                data = []
                event = "message"
            elif text.startswith("data:"):
                data.append(text[5:].removeprefix(" "))
            elif text.startswith("event:"):
                event = text[6:].removeprefix(" ")


def _parallel_rpc(response, request_id: int) -> dict:
    """Read a matching JSON/SSE reply, closing it even if the stream stays open."""
    with response:
        response.raise_for_status()
        if response.is_redirect:
            raise SearchError("Parallel MCP redirects are not supported.")
        media_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        messages = (_parallel_sse_messages(response) if media_type == "text/event-stream"
                    else [response.json()])
        for message in messages:
            if isinstance(message, dict) and message.get("id") == request_id:
                if "error" in message:
                    raise SearchError(f"Parallel MCP error: {message['error']}")
                if isinstance(message.get("result"), dict):
                    return message["result"]
        raise SearchError("Parallel MCP returned no matching result.")


def _parallel_results(payload: dict, query: str, num_results: int) -> SearchResponse:
    import json

    if payload.get("isError"):
        detail = " ".join(c.get("text", "") for c in payload.get("content", [])
                          if c.get("type") == "text")
        raise SearchError(f"Parallel search failed: {detail}")
    data = payload.get("structuredContent")
    if data is None:
        # Older MCP servers return their JSON in a text content block.
        for block in payload.get("content", []):
            if block.get("type") == "text":
                data = json.loads(block["text"])
                break
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise SearchError("Parallel search returned an invalid results payload.")
    results = []
    for hit in data["results"][:num_results]:
        if (not isinstance(hit, dict) or not isinstance(hit.get("url"), str)
                or not hit["url"].startswith(("https://", "http://"))
                or not isinstance(hit.get("excerpts"), list)
                or not all(isinstance(s, str) for s in hit["excerpts"])
                or not isinstance(hit.get("title") or "", str)):
            raise SearchError("Parallel search returned an invalid result.")
        results.append(SearchResult(title=hit.get("title") or hit["url"],
                                    link=hit["url"],
                                    snippet="\n".join(hit["excerpts"])))
    return SearchResponse(query=query, provider="parallel", results=results)


def _search_parallel(query: str, num_results: int) -> SearchResponse:
    """Opt-in Unified MCP search, anonymous unless a key is explicitly set.

    This small blocking client uses only request/reply POSTs, not a background
    GET stream. It exposes search only, not the remote server's other tools.
    """
    import requests

    try:
        with requests.Session() as session:
            # Session defaults cover initialization, notification and teardown too.
            session.headers.update({"User-Agent": PARALLEL_USER_AGENT,
                                    "Accept": "application/json, text/event-stream"})
            if os.getenv("PARALLEL_API_KEY"):
                session.headers["Authorization"] = f"Bearer {os.environ['PARALLEL_API_KEY']}"

            def post(method, request_id=None, params=None):
                body = {"jsonrpc": "2.0", "method": method}
                if request_id is not None:
                    body["id"] = request_id
                if params is not None:
                    body["params"] = params
                return session.post(PARALLEL_MCP_URL, json=body,
                                    timeout=(10, 60), allow_redirects=False, stream=True)

            initialized = post("initialize", 1, {
                "protocolVersion": "2025-03-26", "capabilities": {},
                "clientInfo": {"name": "generative-ai-web-search-mcp", "version": "1.0"},
            })
            session_id = initialized.headers.get("Mcp-Session-Id")
            if session_id:
                session.headers["Mcp-Session-Id"] = session_id
            failed = True
            try:
                init = _parallel_rpc(initialized, 1)
                if init.get("protocolVersion") != "2025-03-26":
                    raise SearchError("Parallel MCP returned an unsupported protocol version.")
                session.headers["MCP-Protocol-Version"] = init["protocolVersion"]
                with post("notifications/initialized") as notice:
                    if notice.status_code != 202:
                        notice.raise_for_status()
                        raise SearchError("Parallel MCP did not accept initialization.")
                tools = _parallel_rpc(post("tools/list", 2), 2)
                if not any(t.get("name") == "web_search" for t in tools.get("tools", [])):
                    raise SearchError("Parallel MCP does not offer web_search.")
                payload = _parallel_rpc(post("tools/call", 3, {
                    "name": "web_search",
                    "arguments": {"objective": query, "search_queries": [query]},
                }), 3)
                result = _parallel_results(payload, query, num_results)
                failed = False
                return result
            finally:
                if session_id:
                    try:
                        with session.delete(PARALLEL_MCP_URL, timeout=(10, 30),
                                            allow_redirects=False, stream=True) as closed:
                            # MCP permits servers without session termination.
                            if closed.status_code not in (404, 405):
                                closed.raise_for_status()
                                if closed.is_redirect:
                                    raise SearchError("Parallel MCP teardown redirected.")
                    except (requests.RequestException, SearchError):
                        if not failed:
                            raise
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        raise SearchError(f"Parallel MCP request failed: {exc}") from exc


# Keyless calls go to the public endpoint; KEENABLE_API_KEY switches to the
# keyed one. The title header names this app on keyless requests.
KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
KEENABLE_PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEENABLE_TITLE = "generative-ai-web-search-mcp"
KEENABLE_MAX_RESULTS = 10


def _search_keenable(query: str, num_results: int) -> SearchResponse:
    """Opt-in Keenable search, keyless unless KEENABLE_API_KEY is set.

    Errors are raised, never answered by another provider.
    """
    import requests

    key = os.getenv("KEENABLE_API_KEY") or None
    headers = {"X-Keenable-Title": KEENABLE_TITLE}
    if key:
        headers["X-API-Key"] = key
    try:
        response = requests.post(
            KEENABLE_SEARCH_URL if key else KEENABLE_PUBLIC_SEARCH_URL,
            json={"query": query, "max_results": min(num_results, KEENABLE_MAX_RESULTS)},
            headers=headers,
            timeout=30,
            allow_redirects=False,
        )
        if response.is_redirect:
            raise SearchError("Keenable redirects are not supported.")
        if response.status_code in (401, 403):
            raise SearchError(
                f"Keenable rejected the request ({response.status_code}). Check "
                "KEENABLE_API_KEY, or unset it to use the keyless tier."
            )
        if response.status_code == 429:
            raise SearchError(
                "Keenable rate limit reached (429). The keyless tier allows "
                "1,000 requests per hour per IP; set KEENABLE_API_KEY to lift it."
            )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SearchError(f"Keenable request failed: {exc}") from exc

    results = []
    for hit in payload.get("results") or []:
        if not isinstance(hit, dict):
            continue
        url = hit.get("url")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        results.append(SearchResult(title=hit.get("title") or url, link=url,
                                    snippet=hit.get("snippet") or ""))
    return SearchResponse(query=query, provider="keenable", results=results[:num_results])


CONTEXT_DEV_SEARCH_URL = "https://api.context.dev/v1/search"
CONTEXT_DEV_KEYLESS_LIMIT = 10


def _search_contextdev(query: str, num_results: int) -> SearchResponse:
    """Search the Context.dev web index only when explicitly selected."""
    from urllib.parse import urlsplit

    import requests

    if len(query) > 500:
        raise SearchError("Context.dev web searches accept up to 500 characters.")

    key = os.getenv("CONTEXT_DEV_API_KEY", "").strip()
    limit = num_results if key else min(num_results, CONTEXT_DEV_KEYLESS_LIMIT)
    try:
        response = requests.post(
            CONTEXT_DEV_SEARCH_URL,
            json={"query": query, "limit": limit},
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=30,
            allow_redirects=False,
        )
        if response.status_code != 200:
            hint = {
                401: "Check CONTEXT_DEV_API_KEY.",
                402: "Check your Context.dev credit balance.",
                403: "Check your Context.dev access permissions.",
                429: "Rate limit reached. Try again later.",
            }.get(response.status_code, "")
            raise SearchError(
                f"Context.dev search failed ({response.status_code}). {hint}".strip()
            )
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        # The MCP tool returns errors as text. Keep headers and raw responses private.
        raise SearchError("Context.dev request failed or returned invalid JSON.") from exc

    hits = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(hits, list):
        raise SearchError("Context.dev returned an invalid results list.")

    results = []
    for hit in hits:
        if not isinstance(hit, dict) or not isinstance(hit.get("url"), str):
            continue
        url = hit["url"].strip()
        try:
            parts = urlsplit(url)
        except ValueError:
            continue
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or any(c.isspace() for c in url)):
            continue
        title = hit.get("title")
        snippet = hit.get("description")
        if not isinstance(snippet, str) or not snippet.strip():
            highlights = hit.get("highlights")
            snippet = ""
            if isinstance(highlights, list):
                snippet = " ".join(h for h in highlights if isinstance(h, str))
        results.append(SearchResult(
            title=title.strip() if isinstance(title, str) and title.strip() else url,
            link=url, snippet=snippet,
        ))
        if len(results) == limit:
            break
    return SearchResponse(query=query, provider="contextdev", results=results)


# SpecStream is opt-in even when its key is set: default_provider() never
# picks it. speed=fast is the cheaper tier; results sit under data.sources.
SPECSTREAM_SEARCH_URL = "https://api.specstream.ai/v1/web-search"
SPECSTREAM_MAX_RESULTS = 20


def _specstream_error_message(response) -> str:
    """The `error.message` of a SpecStream error body, or "" if there is none."""
    try:
        payload = response.json()
    except ValueError:
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else ""


def _search_specstream(query: str, num_results: int) -> SearchResponse:
    """Opt-in SpecStream search. Needs SPECSTREAM_API_KEY.

    Errors are raised, never answered by another provider.
    """
    import requests

    key = specstream_key()
    if not key:
        raise SearchError("SPECSTREAM_API_KEY is not set.")

    try:
        response = requests.get(
            SPECSTREAM_SEARCH_URL,
            params={"q": query,
                    "num": min(num_results, SPECSTREAM_MAX_RESULTS),
                    "speed": "fast"},
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
            allow_redirects=False,
        )
        if response.is_redirect:
            raise SearchError("SpecStream redirects are not supported.")
        if response.status_code >= 400:
            hint = {
                401: "Check SPECSTREAM_API_KEY.",
                402: "The SpecStream account is out of credit.",
                429: "SpecStream is busy; retry after "
                     f"{response.headers.get('Retry-After', 'a few')} seconds.",
            }.get(response.status_code, "")
            detail = _specstream_error_message(response)
            raise SearchError(" ".join(part for part in (
                f"SpecStream rejected the request ({response.status_code}).",
                detail, hint) if part))
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SearchError(f"SpecStream request failed: {exc}") from exc

    data = payload.get("data") if isinstance(payload, dict) else None
    sources = data.get("sources") if isinstance(data, dict) else None
    results = []
    for hit in sources if isinstance(sources, list) else []:
        if not isinstance(hit, dict):
            continue
        url = hit.get("url")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        snippet = hit.get("snippet")
        if not isinstance(snippet, str) or not snippet:
            highlights = hit.get("highlights")
            snippet = " ".join(h for h in highlights if isinstance(h, str)) \
                if isinstance(highlights, list) else ""
        results.append(SearchResult(title=hit.get("title") or url, link=url,
                                    snippet=snippet))
    return SearchResponse(query=query, provider="specstream", results=results[:num_results])


# SearchApi is opt-in even when its key is set: default_provider() never
# picks it. Google serves up to 10 organic results per page, so larger requests
# read the next pages, up to SEARCHAPI_MAX_PAGES.
SEARCHAPI_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
SEARCHAPI_MAX_PAGES = 3
SEARCHAPI_NO_RESULTS = "Google didn't return any results."


def _searchapi_page(key: str, query: str, page: int,
                    location: str | None) -> dict:
    """One page of SearchApi Google results; {} when Google found nothing."""
    import requests

    params = {"engine": "google", "q": query}
    if page > 1:
        params["page"] = page
    if location:
        params["location"] = location
    try:
        response = requests.get(
            SEARCHAPI_SEARCH_URL,
            params=params,
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
            allow_redirects=False,
        )
        if response.is_redirect:
            raise SearchError("SearchApi redirects are not supported.")
        try:
            payload = response.json()
        except ValueError:
            payload = None
        error = payload.get("error") if isinstance(payload, dict) else None
        if response.status_code >= 400:
            hint = {
                401: "Check SEARCHAPI_API_KEY.",
                429: "SearchApi rate limit reached; try again later.",
            }.get(response.status_code, "")
            raise SearchError(" ".join(part for part in (
                f"SearchApi rejected the request ({response.status_code}).",
                error if isinstance(error, str) else "", hint) if part))
        if not isinstance(payload, dict):
            raise SearchError("SearchApi returned invalid JSON.")
    except requests.RequestException as exc:
        raise SearchError(f"SearchApi request failed: {exc}") from exc
    if error == SEARCHAPI_NO_RESULTS:
        return {}
    if error:
        raise SearchError(f"SearchApi search failed: {error}")
    return payload


def _search_searchapi(query: str, num_results: int,
                      location: str | None = None) -> SearchResponse:
    """Opt-in SearchApi (Google) search. Needs SEARCHAPI_API_KEY.

    Errors are raised, never answered by another provider. If a later page
    fails, the results already read are returned.
    """
    key = searchapi_key()
    if not key:
        raise SearchError("SEARCHAPI_API_KEY is not set.")

    answer = ""
    results = []
    for page in range(1, SEARCHAPI_MAX_PAGES + 1):
        try:
            payload = _searchapi_page(key, query, page, location)
        except SearchError:
            if page == 1:
                raise
            break
        if page == 1:
            box = payload.get("answer_box")
            if isinstance(box, dict):
                answer = box.get("answer") or box.get("snippet") or ""
                answer = answer if isinstance(answer, str) else ""
        hits = payload.get("organic_results")
        if not isinstance(hits, list) or not hits:
            break
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            url = hit.get("link")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            title = hit.get("title") if isinstance(hit.get("title"), str) else ""
            # Many links are google.com/goto redirects; name the real site.
            domain = hit.get("domain")
            if url.startswith("https://www.google.com/goto?") and isinstance(domain, str) \
                    and domain:
                title = f"{title} ({domain})" if title else domain
            snippet = hit.get("snippet")
            results.append(SearchResult(title=title or url, link=url,
                                        snippet=snippet if isinstance(snippet, str) else ""))
        if len(results) >= num_results:
            break
    return SearchResponse(query=query, provider="searchapi", answer=answer,
                          results=results[:num_results])


# TinyFish is opt-in even when its key is set: default_provider() never picks
# it. The API has no count parameter, so pages are read until enough results.
TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
TINYFISH_MAX_PAGES = 3
TINYFISH_MAX_QUERY = 2000


def _tinyfish_page(key: str, query: str, page: int) -> list:
    """One page of TinySearch results (page numbers start at 0)."""
    import requests

    params = {"query": query}
    if page:
        params["page"] = page
    try:
        response = requests.get(
            TINYFISH_SEARCH_URL,
            params=params,
            headers={"X-API-Key": key, "X-TF-Client-Name": "genai-web-search-mcp"},
            timeout=30,
            allow_redirects=False,
        )
        if response.status_code != 200:
            hint = {
                401: "Check TINYFISH_API_KEY.",
                402: "No TinyFish credits left.",
                403: "TinyFish refused the request.",
                429: "TinyFish rate limit reached; try again later.",
            }.get(response.status_code, "")
            raise SearchError(
                f"TinyFish search failed ({response.status_code}). {hint}".strip())
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        # The MCP tool returns errors as text. Keep headers and raw responses private.
        raise SearchError("TinyFish request failed or returned invalid JSON.") from exc
    hits = payload.get("results") if isinstance(payload, dict) else None
    if hits is None:
        return []
    if not isinstance(hits, list):
        raise SearchError("TinyFish returned an invalid results list.")
    return hits


def _search_tinyfish(query: str, num_results: int) -> SearchResponse:
    """Opt-in TinySearch (TinyFish) web search. Needs TINYFISH_API_KEY.

    No location or language is sent, so results default to US/English.
    Errors are raised, never answered by another provider.
    """
    key = tinyfish_key()
    if not key:
        raise SearchError("TINYFISH_API_KEY is not set.")
    # requests quotes a malformed header value in its error text.
    if not all("!" <= c <= "~" for c in key):
        raise SearchError("TINYFISH_API_KEY contains characters a header cannot carry.")
    if len(query) > TINYFISH_MAX_QUERY:
        raise SearchError(f"TinyFish searches accept up to {TINYFISH_MAX_QUERY} characters.")

    results = []
    for page in range(TINYFISH_MAX_PAGES):
        try:
            hits = _tinyfish_page(key, query, page)
        except SearchError:
            if page == 0:
                raise
            break
        if not hits:
            break
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            url = hit.get("url")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            title = hit.get("title")
            snippet = hit.get("snippet")
            results.append(SearchResult(
                title=title.strip() if isinstance(title, str) and title.strip() else url,
                link=url, snippet=snippet if isinstance(snippet, str) else ""))
        if len(results) >= num_results:
            break
    return SearchResponse(query=query, provider="tinyfish", results=results[:num_results])


def _search_tavily(query: str, num_results: int) -> SearchResponse:
    import requests

    key = tavily_key()
    if not key:
        raise SearchError("TAVILY_API_KEY is not set.")

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": key,
            "query": query,
            "max_results": num_results,
            "include_answer": True,
        },
        timeout=30,
    )
    if response.status_code == 401:
        raise SearchError(
            "Tavily rejected the key (401). Check TAVILY_API_KEY, or drop it "
            "entirely and use the duckduckgo provider, which needs no key."
        )
    response.raise_for_status()
    payload = response.json()

    return SearchResponse(
        query=query,
        provider="tavily",
        answer=payload.get("answer") or "",
        results=[
            SearchResult(
                title=r.get("title", ""),
                link=r.get("url", ""),
                snippet=r.get("content", ""),
            )
            for r in payload.get("results", [])
        ],
    )


def _search_serpapi(query: str, num_results: int,
                    location: str | None = None) -> SearchResponse:
    import requests

    key = serpapi_key()
    if not key:
        raise SearchError("SERPAPI_API_KEY is not set.")

    params = {
        "q": query, "api_key": key, "hl": "en", "gl": "us",
        "google_domain": "google.com", "device": "desktop", "safe": "active",
        "num": min(num_results, 100), "output": "json",
    }
    if location:
        params["location"] = location

    response = requests.get("https://serpapi.com/search", params=params,
                            timeout=30)
    if response.status_code == 401:
        raise SearchError(
            "SerpApi rejected the key (401). Keys are revoked when "
            "regenerated. Use the duckduckgo provider, which needs no key."
        )
    response.raise_for_status()
    payload = response.json()

    answer = ""
    if "answer_box" in payload:
        box = payload["answer_box"]
        answer = box.get("answer") or box.get("snippet") or ""

    return SearchResponse(
        query=query,
        provider="serpapi",
        answer=answer,
        results=[
            SearchResult(
                title=r.get("title", ""),
                link=r.get("link", ""),
                snippet=r.get("snippet", ""),
            )
            for r in payload.get("organic_results", [])[:num_results]
        ],
    )


# --------------------------------------------------------------------------
# The public surface
# --------------------------------------------------------------------------

MAX_RESULTS = 25


def validate(query: str, num_results: int) -> tuple[str, int]:
    text = (query or "").strip()
    if not text:
        raise SearchError("The query is empty.")
    if not 1 <= num_results <= MAX_RESULTS:
        raise SearchError(
            f"num_results must be between 1 and {MAX_RESULTS}, got {num_results}."
        )
    return text, num_results


def search_sync(query: str, num_results: int = 5, provider: str | None = None,
                location: str | None = None) -> SearchResponse:
    """Run one search. Blocking; `search()` is the async wrapper."""
    query, num_results = validate(query, num_results)
    provider = provider or default_provider()

    if provider == "duckduckgo":
        return _search_duckduckgo(query, num_results)
    if provider == "parallel":
        return _search_parallel(query, num_results)
    if provider == "keenable":
        return _search_keenable(query, num_results)
    if provider == "contextdev":
        return _search_contextdev(query, num_results)
    if provider == "tavily":
        return _search_tavily(query, num_results)
    if provider == "serpapi":
        return _search_serpapi(query, num_results, location)
    if provider == "specstream":
        return _search_specstream(query, num_results)
    if provider == "searchapi":
        return _search_searchapi(query, num_results, location)
    if provider == "tinyfish":
        return _search_tinyfish(query, num_results)
    raise SearchError(
        f"Unknown provider: {provider}. "
        f"Available: {', '.join(available_providers())}"
    )


async def search(query: str, num_results: int = 5, provider: str | None = None,
                 location: str | None = None) -> SearchResponse:
    """Async wrapper, so the MCP tool never blocks its event loop."""
    return await asyncio.to_thread(search_sync, query, num_results, provider,
                                   location)


def format_results(response: SearchResponse) -> str:
    """Render a response as the plain text an LLM reads well."""
    lines = [f"Search results for: '{response.query}'  (via {response.provider})",
             "=" * 50]

    if response.answer:
        lines += ["", "Answer:", response.answer, ""]

    if not response.results:
        lines.append("No results.")
        return "\n".join(lines)

    for i, result in enumerate(response.results, 1):
        lines.append(f"\n{i}. {result.title}")
        lines.append(f"   Link: {result.link}")
        lines.append(f"   Description: {result.snippet}")

    return "\n".join(lines)
