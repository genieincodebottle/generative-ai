"""Zero-key Streamable HTTP MCP client + optional Gemini tool loop for battle.training.

Connects directly to https://api.battle.training/mcp over JSON-RPC 2.0
(handling both text/event-stream and application/json responses) using only
the Python standard library for direct CLI calls, plus optional google-genai
integration for natural-language queries.

Because battle.training does not attach MCP readOnlyHint annotations to its
21 tools, this client enforces an explicit client-side READ_ONLY_TOOLS gate
by default so a model cannot create accounts, upload bot versions, or change
payout wallets unless --allow-write is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

MCP_URL = "https://api.battle.training/mcp"
PROTOCOL_VERSION = "2025-03-26"
MAX_ROUNDS = 8

READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "get_started",
    "controller_api",
    "get_starter",
    "get_starter_sub",
    "get_rules",
    "whoami",
    "get_bot",
    "get_ladder",
    "list_matches",
    "get_match",
    "list_ladders",
    "get_cup",
    "get_live",
})

SYSTEM_INSTRUCTION = (
    "You inspect live AI bot competitions on battle.training through its MCP tools. "
    "Use exact numbers returned by the tools (ratings, win-loss-draw records, rules, "
    "and match IDs). Never invent standings or tool results. If a user asks to create "
    "an account, upload a bot, or change settings while write tools are disabled, tell "
    "them to re-run with --allow-write."
)


def parse_streamable_response(raw: str, content_type: str = "") -> dict[str, Any]:
    """Decode a Streamable HTTP MCP body (either SSE `data:` frames or plain JSON)."""
    if "text/event-stream" in content_type.lower() or raw.lstrip().startswith("event:"):
        last_payload: dict[str, Any] | None = None
        for line in raw.splitlines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk and chunk != "[DONE]":
                    last_payload = json.loads(chunk)
        if last_payload is None:
            raise ValueError("Empty text/event-stream payload from MCP server")
        return last_payload
    return json.loads(raw)


class BattleTrainingMCPClient:
    """Minimal Streamable HTTP JSON-RPC 2.0 client for https://api.battle.training/mcp."""

    def __init__(
        self,
        url: str = MCP_URL,
        api_key: str | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.url = url
        self.api_key = api_key if api_key is not None else os.getenv("BATTLE_TRAINING_API_KEY")
        self.timeout = timeout
        self._next_id = 1
        self._session_id: str | None = None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        self._next_id += 1
        if params is not None:
            payload["params"] = params

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "generative-ai-battle-training-mcp/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                raw = resp.read().decode("utf-8", errors="replace")
                msg = parse_streamable_response(raw, resp.headers.get("Content-Type", ""))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"MCP HTTP {exc.code}: {detail}") from exc

        if "error" in msg:
            err = msg["error"]
            raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message')}")
        return msg.get("result", {})

    def initialize(self) -> dict[str, Any]:
        return self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "generative-ai-battle-training-mcp", "version": "1.0.0"},
            },
        )

    def list_tools(self, allow_write: bool = False) -> list[dict[str, Any]]:
        tools = self._rpc("tools/list", {}).get("tools", [])
        if allow_write:
            return tools
        return [t for t in tools if t.get("name") in READ_ONLY_TOOLS]

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        allow_write: bool = False,
    ) -> dict[str, Any]:
        if not allow_write and name not in READ_ONLY_TOOLS:
            raise PermissionError(
                f"Tool '{name}' is blocked in read-only mode. Re-run with --allow-write to permit mutating calls."
            )
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})


def extract_tool_text(result: dict[str, Any]) -> str:
    """Join text blocks from a standard MCP tools/call result."""
    blocks = result.get("content") or []
    parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(parts).strip() if parts else json.dumps(result, indent=2)


def ask_with_gemini(
    prompt: str,
    mcp_client: BattleTrainingMCPClient,
    gemini_client: Any,
    model_name: str = "gemini-2.5-flash",
    allow_write: bool = False,
) -> str:
    """Run a bounded Gemini function-calling loop over the filtered battle.training MCP tools."""
    from google.genai import types

    mcp_client.initialize()
    tools = mcp_client.list_tools(allow_write=allow_write)
    allowed = {t["name"] for t in tools}

    declarations = [
        types.FunctionDeclaration(
            name=t["name"],
            description=t.get("description") or t.get("title") or t["name"],
            parameters_json_schema=t.get("inputSchema") or {"type": "object", "properties": {}},
        )
        for t in tools
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=declarations)],
    )
    contents: list[Any] = [types.Content(role="user", parts=[types.Part(text=prompt)])]

    for _ in range(MAX_ROUNDS):
        response = gemini_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        if not response.function_calls:
            return response.text or ""

        contents.append(response.candidates[0].content)
        tool_parts = []
        for call in response.function_calls:
            if call.name in allowed:
                try:
                    raw_res = mcp_client.call_tool(call.name, dict(call.args or {}), allow_write=allow_write)
                    text = extract_tool_text(raw_res)
                    payload = {"error": text} if raw_res.get("isError") else {"result": text}
                except Exception as exc:
                    payload = {"error": str(exc)}
            else:
                payload = {"error": f"{call.name} is disabled in read-only mode"}
            tool_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response=payload,
                    )
                )
            )
        contents.append(types.Content(role="user", parts=tool_parts))

    return f"Stopped after {MAX_ROUNDS} tool rounds without a final answer."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect battle.training via its public Streamable HTTP MCP server."
    )
    parser.add_argument("--list-tools", action="store_true", help="List available MCP tools.")
    parser.add_argument("--call", metavar="TOOL", help="Call one MCP tool directly without an LLM.")
    parser.add_argument("--args", default="{}", help="JSON arguments object for --call.")
    parser.add_argument("--ask", metavar="PROMPT", help="Ask Gemini using live MCP tools (needs GEMINI_API_KEY).")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model for --ask.")
    parser.add_argument(
        "--allow-write",
        action="store_true",
        help="Unlock mutating MCP tools (account creation, bot uploads, wallet updates).",
    )
    args = parser.parse_args(argv)

    client = BattleTrainingMCPClient()

    if args.list_tools:
        client.initialize()
        tools = client.list_tools(allow_write=args.allow_write)
        mode = "all" if args.allow_write else "read-only"
        print(f"Found {len(tools)} {mode} tools on {client.url}:")
        for tool in tools:
            print(f"  - {tool['name']}: {tool.get('title') or tool.get('description', '')[:80]}")
        return 0

    if args.call:
        try:
            tool_args = json.loads(args.args)
        except json.JSONDecodeError as exc:
            print(f"Invalid --args JSON: {exc}", file=sys.stderr)
            return 2
        client.initialize()
        res = client.call_tool(args.call, tool_args, allow_write=args.allow_write)
        print(extract_tool_text(res))
        return 0

    if args.ask:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("GEMINI_API_KEY environment variable is required for --ask.", file=sys.stderr)
            return 2
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()
        gemini_client = genai.Client(api_key=api_key)
        print(ask_with_gemini(args.ask, client, gemini_client, model_name=args.model, allow_write=args.allow_write))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
