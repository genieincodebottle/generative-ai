"""Unit tests for the battle.training Streamable HTTP MCP client."""

from __future__ import annotations

import json
import sys
import types as pytypes
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client as bt


class FakeResponse:
    def __init__(self, body: str, content_type: str = "text/event-stream", session_id: str | None = None):
        self._body = body.encode("utf-8")
        self.headers = {"Content-Type": content_type}
        if session_id:
            self.headers["Mcp-Session-Id"] = session_id

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestBattleTrainingMCPClient(unittest.TestCase):
    def test_parse_sse_and_json_responses(self):
        sse = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
        self.assertEqual(bt.parse_streamable_response(sse, "text/event-stream")["result"], {"ok": True})
        plain = '{"jsonrpc":"2.0","id":2,"result":{"count":21}}'
        self.assertEqual(bt.parse_streamable_response(plain, "application/json")["result"], {"count": 21})

    def test_read_only_gate_filters_and_blocks_mutating_tools(self):
        tools_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "tools": [
                    {"name": "get_ladder", "title": "Ladder"},
                    {"name": "upload_version", "title": "Upload controller version"},
                    {"name": "set_payout_wallet", "title": "Set payout wallet"},
                ]
            },
        }
        sse_body = f"event: message\ndata: {json.dumps(tools_payload)}\n\n"
        mcp = bt.BattleTrainingMCPClient(api_key="")

        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(sse_body, session_id="sess_1")):
            ro_tools = mcp.list_tools(allow_write=False)
            self.assertEqual([t["name"] for t in ro_tools], ["get_ladder"])
            self.assertEqual(mcp._session_id, "sess_1")

        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(sse_body)):
            all_tools = mcp.list_tools(allow_write=True)
            self.assertEqual(len(all_tools), 3)

        with self.assertRaises(PermissionError):
            mcp.call_tool("upload_version", {"bot": "demo", "label": "v1", "source": ""}, allow_write=False)

    def test_gemini_loop_executes_read_only_and_refuses_write_tool(self):
        # Provide lightweight google.genai.types stubs so tests run without network or SDK install.
        fake_types = pytypes.SimpleNamespace(
            FunctionDeclaration=lambda **kw: kw,
            Tool=lambda **kw: kw,
            GenerateContentConfig=lambda **kw: kw,
            Content=lambda **kw: kw,
            Part=lambda **kw: kw,
            FunctionResponse=lambda **kw: kw,
        )
        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.types = fake_types
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai

        mcp = mock.MagicMock(spec=bt.BattleTrainingMCPClient)
        mcp.list_tools.return_value = [
            {"name": "get_ladder", "description": "Get standings", "inputSchema": {"type": "object", "properties": {}}}
        ]
        mcp.call_tool.return_value = {"content": [{"type": "text", "text": "#1 bot-alpha 2100"}]}

        # Round 1: model tries one allowed tool and one blocked tool; Round 2: model returns final text.
        call_ok = pytypes.SimpleNamespace(id="c1", name="get_ladder", args={})
        call_blocked = pytypes.SimpleNamespace(id="c2", name="create_account", args={"handle": "x"})
        resp1 = pytypes.SimpleNamespace(
            function_calls=[call_ok, call_blocked],
            candidates=[pytypes.SimpleNamespace(content={"role": "model", "parts": []})],
            text="",
        )
        resp2 = pytypes.SimpleNamespace(function_calls=[], candidates=[], text="Top bot is bot-alpha at 2100.")
        gemini = mock.MagicMock()
        gemini.models.generate_content.side_effect = [resp1, resp2]

        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            answer = bt.ask_with_gemini("Who leads the ladder?", mcp, gemini, allow_write=False)

        self.assertEqual(answer, "Top bot is bot-alpha at 2100.")
        mcp.call_tool.assert_called_once_with("get_ladder", {}, allow_write=False)
        # Verify the second call received the blocked-tool error payload back in contents.
        sent_contents = gemini.models.generate_content.call_args_list[1].kwargs["contents"]
        tool_responses = [p["function_response"] for p in sent_contents[-1]["parts"]]
        self.assertEqual(tool_responses[0]["response"], {"result": "#1 bot-alpha 2100"})
        self.assertIn("disabled in read-only mode", tool_responses[1]["response"]["error"])


if __name__ == "__main__":
    unittest.main()
