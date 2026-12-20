"""Offline checks for the opt-in Context.dev web search provider."""
import json
import os
import unittest
from unittest.mock import patch

import requests

from services import search


def response(payload=None, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


class ContextDevTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        http = patch("requests.post")
        self.post = http.start()
        self.addCleanup(http.stop)

    def test_opt_in_even_with_a_key(self):
        os.environ["CONTEXT_DEV_API_KEY"] = "synthetic"
        self.assertIn("contextdev", search.available_providers())
        self.assertEqual(search.default_provider(), "duckduckgo")
        with patch.object(search, "_search_duckduckgo") as ddg:
            search.search_sync("q")
            ddg.assert_called_once_with("q", 5)
        self.post.assert_not_called()

    def test_keyless_request_and_limit(self):
        self.post.return_value = response({"results": [
            {"url": f"https://example.org/{i}"} for i in range(12)
        ]})
        result = search.search_sync("  question  ", 25, "contextdev", location="Paris")
        self.post.assert_called_once_with(
            "https://api.context.dev/v1/search",
            json={"query": "question", "limit": 10},
            headers={}, timeout=30, allow_redirects=False,
        )
        self.assertEqual(result.provider, "contextdev")
        self.assertEqual(len(result.results), 10)

    def test_keyed_request_uses_tool_limit(self):
        os.environ["CONTEXT_DEV_API_KEY"] = "synthetic"
        self.post.return_value = response({"results": []})
        result = search.search_sync("q", 25, "contextdev")
        self.assertEqual(result.results, [])
        args = self.post.call_args.kwargs
        self.assertEqual(args["headers"], {"Authorization": "Bearer synthetic"})
        self.assertEqual(args["json"], {"query": "q", "limit": 25})
        self.assertFalse(args["allow_redirects"])

    def test_maps_valid_hits_in_rank_order(self):
        self.post.return_value = response({"results": [
            None, {}, {"url": 1}, {"url": "javascript:alert(1)"}, {"url": "https://["},
            {"url": "https://user:pass@example.org/"}, {"url": "https://bad host/"},
            {"url": "https://example.org/a", "title": "A", "description": "First",
             "highlights": ["ignored"]},
            {"url": "https://example.org/b", "highlights": ["Two", None, "parts"]},
            {"url": "http://example.org/c", "title": 5, "description": {}},
            {"url": "https://example.org/extra"},
        ]})
        result = search.search_sync("q", 3, "contextdev")
        self.assertEqual(result.results, [
            search.SearchResult("A", "https://example.org/a", "First"),
            search.SearchResult("https://example.org/b", "https://example.org/b", "Two parts"),
            search.SearchResult("http://example.org/c", "http://example.org/c", ""),
        ])

    def test_query_limit_before_http(self):
        with self.assertRaisesRegex(search.SearchError, "500"):
            search.search_sync("x" * 501, provider="contextdev")
        self.post.assert_not_called()
        self.post.return_value = response({"results": []})
        search.search_sync("x" * 500, provider="contextdev")
        self.post.assert_called_once()

    def test_http_errors_do_not_retry_or_change_provider(self):
        os.environ["CONTEXT_DEV_API_KEY"] = "synthetic"
        for status in (302, 401, 402, 403, 429, 500):
            self.post.reset_mock()
            self.post.return_value = response({"message": "synthetic"}, status)
            with self.subTest(status=status), patch.object(search, "_search_duckduckgo") as ddg:
                with self.assertRaisesRegex(search.SearchError, str(status)) as error:
                    search.search_sync("q", provider="contextdev")
                self.assertNotIn("synthetic", str(error.exception))
                self.post.assert_called_once()
                ddg.assert_not_called()

    def test_malformed_responses_and_network_errors(self):
        bad_json = response()
        bad_json._content = b"not json"
        self.post.side_effect = [bad_json, response([]), response({"results": {}}),
                                 requests.Timeout("synthetic")]
        for _ in range(4):
            with self.assertRaises(search.SearchError) as error:
                search.search_sync("q", provider="contextdev")
            self.assertNotIn("synthetic", str(error.exception))


if __name__ == "__main__":
    unittest.main()
