"""TinyFish provider tests. All HTTP responses here are synthetic.

Run: python -m unittest discover -s tests -v
"""
import json
import os
import unittest
from unittest.mock import patch

import requests
from services import search


def response(payload=None, status=200):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(payload if payload is not None else {}).encode()
    r.headers["Content-Type"] = "application/json"
    return r


def page(start, count):
    return {"results": [
        {"position": n, "site_name": "Example", "title": f"Result {n}",
         "url": f"https://example.com/{n}", "snippet": f"snippet {n}"}
        for n in range(start, start + count)
    ], "page": 0}


RESULTS = {"query": "q", "results": [
    {"title": " One ", "url": "https://example.com/1", "snippet": "first", "date": "2026-12-01"},
    {"title": "", "url": "https://example.org/2", "snippet": None},
    {"title": "No url", "snippet": "dropped"},
    {"title": "Bad scheme", "url": "javascript:alert(1)", "snippet": "dropped"},
    "not a dict",
]}


class TinyFishTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_listed_only_with_key_and_never_default(self):
        self.assertNotIn("tinyfish", search.available_providers())
        with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}):
            self.assertIn("tinyfish", search.available_providers())
            self.assertEqual(search.default_provider(), "duckduckgo")

    def test_request_and_mapping(self):
        with patch.dict(os.environ, {"TINYFISH_API_KEY": " synthetic-key \n"}), \
                patch.object(requests, "get", side_effect=[response(RESULTS), response({"results": []})]) as get:
            result = search.search_sync("python asyncio", 5, provider="tinyfish")
        self.assertEqual(result.provider, "tinyfish")
        self.assertEqual([(r.title, r.link, r.snippet) for r in result.results], [
            ("One", "https://example.com/1", "first"),
            ("https://example.org/2", "https://example.org/2", ""),
        ])
        self.assertEqual(get.call_count, 2)
        args, kwargs = get.call_args_list[0]
        self.assertEqual(args, ("https://api.search.tinyfish.ai",))
        self.assertEqual(kwargs["params"], {"query": "python asyncio"})
        self.assertEqual(kwargs["headers"], {"X-API-Key": "synthetic-key",
                                             "X-TF-Client-Name": "genai-web-search-mcp"})
        self.assertFalse(kwargs["allow_redirects"])

    def test_reads_more_pages_until_enough_and_stops_at_three(self):
        with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}), \
                patch.object(requests, "get", side_effect=[
                    response(page(1, 10)), response(page(11, 10))]) as get:
            result = search.search_sync("q", 15, provider="tinyfish")
        self.assertEqual(len(result.results), 15)
        self.assertEqual([c.kwargs["params"].get("page") for c in get.call_args_list], [None, 1])
        with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}), \
                patch.object(requests, "get", side_effect=[response(page(n, 5)) for n in (1, 6, 11, 16)]) as get:
            result = search.search_sync("q", 25, provider="tinyfish")
        self.assertEqual((get.call_count, len(result.results)), (3, 15))

    def test_empty_and_null_results(self):
        for payload in ({"results": []}, {"results": None}, {}):
            with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}), \
                    patch.object(requests, "get", return_value=response(payload)) as get:
                result = search.search_sync("q", 5, provider="tinyfish")
            self.assertEqual(result.results, [])
            self.assertEqual(get.call_count, 1)

    def test_errors_never_fall_back_or_leak_the_key(self):
        key = "synthetic-secret-key"
        for status, hint in ((401, "TINYFISH_API_KEY"), (402, "credits"), (403, "refused"),
                             (429, "rate limit"), (500, "(500)")):
            with patch.dict(os.environ, {"TINYFISH_API_KEY": key}), \
                    patch.object(requests, "get", return_value=response({"error": key}, status)), \
                    patch.object(search, "_search_duckduckgo") as ddg:
                with self.assertRaises(search.SearchError) as caught:
                    search.search_sync("q", 5, provider="tinyfish")
            self.assertIn(hint, str(caught.exception))
            self.assertNotIn(key, str(caught.exception))
            ddg.assert_not_called()
        with patch.dict(os.environ, {"TINYFISH_API_KEY": key}), \
                patch.object(requests, "get", side_effect=requests.ConnectionError(key)):
            with self.assertRaises(search.SearchError) as caught:
                search.search_sync("q", 5, provider="tinyfish")
        self.assertNotIn(key, str(caught.exception))

    def test_bad_key_and_long_query_are_refused_before_any_request(self):
        with patch.object(requests, "get") as get:
            for key in ("SECRET\nKEY", "SECRET-é"):
                with patch.dict(os.environ, {"TINYFISH_API_KEY": key}):
                    with self.assertRaises(search.SearchError) as caught:
                        search.search_sync("q", 5, provider="tinyfish")
                self.assertNotIn("SECRET", str(caught.exception))
            with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}):
                with self.assertRaisesRegex(search.SearchError, "2000"):
                    search.search_sync("q" * 2001, 5, provider="tinyfish")
            get.assert_not_called()

    def test_later_page_failure_keeps_earlier_results(self):
        with patch.dict(os.environ, {"TINYFISH_API_KEY": "synthetic"}), \
                patch.object(requests, "get", side_effect=[response(page(1, 10)), response({}, 500)]):
            result = search.search_sync("q", 20, provider="tinyfish")
        self.assertEqual(len(result.results), 10)


if __name__ == "__main__":
    unittest.main()
