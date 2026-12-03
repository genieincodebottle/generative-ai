"""SpecStream provider tests. All HTTP responses here are synthetic.

Run: python -m unittest discover -s tests -v
"""
import json
import os
import unittest
from unittest.mock import patch

import requests
from services import search


def response(payload=None, status=200, headers=None):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(payload if payload is not None else {}).encode()
    r.headers["Content-Type"] = "application/json"
    r.headers.update(headers or {})
    return r


def error(code, message):
    return {"error": {"code": code, "message": message, "details": {}}}


SOURCES = {"data": {"sources": [
    {"url": "https://example.com/1", "title": "One", "snippet": "first",
     "published": "2026-11-01", "highlights": ["unused"]},
    {"url": "https://example.com/2", "title": "", "snippet": "",
     "published": None, "highlights": ["second", "part"]},
    {"url": "", "title": "No link", "snippet": "dropped"},
    {"title": "Missing link", "snippet": "dropped"},
    {"url": "javascript:alert(1)", "title": "Bad scheme", "snippet": "dropped"},
    "not a dict",
    {"url": "http://example.com/3", "title": "Three", "snippet": None},
]}}


class SpecStreamTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_listed_only_with_key_and_never_default(self):
        self.assertNotIn("specstream", search.available_providers())
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic"}):
            self.assertIn("specstream", search.available_providers())
            self.assertEqual(search.default_provider(), "duckduckgo")
            with patch.object(search, "_search_duckduckgo", return_value="ddg"), \
                    patch("requests.get") as get:
                self.assertEqual(search.search_sync("question"), "ddg")
                get.assert_not_called()
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic",
                                     "TAVILY_API_KEY": "synthetic"}):
            self.assertEqual(search.default_provider(), "tavily")

    def test_missing_key_makes_no_request(self):
        with patch("requests.get") as get, \
                self.assertRaisesRegex(search.SearchError, "SPECSTREAM_API_KEY"):
            search.search_sync("q", provider="specstream")
        get.assert_not_called()

    def test_request_and_mapping(self):
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic-key"}), \
                patch("requests.get", return_value=response(SOURCES)) as get:
            result = search.search_sync("  question  ", 5, "specstream")
        args, kwargs = get.call_args
        self.assertEqual(args[0], "https://api.specstream.ai/v1/web-search")
        self.assertEqual(kwargs["params"], {"q": "question", "num": 5, "speed": "fast"})
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer synthetic-key"})
        self.assertIs(kwargs["allow_redirects"], False)
        self.assertEqual(result.provider, "specstream")
        self.assertEqual([(r.title, r.link, r.snippet) for r in result.results], [
            ("One", "https://example.com/1", "first"),
            ("https://example.com/2", "https://example.com/2", "second part"),
            ("Three", "http://example.com/3", ""),
        ])

    def test_limits(self):
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic"}):
            with patch("requests.get", return_value=response(SOURCES)):
                self.assertEqual(len(search.search_sync("q", 2, "specstream").results), 2)
            with patch("requests.get", return_value=response(SOURCES)) as get:
                search.search_sync("q", 25, "specstream")
            self.assertEqual(get.call_args.kwargs["params"]["num"], search.SPECSTREAM_MAX_RESULTS)

    def test_top_level_sources_are_not_read(self):
        # Results live under "data"; a body with only top-level sources is empty.
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic"}), \
                patch("requests.get", return_value=response(SOURCES["data"])):
            self.assertEqual(search.search_sync("q", provider="specstream").results, [])

    def test_errors_surface_message_and_do_not_fall_back(self):
        cases = [
            (response(error("invalid_api_key", "Invalid API key."), 401), "Invalid API key"),
            (response(error("insufficient_credit", "Out of credit."), 402), "Out of credit"),
            (response(error("rate_limited", "Too many requests."), 429,
                      {"Retry-After": "7"}), "retry after 7 seconds"),
            (response(status=500), "500"),
            (response(status=302, headers={"Location": "https://elsewhere.example"}), "redirect"),
            (requests.ConnectionError("down"), "down"),
        ]
        for case, message in cases:
            kwargs = {"side_effect": case} if isinstance(case, Exception) else {"return_value": case}
            with self.subTest(message=message), \
                    patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic"}), \
                    patch("requests.get", **kwargs) as get, \
                    patch.object(search, "_search_duckduckgo") as ddg, \
                    self.assertRaisesRegex(search.SearchError, message):
                search.search_sync("q", provider="specstream")
            get.assert_called_once()
            ddg.assert_not_called()

    def test_empty_and_malformed_payloads(self):
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "synthetic"}):
            for payload in ({"data": {"sources": []}}, {"data": {}}, {}, {"data": None}, []):
                with patch("requests.get", return_value=response(payload)):
                    self.assertEqual(search.search_sync("q", provider="specstream").results, [])
            bad = requests.Response()
            bad.status_code = 200
            bad._content = b"not json"
            with patch("requests.get", return_value=bad), self.assertRaises(search.SearchError):
                search.search_sync("q", provider="specstream")


if __name__ == "__main__":
    unittest.main()
