"""SearchApi provider tests. All HTTP responses here are synthetic.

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


def page(start, count):
    return {"organic_results": [
        {"position": n, "title": f"Result {n}", "link": f"https://example.com/{n}",
         "domain": "example.com", "snippet": f"snippet {n}"}
        for n in range(start, start + count)
    ]}


RESULTS = {
    "answer_box": {"answer": "42"},
    "organic_results": [
        {"title": "One", "link": "https://example.com/1", "domain": "example.com",
         "snippet": "first"},
        {"title": "Two", "link": "https://www.google.com/goto?url=CAES-synthetic",
         "domain": "news.example.org", "snippet": "second"},
        {"title": "", "link": "https://www.google.com/goto?url=CAES-other",
         "domain": "blog.example.net", "snippet": None},
        {"title": "No domain", "link": "https://www.google.com/goto?url=CAES-bare",
         "snippet": "kept"},
        {"title": "No link", "snippet": "dropped"},
        {"title": "Bad scheme", "link": "javascript:alert(1)", "snippet": "dropped"},
        "not a dict",
    ],
}


class SearchApiTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_listed_only_with_key_and_never_default(self):
        self.assertNotIn("searchapi", search.available_providers())
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}):
            self.assertIn("searchapi", search.available_providers())
            self.assertEqual(search.default_provider(), "duckduckgo")
            with patch.object(search, "_search_duckduckgo", return_value="ddg"), \
                    patch("requests.get") as get:
                self.assertEqual(search.search_sync("question"), "ddg")
                get.assert_not_called()
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic",
                                     "SERPAPI_API_KEY": "synthetic"}):
            self.assertEqual(search.default_provider(), "serpapi")

    def test_missing_key_makes_no_request(self):
        with patch("requests.get") as get, \
                self.assertRaisesRegex(search.SearchError, "SEARCHAPI_API_KEY"):
            search.search_sync("q", provider="searchapi")
        get.assert_not_called()

    def test_request_and_mapping(self):
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic-key"}), \
                patch("requests.get", return_value=response(RESULTS)) as get:
            result = search.search_sync("  question  ", 4, "searchapi")
        get.assert_called_once()
        args, kwargs = get.call_args
        self.assertEqual(args[0], "https://www.searchapi.io/api/v1/search")
        self.assertEqual(kwargs["params"], {"engine": "google", "q": "question"})
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer synthetic-key"})
        self.assertIs(kwargs["allow_redirects"], False)
        self.assertEqual(result.provider, "searchapi")
        self.assertEqual(result.answer, "42")
        self.assertEqual([(r.title, r.link, r.snippet) for r in result.results], [
            ("One", "https://example.com/1", "first"),
            ("Two (news.example.org)", "https://www.google.com/goto?url=CAES-synthetic",
             "second"),
            ("blog.example.net", "https://www.google.com/goto?url=CAES-other", ""),
            ("No domain", "https://www.google.com/goto?url=CAES-bare", "kept"),
        ])

    def test_location_is_passed_through(self):
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}), \
                patch("requests.get", return_value=response(RESULTS)) as get:
            search.search_sync("pizza", 3, "searchapi", location="Austin,Texas,United States")
        self.assertEqual(get.call_args.kwargs["params"]["location"],
                         "Austin,Texas,United States")

    def test_pages_until_enough_results(self):
        pages = [response(page(1, 10)), response(page(11, 10)), response(page(21, 10))]
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}), \
                patch("requests.get", side_effect=pages) as get:
            result = search.search_sync("q", 15, "searchapi")
        self.assertEqual(get.call_count, 2)
        self.assertNotIn("page", get.call_args_list[0].kwargs["params"])
        self.assertEqual(get.call_args_list[1].kwargs["params"]["page"], 2)
        self.assertEqual(len(result.results), 15)
        self.assertNotIn("num", get.call_args_list[0].kwargs["params"])

    def test_page_limit_and_empty_page_stop(self):
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}):
            with patch("requests.get", side_effect=[response(page(1, 8))] * 5) as get:
                result = search.search_sync("q", 25, "searchapi")
            self.assertEqual(get.call_count, search.SEARCHAPI_MAX_PAGES)
            self.assertEqual(len(result.results), 24)
            with patch("requests.get", side_effect=[response(page(1, 8)),
                                                    response({"organic_results": []})]) as get:
                result = search.search_sync("q", 25, "searchapi")
            self.assertEqual(get.call_count, 2)
            self.assertEqual(len(result.results), 8)

    def test_later_page_failure_keeps_earlier_results(self):
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}), \
                patch("requests.get", side_effect=[response(page(1, 10)),
                                                   requests.ConnectionError("down")]):
            result = search.search_sync("q", 20, "searchapi")
        self.assertEqual(len(result.results), 10)

    def test_no_results_is_empty_not_an_error(self):
        empty = [
            {"error": "Google didn't return any results."},
            {"search_metadata": {"status": "Success"}},
            {"organic_results": []},
        ]
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}):
            for payload in empty:
                with self.subTest(payload=payload), \
                        patch("requests.get", return_value=response(payload)) as get:
                    result = search.search_sync("q", provider="searchapi")
                    self.assertEqual(result.results, [])
                    get.assert_called_once()

    def test_errors_surface_message_and_do_not_fall_back(self):
        cases = [
            (response({"error": "Invalid API key."}, 401), "Invalid API key"),
            (response({"error": "Too many requests."}, 429), "rate limit"),
            (response(status=500), "500"),
            (response({"error": "Unsupported hl parameter."}), "Unsupported hl"),
            (response(status=302, headers={"Location": "https://elsewhere.example"}), "redirect"),
            (requests.ConnectionError("down"), "down"),
        ]
        for case, message in cases:
            kwargs = ({"side_effect": case} if isinstance(case, Exception)
                      else {"return_value": case})
            with self.subTest(message=message), \
                    patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}), \
                    patch("requests.get", **kwargs) as get, \
                    patch.object(search, "_search_duckduckgo") as ddg, \
                    self.assertRaisesRegex(search.SearchError, message):
                search.search_sync("q", provider="searchapi")
            get.assert_called_once()
            ddg.assert_not_called()

    def test_invalid_json_is_an_error(self):
        bad = requests.Response()
        bad.status_code = 200
        bad._content = b"not json"
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "synthetic"}), \
                patch("requests.get", return_value=bad), \
                self.assertRaisesRegex(search.SearchError, "invalid JSON"):
            search.search_sync("q", provider="searchapi")


if __name__ == "__main__":
    unittest.main()
