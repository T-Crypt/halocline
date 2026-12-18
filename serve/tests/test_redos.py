"""The bounded-time parsing of document names, data: URLs and image source schemes."""
from __future__ import annotations

import base64
import time
import unittest
from pathlib import Path

from serve.api import documents
from serve.engine.image_source import ImageSources, load_image

HOSTILE = "x" * 100_000
LIMIT_S = 0.5


class PreparedRedos(unittest.TestCase):
    def _timed(self, fn, *args):
        t0 = time.perf_counter()
        try:
            value = fn(*args)
        except ValueError as e:
            value = e
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, LIMIT_S, f"{fn.__name__} took {elapsed:.3f} s")
        return value

    def test_url_name_hostile(self):
        self.assertIsInstance(self._timed(documents._url_name, "a" + "-" * 99_999), str)

    def test_data_url_hostile(self):
        value = self._timed(documents._data_url, "data:;" * 16_667, "file")
        self.assertIsInstance(value, ValueError)

    def test_load_image_hostile_scheme(self):
        value = self._timed(load_image, "ab://" + "x" * 99_995, ImageSources())
        self.assertIsInstance(value, ValueError)

    def test_url_name_valid(self):
        self.assertEqual(documents._url_name("https://example.com/docs/a%20b.pdf?download=1"), "a b.pdf")
        self.assertEqual(documents._url_name(r"C:\notes\readme.txt"), "readme.txt")
        self.assertEqual(documents._url_name("plain"), "plain")
        self.assertEqual(documents._url_name(""), "document")
        self.assertEqual(documents._url_name("https://example.com/"), "document")

    def test_data_url_valid(self):
        self.assertEqual(documents._data_url("data:application/pdf;base64,AAAA", "file"),
                         ("application/pdf", b"\0\0\0"))
        self.assertEqual(documents._data_url("data:text/plain;charset=utf-8,hi%20there", "file"),
                         ("text/plain", b"hi there"))
        self.assertEqual(documents._data_url("data:;base64,AAAA", "file"), ("", b"\0\0\0"))
        self.assertEqual(documents._data_url("AAAA", "file"), ("", b"\0\0\0"))
        self.assertEqual(documents._data_url("data:application/pdf;,AAAA", "file"),
                         ("application/pdf", b"AAAA"))

    def test_load_image_valid_data_url(self):
        png = b"\x89PNG\r\n\x1a\npixels"
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        self.assertEqual(load_image(url, ImageSources()), png)


if __name__ == "__main__":
    unittest.main()
