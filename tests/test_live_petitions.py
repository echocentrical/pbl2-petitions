"""The open-petition refresh, against the real petitions API (needs internet access)."""
from functools import partial
from http.server import ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from website.build_petitions import fetch_open

spec = importlib.util.spec_from_file_location('website_server', Path(__file__).resolve().parents[1] / 'src' / 'website' / 'server.py')
website = importlib.util.module_from_spec(spec)
spec.loader.exec_module(website)

UNREACHABLE = 'http://127.0.0.1:9/petitions.json?state=open'


class LivePetitionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'petitions.json'
        self.path.write_text(json.dumps([[1, 'Old petition', '', 5, '']]))
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns - 2 * 3600 * 10 ** 9))  # two hours old
        self.updates = []

    def test_fetch_reads_open_petitions_with_all_three_fields(self):
        rows = fetch_open(max_pages=2)
        self.assertTrue(0 < len(rows) <= 50)
        self.assertEqual(len({row[0] for row in rows}), len(rows))
        for pid, action, background, signatures, details in rows:
            self.assertTrue(isinstance(pid, int) and isinstance(signatures, int))
            self.assertTrue(action and isinstance(background, str) and isinstance(details, str))
        self.assertEqual(rows, sorted(rows, key=lambda row: (-row[3], row[0])))

    def test_unreachable_api_raises(self):
        with self.assertRaises(OSError):
            fetch_open(UNREACHABLE, timeout=2)

    def test_stale_file_is_replaced_once_and_index_updated(self):
        refresher = website.Refresher(self.path, 3600, self.updates.append, fetch=partial(fetch_open, max_pages=1))
        self.assertTrue(refresher.maybe_start())
        refresher.thread.join(60)
        rows = json.loads(self.path.read_text())
        self.assertNotIn(1, [row[0] for row in rows])
        self.assertEqual(self.updates, [rows])
        self.assertFalse(refresher.maybe_start())  # fresh now

    def test_only_page_loads_trigger_a_refresh(self):
        calls = []
        handler = partial(website.Handler, similar=lambda title: [], advise=lambda request: {},
                          refresh=lambda: calls.append(1))
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{httpd.server_address[1]}'
        for path in ('/', '/index.html', '/app.js', '/petitions.json'):
            with urllib.request.urlopen(base + path, timeout=10) as response:
                self.assertEqual(response.status, 200)
        self.assertEqual(len(calls), 2)

    def test_failed_refresh_keeps_the_file_and_waits_before_retrying(self):
        before = self.path.read_bytes()
        refresher = website.Refresher(self.path, 3600, self.updates.append,
                                      fetch=partial(fetch_open, UNREACHABLE, timeout=2))
        self.assertTrue(refresher.maybe_start())
        refresher.thread.join(10)
        self.assertEqual((self.path.read_bytes(), self.updates), (before, []))
        self.assertFalse(refresher.maybe_start())


if __name__ == '__main__':
    unittest.main()
