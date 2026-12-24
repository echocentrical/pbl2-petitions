from functools import partial
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request

from protocol import call, server

spec = importlib.util.spec_from_file_location('website_server', Path(__file__).resolve().parents[1] / 'src' / 'website' / 'server.py')
website = importlib.util.module_from_spec(spec)
spec.loader.exec_module(website)

DRAFT = {'title': 'Fund rail lines', 'summary': 'Fund new rail lines in the north.', 'details': ''}


class AdviceRouteTests(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.seen = []

    def tearDown(self):
        for tcp in self.servers:
            tcp.shutdown()
            tcp.server_close()

    def start(self, tcp):
        threading.Thread(target=tcp.serve_forever, daemon=True).start()
        self.servers.append(tcp)
        return tcp.server_address

    def post(self, scheduler_reply):
        def scheduler(message):
            self.seen.append(message)
            return scheduler_reply
        address = self.start(server(scheduler, '127.0.0.1', 0, 'fake scheduler'))
        handler = partial(website.Handler, similar=lambda title: [],
                          advise=lambda request: call(address, request, 5))
        host, port = self.start(ThreadingHTTPServer(('127.0.0.1', 0), handler))
        request = urllib.request.Request(f'http://{host}:{port}/api/advice', data=json.dumps(DRAFT).encode(),
                                         headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def test_sends_draft_with_id_and_returns_text_and_top_five(self):
        candidates = [{'petition_id': 11, 'action': 'Fund new rail lines', 'signatures': 500, 'score': .05,
                       'cosine': .946, 'decision': 'same_requested_action', 'explanation': 'cosine=0.946'},
                      {'petition_id': 12, 'action': 'Electrify rail', 'signatures': 40, 'score': .03,
                       'cosine': .81, 'decision': 'below_threshold', 'explanation': 'cosine=0.810'}]
        status, body = self.post({'text': 'Name the rail lines you want funded.',
                                  'violations': [{'label': 'no_clear_action', 'rule': 'No clear action', 'score': .8}],
                                  'suggestions': [{'label': 'no_clear_action', 'rule': 'No clear action',
                                                   'text': 'Name the lines.', 'source': 'model'},
                                                  {'label': 'defamatory', 'rule': 'Is defamatory',
                                                   'text': 'Fixed.', 'source': 'template'}],
                                  'duplicates': {'threshold': .92, 'candidates': candidates}})
        self.assertEqual(status, 200)
        self.assertRegex(body['id'], r'^[0-9a-f]{64}$')
        self.assertEqual(self.seen, [{'id': body['id'], **DRAFT}])
        self.assertEqual(body['text'], 'Name the rail lines you want funded.')
        self.assertEqual(body['violations'], [{'label': 'no_clear_action', 'rule': 'No clear action', 'score': .8}])
        self.assertEqual([s['generated'] for s in body['suggestions']], [True, False])
        self.assertEqual(body['duplicates'], {'threshold': .92, 'petitions': [
            {'petition_id': 11, 'action': 'Fund new rail lines', 'signatures': 500, 'cosine': .946, 'likely_duplicate': True},
            {'petition_id': 12, 'action': 'Electrify rail', 'signatures': 40, 'cosine': .81, 'likely_duplicate': False}]})

    def test_missing_or_malformed_duplicates_still_return_advice(self):
        for reply in ({'text': 'Advice.'}, {'text': 'Advice.', 'duplicates': {'candidates': [{'petition_id': 11}]}}):
            status, body = self.post(reply)
            self.assertEqual((status, body['text'], body['duplicates']), (200, 'Advice.', None))

    def test_reply_without_text_is_unavailable(self):
        status, body = self.post({'duplicates': {'threshold': .92, 'candidates': []}})
        self.assertEqual(status, 503)
        self.assertEqual(body['error'], 'Advice is unavailable.')

if __name__ == '__main__':
    unittest.main()
