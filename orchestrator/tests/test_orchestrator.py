import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

from duplication_checker import service as duplicates_service
from orchestrator import service
from orchestrator.protocol import (MAX_MESSAGE, HEADER, ServiceError, WireError, call, digest, new_id,
                                   read_draft, send, server)

DRAFT = {'title': 'Fund rail lines', 'summary': 'Fund new rail lines in the north.', 'details': ''}


def start(handler, name='fake'):
    tcp = server(handler, '127.0.0.1', 0, name)
    threading.Thread(target=tcp.serve_forever, daemon=True).start()
    return tcp, tcp.server_address


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for tcp in self.servers:
            tcp.shutdown()
            tcp.server_close()

    def serve(self, handler):
        tcp, address = start(handler)
        self.servers.append(tcp)
        return address

    def test_round_trip_echoes_id_and_errors(self):
        def handler(message):
            if message['title'] == 'fail':
                raise ServiceError('bad draft')
            return {'echo': message['title']}
        address = self.serve(handler)
        draft_id = new_id(DRAFT)
        self.assertEqual(call(address, {'id': draft_id, 'title': 'é' * 70000}, 5), {'echo': 'é' * 70000})
        with self.assertRaisesRegex(WireError, 'bad draft'):
            call(address, {'id': draft_id, 'title': 'fail'}, 5)

    def test_reply_for_another_id_is_rejected(self):
        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        listener.listen()

        def wrong_reply():
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                send(connection, {'id': 'b' * 64, 'ok': True, 'result': {}})
        threading.Thread(target=wrong_reply, daemon=True).start()
        with self.assertRaisesRegex(WireError, 'does not match'):
            call(listener.getsockname(), {'id': 'a' * 64}, 5)
        listener.close()

    def test_oversized_and_unreachable(self):
        address = self.serve(lambda message: {})
        with socket.create_connection(address, timeout=5) as sock:
            sock.sendall(HEADER.pack(MAX_MESSAGE + 1))
            self.assertEqual(sock.recv(1), b'')  # server drops the connection without a reply
        closed = socket.socket()
        closed.bind(('127.0.0.1', 0))
        port = closed.getsockname()[1]
        closed.close()
        with self.assertRaises(WireError):
            call(('127.0.0.1', port), {'id': 'a' * 64}, 1)

    def test_ids_and_draft_validation(self):
        first, second = new_id(DRAFT), new_id(DRAFT)
        self.assertRegex(first, r'^[0-9a-f]{64}$')
        self.assertNotEqual(first, second)
        self.assertEqual(read_draft({'id': first, **DRAFT, 'title': ' Fund rail lines '}), (first, DRAFT))
        for bad in ({'id': 'x', **DRAFT}, {'id': first, **DRAFT, 'summary': ''},
                    {'id': first, **DRAFT, 'title': 'a' * 81}, {'id': first, **DRAFT, 'details': 5}, []):
            with self.assertRaises(ServiceError):
                read_draft(bad)
        self.assertEqual(digest(first, {'a': 1, 'b': 2}, {}), digest(first, {'b': 2, 'a': 1}, {}))
        self.assertNotEqual(digest(first, {'a': 1}, {}), digest(second, {'a': 1}, {}))


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.seen = []

    def tearDown(self):
        for tcp in self.servers:
            tcp.shutdown()
            tcp.server_close()

    def serve(self, handler):
        tcp, address = start(handler)
        self.servers.append(tcp)
        return address

    def orchestrator(self, duplicates, criteria, generator):
        handle = service.build(self.serve(duplicates), self.serve(criteria), self.serve(generator), 5)
        return self.serve(handle)

    def generator(self, message):
        self.seen.append(message)
        return {'hash': message['hash'],
                'advice': [{'heading': 'Name the lines', 'detail': f'For {message["draft"]["title"]}.'}],
                'suggested_title': 'Fund named rail lines'}

    def test_checks_run_in_parallel_and_hash_reaches_generator(self):
        barrier = threading.Barrier(2, timeout=3)  # each check waits for the other to start

        def duplicates(message):
            barrier.wait()
            return {'candidates': [{'petition_id': 7, 'decision': 'same_requested_action'}]}

        def criteria(message):
            barrier.wait()
            return {'clear_action': 'meets'}
        address = self.orchestrator(duplicates, criteria, self.generator)
        draft_id = new_id(DRAFT)
        result = call(address, {'id': draft_id, **DRAFT}, 10)
        sent = self.seen[0]
        self.assertEqual(sent['id'], draft_id)
        self.assertEqual(sent['draft'], DRAFT)
        self.assertEqual(sent['criteria'], {'clear_action': 'meets', 'status': 'ok'})
        self.assertEqual(sent['hash'], digest(draft_id, sent['duplicates'], sent['criteria']))
        self.assertEqual(result['hash'], sent['hash'])
        self.assertEqual(result['advice'][0]['heading'], 'Name the lines')
        self.assertEqual(result['suggested_title'], 'Fund named rail lines')

    def test_concurrent_requests_keep_their_own_results(self):
        def slow_criteria(message):
            time.sleep(.3 if message['title'] == 'First' else 0)
            return {'title_seen': message['title']}
        address = self.orchestrator(lambda m: {'candidates': []}, slow_criteria, self.generator)
        results = {}

        def run(title):
            draft = {**DRAFT, 'title': title}
            results[title] = call(address, {'id': new_id(draft), **draft}, 10)
        threads = [threading.Thread(target=run, args=(title,)) for title in ('First', 'Second')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for title in ('First', 'Second'):
            self.assertEqual(results[title]['criteria']['title_seen'], title)
            self.assertEqual(results[title]['advice'][0]['detail'], f'For {title}.')

    def test_failed_check_is_passed_on_and_generator_failures_fail(self):
        def broken(message):
            raise ServiceError('model offline')
        address = self.orchestrator(broken, lambda m: {'ok': 1}, self.generator)
        result = call(address, {'id': new_id(DRAFT), **DRAFT}, 10)
        self.assertEqual(result['duplicates']['status'], 'unavailable')
        self.assertIn('model offline', result['duplicates']['error'])

        for generator in (broken, lambda m: {**self.generator(m), 'hash': '0' * 64},
                          lambda m: {'hash': m['hash'], 'advice': []}):
            address = self.orchestrator(lambda m: {'candidates': []}, lambda m: {}, generator)
            with self.assertRaises(WireError):
                call(address, {'id': new_id(DRAFT), **DRAFT}, 10)


class DuplicatesServiceTests(unittest.TestCase):
    def test_ranks_judges_and_reports(self):
        rows = [[11, 'Fund new rail lines', 'Build northern rail.', 500],
                [12, 'Ban fireworks', 'Noise.', 20]]

        class Judge:
            def compare(self, draft, candidates):
                self.draft = draft
                return [{'petition_id': c.petition_id, 'decision': 'same_requested_action',
                         'explanation': 'both fund rail'} for c in candidates]
        judge = Judge()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'petitions.json'
            path.write_text(json.dumps(rows))
            handle = duplicates_service.build(path, judge, top_k=5)
        draft_id = new_id(DRAFT)
        result = handle({'id': draft_id, **DRAFT})
        self.assertEqual(judge.draft.run_id, draft_id)
        self.assertEqual([row['petition_id'] for row in result['candidates']], [11])
        self.assertEqual(result['candidates'][0]['signatures'], 500)


if __name__ == '__main__':
    unittest.main()
