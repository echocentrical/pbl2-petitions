import socket
import threading
import unittest

from protocol import MAX_MESSAGE, HEADER, ServiceError, WireError, call, new_id, read_draft, send, server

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


if __name__ == '__main__':
    unittest.main()
