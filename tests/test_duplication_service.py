import json
import os
from pathlib import Path
import tempfile
import unittest

from duplication_checker import service as duplicates_service
from duplication_checker.checker import FieldBM25Index, PairProviderError
from protocol import ServiceError, new_id

DRAFT = {'title': 'Fund rail lines', 'summary': 'Fund new rail lines in the north.', 'details': ''}
ROWS = [[11, 'Fund new rail lines', 'Build northern rail.', 500, 'Leeds to Hull.'],
        [12, 'Fund rail electrification', 'Electrify rail.', 40, ''],
        [13, 'Ban fireworks', 'Noise.', 20, '']]


class Judge:
    def probabilities(self, draft, candidate):
        self.draft = draft
        cosine = {11: .95, 12: .80, 13: .10, 14: .97}[candidate.petition_id]
        return {'A': cosine, 'B': 0, 'C': 1 - cosine}


class DuplicatesServiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'petitions.json'
        self.path.write_text(json.dumps(ROWS))

    def test_returns_ranked_top_k_and_flags_only_above_threshold(self):
        judge = Judge()
        handle = duplicates_service.build(self.path, FieldBM25Index, judge, top_k=2)
        draft_id = new_id(DRAFT)
        result = handle({'id': draft_id, **DRAFT})
        self.assertEqual(judge.draft.run_id, draft_id)
        rows = result['candidates']
        self.assertEqual([row['petition_id'] for row in rows], [11, 12])
        self.assertEqual([row['decision'] for row in rows], ['same_requested_action', 'below_threshold'])
        self.assertEqual((rows[0]['signatures'], rows[0]['explanation']), (500, 'cosine=0.950'))
        self.assertEqual(([row['cosine'] for row in rows], result['threshold']), ([.95, .8], duplicates_service.GATE_THRESHOLD['cosine']))

    def test_reloads_when_the_petitions_file_changes(self):
        handle = duplicates_service.build(self.path, FieldBM25Index, Judge(), top_k=5)
        self.assertIn(11, [row['petition_id'] for row in handle({'id': new_id(DRAFT), **DRAFT})['candidates']])
        # Petition 11 closed and 14 opened: the refresher replaces the file.
        self.path.write_text(json.dumps(ROWS[1:] + [[14, 'Fund northern rail lines', 'New lines.', 7, '']]))
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))
        rows = handle({'id': new_id(DRAFT), **DRAFT})['candidates']
        self.assertEqual([row['petition_id'] for row in rows][0], 14)
        self.assertNotIn(11, [row['petition_id'] for row in rows])
        self.assertEqual(rows[0]['signatures'], 7)

    def test_embedding_failure_becomes_service_error(self):
        class Down:
            def probabilities(self, draft, candidate):
                raise PairProviderError('provider_unavailable', 'ollama down')
        handle = duplicates_service.build(self.path, FieldBM25Index, Down())
        with self.assertRaises(ServiceError):
            handle({'id': new_id(DRAFT), **DRAFT})


if __name__ == '__main__':
    unittest.main()
