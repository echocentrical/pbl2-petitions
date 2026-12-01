import json
from pathlib import Path
import tempfile
import unittest

from duplication_checker import service as duplicates_service
from duplication_checker.checker import FieldBM25Index, PairProviderError
from protocol import ServiceError, new_id

DRAFT = {'title': 'Fund rail lines', 'summary': 'Fund new rail lines in the north.', 'details': ''}
ROWS = [[11, 'Fund new rail lines', 'Build northern rail.', 500],
        [12, 'Fund rail electrification', 'Electrify rail.', 40],
        [13, 'Ban fireworks', 'Noise.', 20]]


class Judge:
    def probabilities(self, draft, candidate):
        self.draft = draft
        cosine = {11: .95, 12: .80, 13: .10}[candidate.petition_id]
        return {'A': cosine, 'B': 0, 'C': 1 - cosine}


class DuplicatesServiceTests(unittest.TestCase):
    def build(self, judge, **options):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'petitions.json'
            path.write_text(json.dumps(ROWS))
            return duplicates_service.build(path, FieldBM25Index, judge, **options)

    def test_returns_ranked_top_k_and_flags_only_above_threshold(self):
        judge = Judge()
        handle = self.build(judge, top_k=2)
        draft_id = new_id(DRAFT)
        result = handle({'id': draft_id, **DRAFT})
        self.assertEqual(judge.draft.run_id, draft_id)
        rows = result['candidates']
        self.assertEqual([row['petition_id'] for row in rows], [11, 12])
        self.assertEqual([row['decision'] for row in rows], ['same_requested_action', 'below_threshold'])
        self.assertEqual((rows[0]['signatures'], rows[0]['explanation']), (500, 'cosine=0.950'))

    def test_embedding_failure_becomes_service_error(self):
        class Down:
            def probabilities(self, draft, candidate):
                raise PairProviderError('provider_unavailable', 'ollama down')
        with self.assertRaises(ServiceError):
            self.build(Down())({'id': new_id(DRAFT), **DRAFT})


if __name__ == '__main__':
    unittest.main()
