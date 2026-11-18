import json
import tempfile
import unittest
from pathlib import Path

from historical_duplicates.corpus import build_cases, eligibility, HistoricalCorpus, iter_cases, stream_records


def record(pid, **attrs):
    base = dict(action='Original draft {}'.format(pid), background='', additional_details='',
                created_at='2020-01-01T00:00:00Z', opened_at=None, closed_at=None, rejected_at=None)
    base.update(attrs)
    return {'id': pid, 'attributes': base}


class CorpusTests(unittest.TestCase):
    def test_stream_chunks_and_invalid_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.json'
            records = [record(1, action='Unicode 🦊 and \\"long'), record(2)]
            path.write_text(json.dumps(records), encoding='utf-8')
            for size in (1, 2, 7, 1000):
                self.assertEqual(list(stream_records(path, size)), records)
            path.write_text('[{},]', encoding='utf-8')
            with self.assertRaises(ValueError):
                list(stream_records(path, 2))

    def test_boundaries_and_unknown(self):
        doc = dict(id=1, created_at='2020-01-01T00:00:00Z', opened_at='2020-01-02T00:00:00Z',
                   closed_at='2020-01-04T00:00:00Z', rejected_at=None)
        self.assertEqual(eligibility(doc, '2020-01-02T01:00:00+01:00')[0], 'eligible')
        self.assertEqual(eligibility(doc, '2020-01-04T00:00:00Z')[0], 'ineligible')
        self.assertEqual(eligibility(doc, '2020-01-01T00:00:00Z')[1], 'not_yet_open')
        self.assertEqual(eligibility(doc, '2020-01-03T00:00:00Z', 1)[1], 'self_link')
        doc['closed_at'] = None
        self.assertEqual(eligibility(doc, '2020-01-03T00:00:00Z')[0], 'unknown')
        doc['closed_at'] = '2019-01-01T00:00:00Z'
        self.assertEqual(eligibility(doc, '2020-01-03T00:00:00Z')[1], 'contradictory_interval')
        doc['closed_at'] = 'garbage'
        self.assertEqual(eligibility(doc, '2020-01-03T00:00:00Z')[1], 'invalid_candidate_date')

    def test_cohorts_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = [record(1, created_at='2020-01-02T00:00:00Z', rejected_at='2020-01-04T00:00:00Z',
                           rejection={'code':'duplicate', 'details':'There is already a petition about this issue: https://petition.parliament.uk/petitions/2 https://petition.parliament.uk/petitions/99 https://petition.parliament.uk/petitions/1 https://petition.parliament.uk/petitions/3'}),
                    record(2, opened_at='2020-01-03T00:00:00Z', closed_at='2020-01-05T00:00:00Z'),
                    record(3, opened_at='2020-01-01T00:00:00Z', closed_at='2020-01-05T00:00:00Z', action=''),
                    record(4, opened_at='2021-01-01T00:00:00Z', closed_at='2021-02-01T00:00:00Z')]
            path = root / 'data.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            audit = build_cases(path, root / 'out')
            case = next(iter_cases(root / 'out'))
            self.assertEqual(case['policies']['created_at']['eligible_reference_ids'], [])
            self.assertEqual(case['policies']['rejected_at']['eligible_reference_ids'], [2])
            self.assertEqual(audit['policies']['rejected_at']['reachable'], 1)
            self.assertIn('missing', {x['status'] for x in case['policies']['created_at']['targets']})
            self.assertIn('missing_candidate_text', {x['reason'] for x in case['policies']['created_at']['targets']})
            self.assertIn('self_link', {x['reason'] for x in case['policies']['created_at']['targets']})
            corpus = HistoricalCorpus(root / 'out')
            self.assertEqual([x['id'] for x in corpus.eligible_documents('2020-01-04T00:00:00Z', 1)], [2])
            self.assertNotIn('rejection', json.dumps(corpus.documents))
            self.assertNotIn('references', json.dumps(corpus.documents))


if __name__ == '__main__':
    unittest.main()
