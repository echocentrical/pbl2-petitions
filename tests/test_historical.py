"""Tests for reference extraction, historical eligibility, and the evaluation pipeline."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from historical_duplicates.__main__ import main
from historical_duplicates.cases import (PARSER_VERSION, HistoricalCorpus, build_cases, eligibility,
                                        extract_references, iter_cases, parse_moment, petition_url,
                                        snapshot_record, stream_records)
from historical_duplicates.evaluate import StrictPools, run_case, stable_sample, summarize
from module1 import PairProviderError


class ReferenceParserTests(unittest.TestCase):
    def test_multiple_list_targets(self):
        refs = extract_references('You may wish to sign these petitions calling for the same action:\n\nOne https://petition.parliament.uk/petitions/12\n\nTwo http://petition.parliament.uk/petitions/13')
        self.assertEqual([r['target_id'] for r in refs], [12, 13])
        self.assertEqual([r['classification'] for r in refs], ['reference', 'reference'])

    def test_modern_archived_path_and_capture(self):
        for url in ['https://petition.parliament.uk/archived/petitions/12',
                    'https://webarchive.nationalarchives.gov.uk/ukgwa/20200101000000/https://petition.parliament.uk/petitions/12',
                    'https://web.archive.org/web/20200101000000id_/http://petition.parliament.uk/petitions/12']:
            with self.subTest(url=url):
                ref = extract_references('This calls for the same action: ' + url)[0]
                self.assertEqual(ref['target_id'], 12)
                self.assertEqual(ref['normalized_url'], petition_url(12))
                self.assertEqual(ref['classification'], 'reference')

    def test_entities_punctuation_html_and_query(self):
        raw = 'http://petition.parliament.uk/petitions/12?x=1&amp;y=2'
        refs = extract_references('You may wish to sign: <a href="' + raw + '">this petition</a>. (' + raw + ').')
        self.assertEqual(len(refs), 2)
        for ref in refs:
            self.assertEqual(ref['raw_reference'], raw)
            self.assertEqual(ref['target_id'], 12)
            self.assertEqual(ref['normalized_url'], petition_url(12))
            self.assertEqual(ref['parser_version'], PARSER_VERSION)

    def test_legacy_and_external_namespaces_not_mapped(self):
        for url in ['http://epetitions.direct.gov.uk/petitions/12',
                    'http://petitions.number10.gov.uk/example/',
                    'https://petitions.parliament.scot/petitions/12',
                    'https://petitions.senedd.wales/petitions/12',
                    'https://petition.parliament.uk.evil.test/petitions/12',
                    'https://example.com/petitions/12']:
            with self.subTest(url=url):
                ref = extract_references('Same action: ' + url)[0]
                self.assertIsNone(ref['target_id'])
                self.assertEqual(ref['classification'], 'review')

    def test_unknown_path_and_authorities(self):
        for url in ['https://petition.parliament.uk/petitions/12/signatures/new',
                    'https://petition.parliament.uk:444/petitions/12',
                    'https://user@petition.parliament.uk/petitions/12',
                    'https://petition.parliament.uk/petitions/0']:
            self.assertIsNone(extract_references(url)[0]['target_id'])

    def test_moderator_url(self):
        ref = extract_references('Same action: https://moderate.petition.parliament.uk/admin/petitions/12')[0]
        self.assertEqual(ref['normalized_url'], petition_url(12))
        self.assertEqual(ref['classification'], 'reference')

    def test_span_scoped_ambiguous_second_link(self):
        refs = extract_references('You may wish to sign this petition calling for similar action: https://petition.parliament.uk/petitions/12\n\nYou may also be interested in this petition: https://petition.parliament.uk/petitions/13')
        self.assertEqual([r['classification'] for r in refs], ['reference', 'review'])

    def test_interest_with_explicit_similarity(self):
        ref = extract_references('You may be interested in these petitions, which call for similar action: https://petition.parliament.uk/petitions/12')[0]
        self.assertEqual(ref['classification'], 'reference')

    def test_uncertainty_and_bare_urls_require_review(self):
        for prefix in ['', 'We think this petition may be similar: ',
                       'This calls for a different action: ',
                       'You may find this helpful: ', 'For more information: ']:
            with self.subTest(prefix=prefix):
                ref = extract_references(prefix + petition_url(12))[0]
                self.assertEqual(ref['classification'], 'review')

    def test_local_resolution_deferred_and_repeated_evidence_retained(self):
        # A missing target and a self-link need the query/dataset resolver, not
        # extraction-time guesses. Both occurrences remain separately auditable.
        refs = extract_references('Same action: ' + petition_url(9999999) + ' ' + petition_url(9999999), source='explicit.other_field')
        self.assertEqual([r['target_id'] for r in refs], [9999999, 9999999])
        self.assertEqual(refs[0]['source'], 'explicit.other_field')

    def test_no_arbitrary_numbers_or_links(self):
        for comment in ['', None, 'Petition 123456 is similar to petition 789012.', 'Call 1234']:
            self.assertEqual(extract_references(comment), [])

    def test_petition_url_validation(self):
        self.assertEqual(petition_url(12), 'https://petition.parliament.uk/petitions/12')
        for bad in [None, -1, 0, True, '12/other']:
            with self.assertRaises(ValueError):
                petition_url(bad)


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


class SnapshotTests(unittest.TestCase):
    T = parse_moment('2020-06-01')

    def test_states_and_exclusions(self):
        rows = {
            1: record(1, opened_at='2020-01-01T00:00:00Z', closed_at='2020-07-01T00:00:00Z'),
            2: record(2, opened_at='2020-01-01T00:00:00Z', closed_at='2020-06-01T00:00:00Z'),
            3: record(3, opened_at='2020-06-01T00:00:01Z', closed_at='2020-12-01T00:00:00Z'),
            4: record(4, rejected_at='2020-02-01T00:00:00Z'),
            5: record(5, opened_at='2020-01-01T00:00:00Z', rejected_at='2020-05-01T00:00:00Z'),
            6: record(6, opened_at='2020-01-01T00:00:00Z', rejected_at='2020-09-01T00:00:00Z'),
            7: record(7, opened_at='2020-01-01T00:00:00Z'),
            8: record(8, opened_at='2020-01-01T00:00:00Z', closed_at='not a date'),
        }
        states = {pid: (snapshot_record(row, self.T) or {}).get('attributes', {}).get('state')
                  for pid, row in rows.items()}
        self.assertEqual(states, {1: 'open', 2: 'closed', 3: None, 4: None, 5: None,
                                  6: 'open', 7: 'open', 8: None})

    def test_later_values_blanked(self):
        row = record(1, opened_at='2020-01-01T00:00:00Z', closed_at='2020-07-01T00:00:00Z',
                     updated_at='2021-01-01T00:00:00Z', signature_count=12345, committee_note='later',
                     response_threshold_reached_at='2020-03-01T00:00:00Z',
                     government_response_at='2020-08-01T00:00:00Z', government_response={'summary': 'x'},
                     debate_scheduled_on='2020-05-31', scheduled_debate_date='2020-09-01',
                     debate_outcome_at=None, debate={'overview': 'no outcome date'})
        attrs = snapshot_record(row, self.T)['attributes']
        for key in ('closed_at', 'updated_at', 'signature_count', 'committee_note',
                    'government_response_at', 'government_response', 'debate', 'rejected_at'):
            self.assertIsNone(attrs[key], key)
        self.assertEqual(attrs['response_threshold_reached_at'], '2020-03-01T00:00:00Z')
        self.assertEqual(attrs['scheduled_debate_date'], '2020-09-01')
        self.assertEqual(attrs['action'], 'Original draft 1')
        self.assertEqual(row['attributes']['signature_count'], 12345)
        closed = record(2, opened_at='2020-01-01T00:00:00Z', closed_at='2020-05-01T00:00:00Z', signature_count=7)
        self.assertEqual(snapshot_record(closed, self.T)['attributes']['signature_count'], 7)

    def test_cli_writes_export_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [record(1, opened_at='2020-01-01T00:00:00Z'), record(2, rejected_at='2020-02-01T00:00:00Z'),
                    record(3, opened_at='2020-01-01T00:00:00Z', closed_at='2020-03-01T00:00:00Z')]
            (root / 'export.json').write_text(json.dumps(rows), encoding='utf-8')
            with redirect_stdout(StringIO()) as out:
                main(['snapshot', '--dataset', str(root / 'export.json'), '--at', '2020-06-01',
                      '--output', str(root / 'snap' / 'at.json')])
            written = json.loads((root / 'snap' / 'at.json').read_text(encoding='utf-8'))
            self.assertEqual([(r['id'], r['attributes']['state']) for r in written], [(1, 'open'), (3, 'closed')])
            self.assertIn('1 open and 1 closed', out.getvalue())
            with redirect_stdout(StringIO()):
                main(['snapshot', '--dataset', str(root / 'export.json'), '--at', '2019-01-01',
                      '--output', str(root / 'empty.json')])
            self.assertEqual(json.loads((root / 'empty.json').read_text(encoding='utf-8')), [])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cases = self.root / "cases"
        draft_text = "Extend library opening hours"
        common = {"created_at": "2020-01-01T00:00:00Z",
                  "opened_at": "2020-01-02T00:00:00Z", "closed_at": "2020-07-01T00:00:00Z"}
        records = [
            {"id": pid, "attributes": dict(common, action=draft_text)}
            for pid in range(1, 22)
        ]
        records += [
            {"id": 99, "attributes": dict(common, action="Repaint parks")},
            {"id": 98, "attributes": dict(common, action=draft_text,
                                         opened_at="2020-03-01T00:00:00Z")},
            {"id": 100, "attributes": {
                "action": draft_text,
                "created_at": "2020-02-01T00:00:00Z",
                "rejected_at": "2020-02-02T00:00:00Z",
                "rejection": {"code": "duplicate", "details":
                              "Same action https://petition.parliament.uk/petitions/99 LABEL_CANARY"},
                "government_response": {"details": "RESPONSE_CANARY"},
            }},
        ]
        dataset = self.root / "export.json"
        dataset.write_text(json.dumps(records))
        build_cases(dataset, self.cases)

    def test_missed_target_never_reaches_pair_and_failures_are_resumable(self):
        case = next(iter_cases(self.cases))
        manifest = {
            "configuration": {"time_policy": "created_at", "top_k": 20,
                              "pair": {"model_digest": "synthetic"}},
            "fingerprint": "synthetic", "dataset_sha256": "synthetic", "source_snapshot": "synthetic",
        }
        pools = StrictPools(HistoricalCorpus(self.cases))
        stage_calls = []

        class Provider:
            def compare(self, draft, candidates):
                stage_calls.append((vars(draft), [candidate.petition_id for candidate in candidates]))
                if len(stage_calls) == 1:
                    raise PairProviderError("provider_unavailable", "offline")
                return [
                    {"petition_id": candidate.petition_id,
                     "decision": "same_requested_action" if candidate.petition_id == 1 else "unrelated",
                     "explanation": "Synthetic fixture"}
                    for candidate in candidates
                ]

        provider = Provider()
        checkpoint = self.root / "query.json"
        failed, resumed = run_case(case, 1, pools, manifest, provider, checkpoint, False)
        self.assertFalse(resumed)
        self.assertEqual(failed["pair_status"], "provider_unavailable")
        self.assertEqual(failed["eligible_reference_ids"], [99])
        self.assertIsNone(summarize([failed], "full")["pair"]["end_to_end_reference_recovery"]["value"])
        self.assertTrue(run_case(case, 1, pools, manifest, provider, checkpoint, False)[1])
        recovered, resumed = run_case(case, 1, pools, manifest, provider, checkpoint, True)
        self.assertFalse(resumed)
        self.assertEqual(recovered["pair_status"], "completed")
        self.assertEqual(recovered["outcome"], "retrieval_miss")
        self.assertEqual(recovered["unlinked_same_action_ids_for_review"], [1])
        draft, shortlist = stage_calls[0]
        self.assertEqual(set(draft), {"action", "background", "additional_details", "run_id"})
        self.assertNotIn("CANARY", json.dumps(draft))
        self.assertEqual(shortlist, list(range(1, 21)))
        self.assertEqual(stage_calls[0], stage_calls[1])
        with self.assertRaisesRegex(ValueError, "Checkpoint context changed"):
            run_case(case, 2, pools, manifest, provider, checkpoint, False)

    def test_cli_resume_and_manifest_invalidation(self):
        output = self.root / "results"
        args = [
            "evaluate-duplicates", "--cases", str(self.cases), "--output", str(output),
            "--time-policy", "created_at", "--limit", "1", "--seed", "42",
        ]
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(args)
            main(args)
        self.assertIn("100 resumed", stdout.getvalue())
        self.assertIn('href="https://petition.parliament.uk/petitions/99"',
                      (output / "report.html").read_text())
        with self.assertRaises(SystemExit) as error:
            main(args + ["--seed", "43"])
        self.assertEqual(error.exception.code, 1)

    def test_stable_sample_ignores_input_order(self):
        ids = range(1, 101)
        chosen = stable_sample(ids, 5, 42)
        self.assertEqual(chosen, stable_sample(reversed(ids), 5, 42))
        self.assertNotEqual(chosen, stable_sample(ids, 5, 43))

    def test_reference_metrics_by_hand(self):
        def row(eligible, ranks, pair="completed", returned=(), uncertain=()):
            return {
                "eligible_reference_ids": eligible, "reference_ranks": ranks,
                "reachability": "reachable" if eligible else "unresolved",
                "outcome": "reference_recovered" if set(eligible).intersection(returned) else "other",
                "retrieval_status": "completed", "pair_status": pair,
                "timings_seconds": {"retrieval": .5, "pair": 2},
                "final_returned_ids": returned, "uncertain_ids": uncertain,
            }

        results = [
            row([1, 2], {"1": 2, "2": 18}, returned=[88], uncertain=[1]),
            row([3], {"3": 3}, "provider_unavailable"),
            row([4], {}, returned=[9]),
            row([], {}, returned=[22]),
            row([5], {"5": 1}, returned=[5]),
        ]
        summary = summarize(results, "full")
        metrics = summary["retrieval"]
        self.assertEqual(metrics["hit@15"]["value"], 3 / 4)
        self.assertEqual(metrics["hit@20"]["value"], 3 / 4)
        self.assertEqual(metrics["micro_known_target_recall@15"]["value"], 3 / 5)
        self.assertEqual(metrics["micro_known_target_recall@20"]["value"], 4 / 5)
        self.assertEqual(metrics["macro_known_target_recall@15"]["value"], 2.5 / 4)
        self.assertEqual(metrics["mrr@20"]["value"], (1 / 2 + 1 / 3 + 1) / 4)
        pair = summary["pair"]
        self.assertEqual(pair["end_to_end_reference_recovery"]["value"], 1 / 3)
        self.assertEqual(pair["conditional_pair_reference_recovery"]["value"], 1 / 2)
        self.assertEqual(pair["confirmed_recovery_share_of_reachable"]["value"], 1 / 4)
        self.assertEqual(pair["unassessed_reachable_queries"], 1)
        self.assertEqual(pair["end_to_end_including_uncertain"]["value"], 2 / 3)
        self.assertEqual(pair["uncertainty"]["value"], 1 / 4)
        self.assertEqual(pair["provider_unavailable"]["value"], 1 / 5)


if __name__ == '__main__':
    unittest.main()
