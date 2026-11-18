import unittest

from historical_duplicates.labels import PARSER_VERSION, extract_references, petition_url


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


if __name__ == '__main__':
    unittest.main()
