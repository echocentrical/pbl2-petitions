"""Build evaluation inputs from a petition export.

Reference extraction: auditable URL evidence with no network access. Only the
post-2015 UK Parliament namespace is mapped to local integer IDs. Bare URLs and
informational/uncertain suggestions require review. Classification uses the text
preceding each link, carrying a recommendation across a list until new qualifying
wording appears. It is deliberately not semantic ground truth.

Corpus: streaming export ingestion and conservative recorded-interval
reconstruction. Only corpus.jsonl is readable by HistoricalCorpus. Comments and
labels live in labels.jsonl. Missing stops remain unknown: export/update
timestamps are not proof that a petition stayed continuously open. Text is the
later snapshot.
"""

import hashlib
import html
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

PARSER_VERSION = "parliament-reference-v1"
POSITIVE_REFERENCE_POLICY = (
    "Recognized post-2015 Parliament URL plus explicit same/similar wording or "
    "a sign recommendation in the preceding link span/list header; informational, "
    "uncertain, unsupported and unqualified links require review."
)
_URL = re.compile(r"https?://[^\s<>\"']+", re.I)
_MODERN = re.compile(r"/(?:archived/)?petitions/([1-9][0-9]*)(?:/|\.json)?$", re.I)
_ADMIN = re.compile(r"/admin/petitions/([1-9][0-9]*)(?:/)?$", re.I)
# Explicitly enumerate hosts. Do not accept suffix matches or other legislatures.
_MODERN_HOSTS = {"petition.parliament.uk", "www.petition.parliament.uk"}
_ARCHIVE_HOSTS = {"webarchive.nationalarchives.gov.uk", "web.archive.org"}
_LEGACY_HOSTS = {"epetitions.direct.gov.uk", "petitions.number10.gov.uk", "petitions.pm.gov.uk"}
# Ordered events make e.g. 'same action ... also interested in' local to each link.
_CUES = re.compile(
    r"(?P<review>not\s+(?:exactly\s+)?(?:sure|the same|similar)|"
    r"may\s+be\s+similar|might\s+be\s+similar|"
    r"(?:may|might|also)\s+(?:also\s+)?be\s+interested|"
    r"(?:find|be)\s+(?:this\s+|the\s+following\s+)?(?:information\s+)?helpful|"
    r"(?:different|related)\s+(?:action|issue|topic)|"
    r"(?:government\s+)?response\s+to|for\s+(?:more\s+)?information|"
    r"cannot\s+(?:publish|accept)\s+(?:your\s+)?petition.{0,60}personal\s+information)"
    r"|(?P<positive>(?:same|similar|very\s+similar)\s+(?:requested\s+)?(?:action|issue|thing)|"
    r"(?:petition|petitions)\s+(?:is|are)\s+similar(?:\s+to\s+yours)?|"
    r"(?:may\s+wish|might\s+like|can)\s+to\s+sign|"
    r"(?:may\s+wish|might\s+like|can)\s+sign|"
    r"already\s+(?:have\s+)?(?:a|an)\s+(?:open\s+)?petition\s+about\s+this\s+issue)",
    re.I | re.S,
)


def petition_url(petition_id):
    """Modern public URL for a resolved, positive integer petition ID."""
    if isinstance(petition_id, bool) or not str(petition_id).isdigit() or int(petition_id) < 1:
        raise ValueError("petition_id must be a positive integer")
    return "https://petition.parliament.uk/petitions/{}".format(int(petition_id))


def _trim(value):
    value = value.rstrip(".,;:!?")
    # Keep balanced parentheses inside URL paths, drop prose/Markdown closers.
    while value and value[-1] in ")]}":
        closer = value[-1]
        opener = {")": "(", "]": "[", "}": "{"}[closer]
        if value.count(closer) <= value.count(opener):
            break
        value = value[:-1]
    return value.rstrip(".,;:!?")


def _parse(value):
    """Return local ID, normalized evidence URL and namespace reason."""
    decoded = html.unescape(value)
    try:
        parsed = urlsplit(decoded)
        host = (parsed.hostname or "").lower()
        # Credentials and nonstandard ports are never trusted recognition hints.
        if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
            return None, decoded, "unsupported_url_authority"
    except ValueError:
        return None, decoded, "malformed_url"
    if host in _ARCHIVE_HOSTS:
        # Wayback /web/<capture>/URL and UKWA /ukgwa/<capture>/URL.
        wrapper = re.fullmatch(r"/(?:web|ukgwa)/(?:[0-9]{1,14}[a-z_]*|\*)/(https?://.+)", parsed.path, re.I)
        if wrapper:
            target, normalized, reason = _parse(wrapper.group(1) + ("?" + parsed.query if parsed.query else ""))
            return target, normalized, "archived_" + reason
        return None, decoded, "unsupported_archive_path"
    path = unquote(parsed.path)
    match = _MODERN.fullmatch(path) if host in _MODERN_HOSTS else None
    if host == "moderate.petition.parliament.uk":
        match = _ADMIN.fullmatch(path) or _MODERN.fullmatch(path)
    if match:
        target = int(match.group(1))
        return target, petition_url(target), "recognized_parliament_id"
    if host in _LEGACY_HOSTS:
        return None, decoded, "legacy_external_id_namespace"
    return None, decoded, "unsupported_host_or_path"


def extract_references(comment, source="attributes.rejection.details"):
    """Extract every HTTP(S) link with auditable, span-scoped classification.

    IDs remain unresolved: caller must audit missing records and self-links.
    External links are retained with target_id=None rather than becoming false
    Parliament positives. Duplicate link occurrences retain separate evidence.
    """
    if not isinstance(comment, str) or not comment.strip():
        return []
    results = []
    previous_end = 0
    active = ("review", "no_explicit_duplicate_recommendation")
    for match in _URL.finditer(comment):
        raw = _trim(match.group())
        span = html.unescape(comment[previous_end:match.start()])
        # Strip tags without dropping human text around HTML anchors.
        span = re.sub(r"<[^>]*>", " ", span)
        cues = list(_CUES.finditer(span))
        if cues:
            last = cues[-1]
            if last.lastgroup == "positive":
                active = ("reference", "explicit_duplicate_or_sign_recommendation")
            else:
                active = ("review", "informational_or_uncertain_wording")
        target, normalized, namespace_reason = _parse(raw)
        classification, phrase_reason = active
        if target is None:
            classification = "review"
            reason = namespace_reason
        else:
            reason = phrase_reason + ";" + namespace_reason
        results.append({
            "target_id": target,
            "raw_reference": raw,
            "normalized_url": normalized,
            "source": source,
            "parser_version": PARSER_VERSION,
            "classification": classification,
            "reason": reason,
        })
        previous_end = match.end()
    return results


VERSION = 'recorded-interval-v2'
FIELDS = ('action', 'background', 'additional_details')
DATES = ('created_at', 'opened_at', 'closed_at', 'rejected_at')


def stream_records(path, chunk_size=65536):
    """Decode a top-level JSON array with bounded memory, including split strings."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding='utf-8') as handle:
        buf, pos, eof, started, need_value, first = '', 0, False, False, True, True
        while True:
            if pos >= len(buf) and not eof:
                buf, pos = handle.read(chunk_size), 0
                eof = not buf
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if not started:
                if pos == len(buf) and not eof:
                    continue
                if pos == len(buf) or buf[pos] != '[':
                    raise ValueError('Expected top-level JSON array')
                started, pos = True, pos + 1
                continue
            if pos < len(buf) and buf[pos] == ']':
                if need_value and not first:
                    raise ValueError('Trailing comma')
                tail = buf[pos + 1:] + handle.read()
                if tail.strip():
                    raise ValueError('Trailing JSON content')
                return
            if not need_value:
                if pos < len(buf) and buf[pos] == ',':
                    pos, need_value = pos + 1, True
                    continue
                if pos < len(buf) or eof:
                    raise ValueError('Expected comma or closing bracket')
            if need_value and pos < len(buf):
                try:
                    record, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if eof:
                        raise
                else:
                    if not isinstance(record, dict):
                        raise ValueError('Each array element must be an object')
                    yield record
                    pos, need_value, first = end, False, False
                    continue
            if eof:
                raise ValueError('Unterminated JSON array')
            buf, pos = buf[pos:] + handle.read(chunk_size), 0
            # An empty read is necessary even after a partial final chunk.
            if not buf or handle.tell() == Path(path).stat().st_size:
                eof = True


def parse_time(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            return None
        return stamp.astimezone(timezone.utc)
    except ValueError:
        return None


def has_text(doc):
    return any(str(doc.get(field) or '').strip() for field in FIELDS)


def eligibility(doc, t, query_id=None):
    """Return status/reason; open <= t < earliest recorded stop (UTC)."""
    if doc['id'] == query_id:
        return 'ineligible', 'self_link'
    t = parse_time(t) if isinstance(t, str) else t
    if t is None:
        return 'unknown', 'missing_or_invalid_query_time'
    opened = parse_time(doc.get('opened_at'))
    created = parse_time(doc.get('created_at'))
    stops = [parse_time(doc.get(key)) for key in ('closed_at', 'rejected_at')]
    if any(doc.get(key) and parse_time(doc.get(key)) is None for key in DATES):
        return 'unknown', 'invalid_candidate_date'
    if opened is None:
        return 'unknown', 'missing_opened_at'
    stop = min((x for x in stops if x is not None), default=None)
    if (created and opened < created) or (stop and stop <= opened):
        return 'unknown', 'contradictory_interval'
    if t < opened:
        return 'ineligible', 'not_yet_open'
    if stop and t >= stop:
        return 'ineligible', 'stopped'
    if stop is None:
        return 'unknown', 'missing_recorded_stop'
    return 'eligible', 'recorded_open_interval'


class HistoricalCorpus:
    """Trusted pool selector containing no rejection comments or labels."""
    def __init__(self, directory):
        self.documents = {}
        with (Path(directory) / 'corpus.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                doc = json.loads(line)
                self.documents[doc['id']] = doc
        # Parse intervals once: each query scans only certifiable bounded documents.
        self._intervals = []
        for doc in self.documents.values():
            opened = parse_time(doc.get('opened_at'))
            stops = [parse_time(doc.get(key)) for key in ('closed_at', 'rejected_at')]
            stop = min((x for x in stops if x is not None), default=None)
            if opened and stop and has_text(doc) and eligibility(doc, opened)[0] == 'eligible':
                self._intervals.append((opened, stop, doc))

    def eligibility(self, petition_id, t, query_id=None):
        doc = self.documents.get(petition_id)
        return eligibility(doc, t, query_id) if doc else ('missing', 'target_not_in_export')

    def eligible_documents(self, t, query_id=None):
        t = parse_time(t) if isinstance(t, str) else t
        if t is None:
            return []
        return [doc for opened, stop, doc in self._intervals
                if doc['id'] != query_id and opened <= t < stop]


def iter_cases(directory):
    with (Path(directory) / 'labels.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def _build_cases(dataset, output):
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256()
    with dataset.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    counts, date_counts, other_fields = Counter(), Counter(), Counter()
    observed_states, maxima = Counter(), {}
    seen = set()
    # Parsed evidence stays in the evaluator's label files.
    pending = output / '.pending-labels.jsonl'
    with (output / 'corpus.jsonl').open('w', encoding='utf-8') as corpus, pending.open('w', encoding='utf-8') as labels:
        for record in stream_records(dataset):
            pid, attrs = int(record['id']), record.get('attributes') or {}
            if pid in seen:
                raise ValueError('Duplicate petition ID: {}'.format(pid))
            seen.add(pid)
            counts['records'] += 1
            observed_states[str(attrs.get('state'))] += 1
            for key in DATES + ('updated_at',):
                dt = parse_time(attrs.get(key))
                if dt is not None and (key not in maxima or dt > parse_time(maxima[key])):
                    maxima[key] = attrs[key]
            doc = dict(id=pid, **{key: attrs.get(key) for key in FIELDS + DATES})
            corpus.write(json.dumps(doc, ensure_ascii=False) + '\n')
            counts['missing_text_records'] += not has_text(doc)
            counts['opened_without_recorded_stop'] += bool(doc.get('opened_at')) and not bool(doc.get('closed_at') or doc.get('rejected_at'))
            if doc.get('opened_at'):
                counts['contradictory_intervals'] += eligibility(doc, doc['opened_at'])[1] == 'contradictory_interval'
            for key in DATES:
                date = attrs.get(key)
                state = 'missing' if date in (None, '') else 'valid' if parse_time(date) else 'invalid'
                date_counts[f'{key}:{state}'] += 1
            rejection = attrs.get('rejection') or {}
            if rejection.get('code') != 'duplicate':
                continue
            counts['duplicate_rejections'] += 1
            comment = rejection.get('details') or ''
            counts['nonblank_comments'] += bool(comment.strip())
            refs = extract_references(comment)
            counts['cases_with_references'] += bool(refs)
            counts['recognized_references'] += sum(r.get('target_id') is not None for r in refs)
            counts['unsupported_references'] += sum(r.get('target_id') is None for r in refs)
            counts['cases_with_recognized_references'] += any(r.get('target_id') is not None for r in refs)
            counts['cases_with_explicit_reference'] += any(r['classification'] == 'reference' for r in refs)
            counts['cases_with_recognized_review'] += any(
                r['classification'] == 'review' and r['target_id'] is not None for r in refs
            )
            counts['multiple_reference_cases'] += len({r['target_id'] for r in refs if r.get('target_id')}) > 1
            possible_comment_fields = {
                f'attributes.{key}': value for key, value in attrs.items()
                if key not in FIELDS and key != 'rejection'
            }
            possible_comment_fields.update({
                f'attributes.rejection.{key}': value for key, value in rejection.items()
                if key not in ('code', 'details')
            })
            for key, value in possible_comment_fields.items():
                if isinstance(value, str) and 'http' in value.lower() and extract_references(value, source=key):
                    other_fields[key] += 1
            labels.write(json.dumps({'query_id': pid, 'references': refs}) + '\n')
    historical = HistoricalCorpus(output)
    policy_counts = {policy: Counter() for policy in ('created_at', 'rejected_at')}
    with pending.open(encoding='utf-8') as source, (output / 'labels.jsonl').open('w', encoding='utf-8') as dest:
        for line in source:
            case = json.loads(line)
            pid, refs = case['query_id'], case['references']
            query = historical.documents[pid]
            resolutions = set()
            for ref in refs:
                tid = ref.get('target_id')
                ref['resolution'] = ('unsupported' if tid is None else 'self' if tid == pid else 'local' if tid in historical.documents else 'missing')
                resolutions.add(ref['resolution'])
            for resolution in resolutions:
                counts['cases_with_' + resolution + '_references'] += 1
            case.update(query_url=petition_url(pid), policies={})
            for policy in policy_counts:
                query_time = parse_time(query.get(policy))
                t = query_time.isoformat() if query_time is not None else None
                statuses, eligible = [], set()
                baseline = set()
                for ref in refs:
                    target_id = ref.get('target_id')
                    target = historical.documents.get(target_id)
                    status, reason = historical.eligibility(target_id, query_time, pid)
                    if target_id is None:
                        status, reason = 'unsupported', 'unrecognized_petition_namespace'
                    date_status, date_reason = status, reason
                    if target and query_time is not None and target_id != pid:
                        ot, ct = parse_time(target.get('opened_at')), parse_time(target.get('closed_at'))
                        if ot is not None and ct is not None and ot <= query_time < ct:
                            baseline.add(target_id)
                    if target and not has_text(target):
                        status, reason = 'unavailable', 'missing_candidate_text'
                    if ref.get('classification') != 'reference':
                        status, reason = 'review', ref.get('reason', 'ambiguous_reference')
                    statuses.append(dict(target_id=target_id, status=status, reason=reason, date_status=date_status, date_reason=date_reason, text_available=bool(target and has_text(target)), resolution=ref['resolution']))
                    if status == 'eligible':
                        eligible.add(target_id)
                target_states = {target['status'] for target in statuses}
                if eligible:
                    cohort = 'reachable'
                elif 'unknown' in target_states:
                    cohort = 'unknown'
                elif target_states.intersection(('missing', 'unavailable')):
                    cohort = 'unresolved'
                elif 'ineligible' in target_states:
                    cohort = 'temporally_unreachable'
                else:
                    cohort = 'review' if statuses else 'no_references'
                policy_counts[policy][cohort] += 1
                policy_counts[policy]['baseline_date_confirmed_cases'] += bool(baseline)
                policy_counts[policy]['baseline_date_confirmed_targets'] += len(baseline)
                for item in statuses:
                    policy_counts[policy]['target:' + item['status']] += 1
                case['policies'][policy] = dict(t=t, cohort=cohort, eligible_reference_ids=sorted(eligible), targets=statuses)
            dest.write(json.dumps(case, ensure_ascii=False) + '\n')
    pending.unlink()
    audit = dict(version=VERSION, parser_version=PARSER_VERSION, dataset=str(dataset.resolve()),
                 dataset_sha256=checksum.hexdigest(), counts=dict(counts), dates=dict(date_counts),
                 policies={k: dict(v) for k, v in policy_counts.items()},
                 other_comment_fields_with_possible_links=dict(other_fields),
                 observed_states=dict(observed_states), max_recorded_timestamps=maxima,
                 assumptions=['created_at approximates submission; rejected_at reconstructs moderation',
                              'UTC opened_at <= t < earliest recorded closed_at/rejected_at; null stop unknown',
                              'No six-month, transition or export-horizon closure inference',
                              'Later snapshot text; historical revisions unavailable',
                              'Only attributes.rejection.details contributes labels'])
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    return audit


def build_cases(dataset, output):
    """Build in a sibling staging directory; publish the audit marker last.

    Parse failures leave the previous completed artifacts intact. Readers should
    avoid concurrent rebuilds; the three-file publication is not a transaction.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.historical-build-', dir=str(output.parent)) as staging:
        audit = _build_cases(dataset, Path(staging))
        output.mkdir(parents=True, exist_ok=True)
        for name in ('corpus.jsonl', 'labels.jsonl', 'audit.json'):
            os.replace(str(Path(staging) / name), str(output / name))
        return audit


# Snapshot fields dated by themselves, and fields revealed by another field's date.
_SELF_DATED = ('updated_at', 'closed_at', 'moderation_threshold_reached_at', 'response_threshold_reached_at',
               'government_response_at', 'debate_threshold_reached_at', 'debate_scheduled_on',
               'debate_outcome_at')
_DATED_BY = {'government_response': 'government_response_at', 'debate': 'debate_outcome_at',
             'scheduled_debate_date': 'debate_scheduled_on'}


def parse_moment(value):
    """parse_time, also reading a bare YYYY-MM-DD date as midnight UTC."""
    if isinstance(value, str) and len(value.strip()) == 10:
        value = value.strip() + 'T00:00:00Z'
    return parse_time(value)


def _known_by(value, t):
    moment = parse_moment(value)
    return moment is not None and moment <= t


def snapshot_record(record, t):
    """The export record as it stood at t, or None unless it was open or closed then.

    Values dated after t, or whose date is missing, are blanked. Signature counts are
    kept only for petitions already closed. Text is the export's latest version.
    """
    attrs = dict(record['attributes'])
    opened, closed, rejected = (parse_moment(attrs.get(key)) for key in ('opened_at', 'closed_at', 'rejected_at'))
    if opened is None or opened > t or (rejected is not None and rejected <= t):
        return None
    if (attrs.get('closed_at') and closed is None) or (attrs.get('rejected_at') and rejected is None):
        return None
    attrs['state'] = 'closed' if closed is not None and closed <= t else 'open'
    for key in _SELF_DATED:
        if key in attrs and not _known_by(attrs[key], t):
            attrs[key] = None
    for key, date_key in _DATED_BY.items():
        if key in attrs and not _known_by(record['attributes'].get(date_key), t):
            attrs[key] = None
    for key in ('rejected_at', 'rejection', 'committee_note'):
        if key in attrs:
            attrs[key] = None
    if attrs['state'] == 'open' and 'signature_count' in attrs:
        attrs['signature_count'] = None
    return {**record, 'attributes': attrs}


def write_snapshot(dataset, t, output):
    """Write the export's JSON array format, keeping petitions open or closed at t."""
    counts = Counter()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        handle.write('[')
        for record in stream_records(dataset):
            snapshot = snapshot_record(record, t)
            if snapshot is None:
                continue
            handle.write('\n' if not counts else ',\n')
            handle.write(json.dumps(snapshot, ensure_ascii=False, indent=2))
            counts[snapshot['attributes']['state']] += 1
        handle.write('\n]\n')
    return counts
