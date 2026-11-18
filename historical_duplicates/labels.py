"""Auditable URL evidence; no network access and no label resolution here.

Only the post-2015 UK Parliament namespace is mapped to local integer IDs.
Bare URLs and informational/uncertain suggestions require review. Classification
uses the text preceding each link, carrying a recommendation across a list until
new qualifying wording appears. It is deliberately not semantic ground truth.
"""
import html
import re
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
