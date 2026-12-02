"""Write website/petitions.json from the live petitions API or from the project's export.

Run from the repository root:
    python3 website/build_petitions.py --live
    python3 website/build_petitions.py --dataset dataset/petitions_2015.01.01-2026.10.31.json
Rows are [id, action, background, signature_count, additional_details], most signatures first.
--live reads every page of https://petition.parliament.uk/petitions.json?state=open (about 90),
so petitions that closed since the last run drop out and new ones appear. The website server
runs the same refresh in the background (see server.py).
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplication_checker.evaluation.cases import stream_records  # noqa: E402

OPEN_PETITIONS = 'https://petition.parliament.uk/petitions.json?state=open'


def to_row(record):
    attrs = record['attributes']
    return [record['id'], attrs['action'], attrs.get('background') or '', attrs['signature_count'],
            attrs.get('additional_details') or '']


def sort_rows(rows):
    return sorted(rows, key=lambda row: (-row[3], row[0]))


def fetch_open(url=OPEN_PETITIONS, timeout=30, pause=.2, max_pages=None):
    """Follow links.next through the open-petition pages; return rows, deduplicated by ID.

    A petition can move between pages while they are read; the next refresh picks up any it missed.
    Raises OSError or ValueError on network or format errors, so a caller can keep its last good list.
    """
    rows, pages = {}, 0
    while url and (max_pages is None or pages < max_pages):
        request = urllib.request.Request(url, headers={'Accept': 'application/json',
                                                       'User-Agent': 'petition-duplicate-checker'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = json.load(response)
        try:
            for record in page['data']:
                if record['attributes']['state'] == 'open':
                    rows[record['id']] = to_row(record)
            url = page['links']['next']
        except (KeyError, TypeError) as exc:
            raise ValueError(f'unexpected petitions API response: {exc!r}') from exc
        pages += 1
        if url:
            time.sleep(pause)
    if not rows:
        raise ValueError('the petitions API returned no open petitions')
    return sort_rows(rows.values())


def write_rows(rows, path):
    """Replace path in one step, so readers see the old file or the new one, never half of it."""
    path = Path(path)
    partial = path.with_name(path.name + '.tmp')
    partial.write_text(json.dumps(rows, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    os.replace(partial, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--live', action='store_true', help='Read the open petitions from the live API.')
    source.add_argument('--dataset', type=Path, help="Read the open petitions from the project's export.")
    parser.add_argument('--output', type=Path, default=ROOT / 'website' / 'petitions.json')
    args = parser.parse_args(argv)
    if args.live:
        rows = fetch_open()
    else:
        rows = sort_rows(to_row(record) for record in stream_records(args.dataset)
                         if record['attributes']['state'] == 'open')
    write_rows(rows, args.output)
    print(f'Wrote {len(rows)} open petitions to {args.output}')


if __name__ == '__main__':
    main()
