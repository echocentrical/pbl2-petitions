"""Write website/petitions.json from the open petitions in the project's export.

Run from the repository root:
    python3 website/build_petitions.py --dataset dataset/petitions_2015.01.01-2026.10.31.json
Rows are [id, action, background, signature_count], most signatures first.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from duplication_checker.evaluation.cases import stream_records  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'website' / 'petitions.json')
    args = parser.parse_args(argv)
    rows = [[record['id'], attrs['action'], attrs.get('background') or '', attrs['signature_count']]
            for record in stream_records(args.dataset)
            if (attrs := record['attributes'])['state'] == 'open']
    rows.sort(key=lambda row: (-row[3], row[0]))
    args.output.write_text(json.dumps(rows, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(f'Wrote {len(rows)} open petitions to {args.output}')


if __name__ == '__main__':
    main()
