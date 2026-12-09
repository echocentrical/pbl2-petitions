"""TCP service: find open petitions that ask for the same thing as a draft.

The scheduler sends each draft here; `python3 -m duplication_checker` listens on the
[duplication_checker] host and port in app.config.

Request  {"id", "title", "summary", "details"}
Result   {"threshold", "candidates": [{"petition_id", "action", "signatures", "score", "cosine", "decision",
          "explanation"}, ...]}

Ranks the open petitions in website/petitions.json (all three text fields) with the hybrid ranker (BM25F fused with
nomic-embed-text embeddings) and returns the top --top-k in rank order. A candidate whose
full-text embedding cosine to the draft is at least --threshold has decision
same_requested_action (a likely duplicate); the rest have below_threshold. Explanations carry
the cosine. The ranker and threshold were chosen on the historical evaluation
(duplication_checker/README.md, Confidence gate).

The website server refreshes petitions.json from the live API. A request that finds the file
changed rebuilds the index first; only petitions new since the last build need embedding.
"""
import json
from pathlib import Path
import threading

from duplication_checker.checker import GATE_THRESHOLD, Candidate, DraftBundle, PairProviderError, gate_candidates
from protocol import ServiceError, read_draft


def build(petitions_path, make_index, judge, top_k=5, threshold=GATE_THRESHOLD['cosine']):
    """make_index(candidates) -> index with .rank and .candidates; judge.probabilities(draft, candidate)."""
    path = Path(petitions_path)
    lock = threading.Lock()
    loaded = {}

    def load():
        mtime = path.stat().st_mtime_ns
        if loaded.get('mtime') != mtime:
            rows = json.loads(path.read_text(encoding='utf-8'))
            index = make_index([Candidate(pid, action, background, details)
                                for pid, action, background, _, details in rows])
            loaded.update(mtime=mtime, current=(index, {row[0]: row[3] for row in rows}))
        return loaded['current']

    with lock:
        load()

    def handle(message):
        with lock:
            index, signatures = load()
        draft_id, draft = read_draft(message)
        bundle = DraftBundle(draft['title'], draft['summary'], draft['details'], run_id=draft_id)
        ranked = index.rank(bundle, top_k)
        try:
            accepted, judged = gate_candidates(judge, bundle, [index.candidates[hit.petition_id] for hit in ranked],
                                               threshold, keep=top_k)
        except PairProviderError as exc:
            raise ServiceError(f'duplicate check {exc.status}: {exc}') from exc
        flagged = {row['petition_id'] for row in accepted}
        return {'threshold': threshold,
                'candidates': [{'petition_id': hit.petition_id,
                                'action': index.candidates[hit.petition_id].action,
                                'signatures': signatures[hit.petition_id],
                                'score': round(hit.score, 4),
                                'cosine': round(row['p_same'], 4),
                                'decision': 'same_requested_action' if hit.petition_id in flagged else 'below_threshold',
                                'explanation': f"cosine={row['p_same']:.3f}"}
                               for hit, row in zip(ranked, judged)]}

    return handle
