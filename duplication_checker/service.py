"""TCP service: find open petitions that ask for the same thing as a draft.

The scheduler sends each draft here; `python3 -m duplication_checker` listens on the
[program_b] host and port in app.config.

Request  {"id", "title", "summary", "details"}
Result   {"candidates": [{"petition_id", "action", "signatures", "score", "decision", "explanation"}, ...]}

Ranks the open petitions in website/petitions.json with the hybrid ranker (BM25F fused with
nomic-embed-text embeddings) and returns the top --top-k in rank order. A candidate whose
full-text embedding cosine to the draft is at least --threshold has decision
same_requested_action (a likely duplicate); the rest have below_threshold. Explanations carry
the cosine. The ranker and threshold were chosen on the historical evaluation
(duplication_checker/README.md, Confidence gate).
"""
import json
from pathlib import Path

from duplication_checker.checker import GATE_THRESHOLD, Candidate, DraftBundle, PairProviderError, gate_candidates
from protocol import ServiceError, read_draft


def build(petitions_path, make_index, judge, top_k=5, threshold=GATE_THRESHOLD['cosine']):
    """make_index(candidates) -> index with .rank and .candidates; judge.probabilities(draft, candidate)."""
    rows = json.loads(Path(petitions_path).read_text(encoding='utf-8'))
    index = make_index([Candidate(pid, action, background) for pid, action, background, _ in rows])
    signatures = {row[0]: row[3] for row in rows}

    def handle(message):
        draft_id, draft = read_draft(message)
        bundle = DraftBundle(draft['title'], draft['summary'], draft['details'], run_id=draft_id)
        ranked = index.rank(bundle, top_k)
        try:
            accepted, judged = gate_candidates(judge, bundle, [index.candidates[hit.petition_id] for hit in ranked],
                                               threshold, keep=top_k)
        except PairProviderError as exc:
            raise ServiceError(f'duplicate check {exc.status}: {exc}') from exc
        flagged = {row['petition_id'] for row in accepted}
        return {'candidates': [{'petition_id': hit.petition_id,
                                'action': index.candidates[hit.petition_id].action,
                                'signatures': signatures[hit.petition_id],
                                'score': round(hit.score, 4),
                                'decision': 'same_requested_action' if hit.petition_id in flagged else 'below_threshold',
                                'explanation': f"cosine={row['p_same']:.3f}"}
                               for hit, row in zip(ranked, judged)]}

    return handle
