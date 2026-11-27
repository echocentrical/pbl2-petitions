"""TCP service: find open petitions that ask for the same thing as a draft.

Request  {"id", "title", "summary", "details"}
Result   {"candidates": [{"petition_id", "action", "signatures", "score", "decision", "explanation"}, ...]}

Ranks the open petitions in website/petitions.json by BM25 over all three draft fields,
then asks a local Ollama model to judge the top --top-k (OllamaPairProvider). Decisions are
same_requested_action, related_but_different_action, unrelated or uncertain.
"""
import json
from pathlib import Path

from duplication_checker.checker import BM25Index, Candidate, DraftBundle, OllamaPairProvider, PairProviderError
from orchestrator.protocol import ServiceError, read_draft

DEFAULT_PORT = 9101


def build(petitions_path, provider: OllamaPairProvider, top_k=10):
    rows = json.loads(Path(petitions_path).read_text(encoding='utf-8'))
    index = BM25Index(Candidate(pid, action, background) for pid, action, background, _ in rows)
    signatures = {row[0]: row[3] for row in rows}

    def handle(message):
        draft_id, draft = read_draft(message)
        bundle = DraftBundle(draft['title'], draft['summary'], draft['details'], run_id=draft_id)
        ranked = index.rank(bundle, top_k)
        try:
            judged = provider.compare(bundle, [index.candidates[hit.petition_id] for hit in ranked])
        except PairProviderError as exc:
            raise ServiceError(f'duplicate judge {exc.status}: {exc}') from exc
        scores = {hit.petition_id: hit.score for hit in ranked}
        return {'candidates': [{'petition_id': row['petition_id'],
                                'action': index.candidates[row['petition_id']].action,
                                'signatures': signatures[row['petition_id']],
                                'score': round(scores[row['petition_id']], 3),
                                'decision': row['decision'], 'explanation': row['explanation']}
                               for row in judged]}

    return handle
