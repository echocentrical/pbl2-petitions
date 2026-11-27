"""Orchestrator: fan a draft out to the duplication and criteria checkers, then ask for advice.

Request  {"id", "title", "summary", "details"} from the website server.
1. Sends that request to the duplication checker and the criteria checker at the same time.
2. Hashes both outputs with the id (protocol.digest).
3. Sends {"id", "hash", "draft", "duplicates", "criteria"} to the advice generator.
Result   {"hash", "duplicates", "criteria", "advice", "suggested_title"}

Every request and reply carries the id (see protocol). A checker that fails is passed on as
{"status": "unavailable", "error": ...} so advice can still be written from the other one;
a successful one as {"status": "ok", ...its result}. A generator failure fails the request.
The generator must echo the hash and return advice as [{"heading", "detail"}, ...].
"""
from concurrent.futures import ThreadPoolExecutor

from orchestrator.protocol import ServiceError, WireError, call, digest, read_draft

DEFAULT_PORT = 9100
MAX_ADVICE = 10


def _advice(result, hashed):
    """Validate the generator's result; return (advice, suggested_title)."""
    if result.get('hash') != hashed:
        raise ServiceError('advice generator returned a different hash')
    items = result.get('advice')
    title = result.get('suggested_title', '')
    if (not isinstance(items, list) or not items or len(items) > MAX_ADVICE or not isinstance(title, str)
            or any(not isinstance(item, dict) or not isinstance(item.get('heading'), str)
                   or not isinstance(item.get('detail'), str) for item in items)):
        raise ServiceError('advice generator result must have 1 to 10 {"heading", "detail"} items')
    return [{'heading': item['heading'], 'detail': item['detail']} for item in items], title


def build(duplicates_address, criteria_address, generator_address, timeout):
    pool = ThreadPoolExecutor(max_workers=8)

    def handle(message):
        draft_id, draft = read_draft(message)
        request = {'id': draft_id, **draft}
        futures = {'duplicates': pool.submit(call, duplicates_address, request, timeout),
                   'criteria': pool.submit(call, criteria_address, request, timeout)}
        outputs = {}
        for name, future in futures.items():
            try:
                outputs[name] = {**future.result(), 'status': 'ok'}
            except WireError as exc:
                print(f'{draft_id}: {name} unavailable: {exc}', flush=True)
                outputs[name] = {'status': 'unavailable', 'error': str(exc)}
        hashed = digest(draft_id, outputs['duplicates'], outputs['criteria'])
        try:
            result = call(generator_address, {'id': draft_id, 'hash': hashed, 'draft': draft, **outputs}, timeout)
        except WireError as exc:
            raise ServiceError(f'advice generator unavailable: {exc}') from exc
        advice, suggested_title = _advice(result, hashed)
        return {'hash': hashed, **outputs, 'advice': advice, 'suggested_title': suggested_title}

    return handle
