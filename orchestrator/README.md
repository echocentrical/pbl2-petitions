# Orchestrator

Turns a draft petition into advice. The website server sends the draft to the orchestrator, which sends it to the duplication checker and the criteria checker at the same time. It then hashes both outputs and sends them with the draft to the advice generator. Every hop is a local TCP connection.

```
browser ──HTTP──▶ website/server.py ──TCP──▶ orchestrator :9100 ─┬─TCP──▶ duplication checker :9101
                                                                 ├─TCP──▶ criteria checker   :9102  (separate service)
                                                                 └─TCP──▶ advice generator   :9103  (separate service, after both checks)
```

From the repository root, with Ollama running and `ollama pull gemma4`:

```sh
python3 -m orchestrator            # orchestrator and duplication checker
python3 website/server.py          # then open http://localhost:8000
```

`--criteria host:port` and `--generator host:port` point at the two separate services. `--model` sets the duplicate-judge model. The default is `gemma4:latest`. `qwen2.5-coder:7b`, which the duplicate pilot used, copied the prompt's example answer on two test drafts, so the strict response check rejected it.

## Protocol

[protocol.py](protocol.py) defines the protocol. Each connection carries one request and one reply. Every message is a 4-byte big-endian length followed by UTF-8 JSON, at most 1 MiB.

Every request and reply carries the draft's `id`, which is a 64-character SHA-256 hex string of the three texts and a random nonce. Each reply must echo the `id` of its request, including error replies. The caller rejects any other reply, so concurrent drafts cannot be mixed up.

```
reply  {"id": "<request id>", "ok": true,  "result": { ... }}
       {"id": "<request id>", "ok": false, "error": "why"}
```

| Service | Request | `result` |
| --- | --- | --- |
| Orchestrator | `{"id", "title", "summary", "details"}` | `{"hash", "duplicates", "criteria", "advice", "suggested_title"}` |
| Duplication checker | same as orchestrator | `{"candidates": [{"petition_id", "action", "signatures", "score", "decision", "explanation"}]}` |
| Criteria checker | same as orchestrator | any JSON object |
| Advice generator | `{"id", "hash", "draft": {"title", "summary", "details"}, "duplicates", "criteria"}` | `{"hash", "advice": [{"heading", "detail"}], "suggested_title"}` |

Titles are at most 80 characters, summaries 300 and details 500, as in the website form. `duplicates` and `criteria` are each checker's `result` plus `"status": "ok"`, or `{"status": "unavailable", "error"}` if that checker failed. Advice is still requested when a checker fails. `hash` is `protocol.digest(id, duplicates, criteria)`, the SHA-256 of those three values as canonical JSON (sorted keys, no spaces). The generator must echo it. It can recompute the hash to confirm that it received the outputs unchanged. The orchestrator accepts 1 to 10 advice items. `suggested_title` may be empty.

The duplication checker ([../duplication_checker/service.py](../duplication_checker/service.py)) ranks the open petitions in `website/petitions.json` by BM25 over all three fields. A local model judges the top 10 with `OllamaPairProvider`. Tests in [tests/](tests/) run real TCP services on local ports.
