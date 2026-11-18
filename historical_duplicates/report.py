"""Readable, local HTML report with direct links to queries and candidates."""

from html import escape

from .labels import petition_url


def _link(petition_id):
    if petition_id is None:
        return "Unsupported namespace"
    return f'<a href="{petition_url(petition_id)}">{petition_id}</a>'


def _format_metric(stat):
    num, den, val = stat["numerator"], stat["denominator"], stat["value"]
    display_num = f"{num:,}" if isinstance(num, int) else f"{num:.6f}".rstrip("0").rstrip(".")
    ratio = f"{display_num} / {den:,}"
    return ratio if val is None else f"{ratio} ({val:.4f})"


def _metric_rows(stats, parent=""):
    rows = []
    for key, value in stats.items():
        name = f"{parent} {key.replace('_', ' ')}".strip()
        if isinstance(value, dict) and "numerator" in value:
            rows.append(f"<tr><th>{escape(name)}</th><td>{_format_metric(value)}</td></tr>")
        elif isinstance(value, dict) and "mean_seconds" in value:
            rows.extend(_metric_rows(value, name))
        elif parent and isinstance(value, (float, int)):
            rows.append(f"<tr><th>{escape(name)}</th><td>{value:.3f}</td></tr>")
    return rows


def _sections(results):
    for row in results:
        targets = [
            f"<li>{_link(target['target_id'])} · "
            f"{escape(target['status'])} · {escape(target['reason'])}"
            f" · resolution {escape(target['resolution'])}"
            f" · dates {escape(target['date_status'])}</li>"
            for target in row["reference_eligibility"]
        ]
        pairs = {pair["petition_id"]: pair for pair in row["pair_outputs"]}
        candidates = []
        for entry in row["ranked_candidates"]:
            petition_id = entry["petition_id"]
            pair = pairs.get(petition_id)
            decision = "" if pair is None else f"{pair['decision']}. {pair['explanation']}"
            candidates.append(f"<tr><td>{entry['rank']}</td><td>{_link(petition_id)}</td>"
                              f"<td>{'Yes' if petition_id in row['eligible_reference_ids'] else ''}</td>"
                              f"<td>{escape(entry['action'])}</td><td>{escape(decision)}</td></tr>")
        review = ", ".join(_link(pid) for pid in row["unlinked_same_action_ids_for_review"]) or "None"
        error = f"<p>{escape(row['pair_error'])}</p>" if row.get("pair_error") else ""
        query_id = row["query_id"]
        yield f"""<details id="petition-{query_id}">
<summary>{query_id} · {escape(row['outcome'].replace('_', ' '))} · {escape(row['query_action'])}</summary>
<p>Query {_link(query_id)} · As of {escape(row['t'] or 'Unknown')}
· {row['eligible_corpus_size']:,} eligible candidates
· <a href="checkpoints/{query_id}.json">Case JSON</a></p>
<h3>Comment-linked targets</h3><ul>{''.join(targets) or '<li>None</li>'}</ul>
<p>Pair stage {escape(row['pair_status'].replace('_', ' '))}
· Unlinked same-action returns for review {review}</p>{error}
<table><thead><tr><th>Rank</th><th>Petition</th><th>Eligible reference</th>
<th>Requested action</th><th>Pair decision</th></tr></thead>
<tbody>{''.join(candidates)}</tbody></table></details>"""


def render_report(manifest, audit, summary, results):
    config = manifest["configuration"]
    policy = config["time_policy"]
    title = "Creation-time reconstruction" if policy == "created_at" else "Moderation-time reconstruction"
    coverage = _format_metric(summary["coverage"])
    attrition = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in sorted(audit["policies"][policy].items()) if not key.startswith("target:")
    )
    extraction = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in audit["counts"].items()
    )
    outcome_rows = "".join(
        f"<tr><th>{escape(key.replace('_', ' '))}</th><td>{count:,}</td></tr>"
        for key, count in sorted(summary["sample"]["outcomes"].items())
    )
    pair = config["pair"]
    if pair:
        pair_note = (f"Pair model {escape(pair['model'])} · "
                     f"local digest {escape(pair['model_digest'] or 'unavailable')}")
        pair_summary = summary["pair"]
        pair_stats = "".join(_metric_rows(pair_summary))
        pair_scope = (
            f"<p>Valid inference on {pair_summary['completed']} of {pair_summary['attempts']} "
            "attempts. End-to-end assessment includes confirmed retrieval misses and cases "
            f"with valid inference. Assessed reachable cases {pair_summary['assessed_reachable_queries']}. "
            f"Unassessed reachable cases {pair_summary['unassessed_reachable_queries']}.</p>"
        )
    else:
        pair_note = "Pair inference skipped in retrieval mode."
        pair_stats = pair_scope = ""
    mode = escape(config["mode"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Petition reference recovery</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:#182134;background:#f7f8fb;margin:0}}
main{{max-width:1100px;margin:auto;padding:2rem 1.25rem}}
table{{width:100%;border-collapse:collapse;background:white;margin:1rem 0}}
th,td{{text-align:left;vertical-align:top;border-bottom:1px solid #d9dfeb;padding:.55rem}}
a{{color:#214f9e}} code{{overflow-wrap:anywhere}} summary{{cursor:pointer;font-weight:600}}
details{{background:white;border:1px solid #d9dfeb;border-radius:.35rem;padding:.85rem;margin:.6rem 0}}
</style><main>
<h1>{title}</h1>
<p>Strict historical BM25 · {mode} mode · {len(results):,} cases · seed {config['seed']}</p>
<p>Snapshot SHA-256 <code>{manifest['dataset_sha256']}</code></p>
<p>{pair_note}</p>
<p><a href="manifest.json">Run manifest</a> · <a href="summary.json">Metrics JSON</a>
· <a href="results.jsonl">Case results</a></p>
<h2>Export and reference extraction</h2><table>{extraction}</table>
<h2>Eligibility across all duplicate rejections</h2>
<p>Reference coverage {coverage}. The score denominators below come from the selected {escape(config['cohort'])} sample.</p>
<table>{attrition}</table>
<h2>Retrieval</h2>
<table>{''.join(_metric_rows(summary['retrieval']))}</table>
{f'<h2>Pair stage</h2>{pair_scope}<table>{pair_stats}</table>' if pair_stats else ''}
<h2>Case outcomes</h2>
<table>{outcome_rows}</table>
<h2>Petitions</h2>
{''.join(_sections(results))}
</main></html>
"""
