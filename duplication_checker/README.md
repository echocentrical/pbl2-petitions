# Duplication checker

Finds open petitions that ask for the same thing as a draft. [checker.py](checker.py) ranks open petitions by shared words (BM25) and can optionally ask a local Ollama model to judge the top 20. It also has `EmbeddingIndex` and `OllamaEmbedder`, which the [website](../website/) server uses for title-embedding nearest neighbours. [service.py](service.py) is the TCP service that the [orchestrator](../orchestrator/) calls. It ranks with BM25 and judges the top 10 with a local model. [evaluation/](evaluation/) scores the checker against petitions staff rejected as duplicates. Tests are in [tests/](tests/). The [pilot manifest](pilot-manifest.json) records the pilot runs below.

The rest of this page describes the historical evaluation.

The evaluator measures whether the checker recovers Parliament petition IDs cited by staff in duplicate rejections. Creation time is the primary test. Moderation time is a separate reconstruction of what staff could have seen. A comment link is evidence of an administrative reference. The export cannot establish whether the cited list exhausts the possible same-action duplicates.

## Run it

From the repository root, use Python 3.9 or later. The retrieval path uses the standard library. The pair path requires a running local Ollama server with an installed GGUF model.

```sh
python3 -m duplication_checker.evaluation build-cases \
  --dataset dataset/petitions_2015.01.01-2026.10.31.json --output .evaluation/cases

python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/pilot-created-retrieval --time-policy created_at \
  --ranking strict --mode retrieval --top-k 50 --limit 40 --seed 42

python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/pilot-rejected-retrieval --time-policy rejected_at \
  --ranking strict --mode retrieval --top-k 50 --limit 40 --seed 42

python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/pilot-created-full --time-policy created_at \
  --ranking strict --mode full --top-k 20 --limit 1 --seed 42 \
  --model qwen2.5-coder:7b --timeout 180

python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/pilot-rejected-full --time-policy rejected_at \
  --ranking strict --mode full --top-k 20 --limit 1 --seed 42 \
  --model qwen2.5-coder:7b --timeout 180

python3 -m unittest discover -v
```

For a larger retrieval run, choose a new output directory, set `--limit 200`, and repeat for each policy. For a larger pair run, choose a new directory and set an explicit small `--limit`. The CLI defaults to 50 retrieval queries or five full queries, with one worker and up to four via `--workers`. The full mode always compares at most 20 retrieved candidates. `--top-k 50` adds diagnostic ranks to the local report. The default cohort samples reference-reachable cases. `--cohort all` samples from all duplicate rejections and reports reachable results with their own denominators.

Reissue the same command to resume from per-case checkpoints. Use `--retry-provider-errors` to retry timeout, unavailable, or invalid-response checkpoints with the same pinned model. Use a new output directory if the source artifacts, sample, code, or model identity changes. The run manifest records hashes for the dataset, corpus, labels, and evaluator code, plus sampling and model configuration. Each checkpoint also fingerprints the as-of time, draft, and eligible candidate content. Let a `build-cases` invocation finish before launching evaluations against its outputs.

Each run writes `report.html`, `summary.json`, `manifest.json`, `results.jsonl`, and individual `checkpoints/<query-id>.json`. The report includes linked query and candidate IDs, rank, evidence status, and pair decisions. The separately built `corpus.jsonl` contains source text and dates, and `labels.jsonl` contains evaluator evidence and eligibility statuses. Open `audit.json` for snapshot-level details. The [committed pilot manifest](pilot-manifest.json) records the selected IDs, configuration, metrics, and original run fingerprints. It records the snapshot filename so the absolute local path stays in the local run manifests.

## Export and reference audit

The supplied Downloads path was absent. The dataset used was the local copy from `main`, available under `dataset/` in the `Marvel` worktree. Its SHA-256 matches the supplied value, `cecc9364038dd0c79b32e637e87f651ac80c780fd41df424bb388c79aecf07f8`. The 261 MiB export contained 130,884 unique petition IDs. The builder streamed the JSON array.

| Extraction step | Cases |
| --- | ---: |
| Duplicate rejection code | 45,169 |
| Nonblank `rejection.details` | 44,999 |
| At least one HTTP(S) link | 44,936 |
| At least one recognized UK Parliament ID | 44,875 |
| More than one distinct recognized ID | 6,860 |
| At least one other petition found in the export | 44,821 |
| At least one recognized ID missing from the export | 51 |
| At least one self-link | 6 |
| At least one explicit reference | 20,343 |
| At least one recognized link requiring wording review | 24,584 |

Rows can overlap. The parser found 61,389 recognized link occurrences and 20,026 unsupported occurrences, including external links and URLs outside the accepted path policy. The exploratory comparison that ignores phrasing and requires a nonnull `closed_at` gives 26,996 creation-time and 44,069 moderation-time cases with a date-confirmed cited target. The exploratory counts supplied with the task were 26,981 and 44,030 with the narrower absolute-link scan. Other string-valued comment fields in the duplicate records yielded zero link-bearing records and contributed zero labels.

The parser extracts HTTP(S) URLs, unescapes entities, strips trailing prose punctuation, and validates hosts and paths before assigning an ID. The accepted namespace covers modern UK Parliament petition URLs, modern archive path and capture wrappers, and the Parliament moderator host’s petition paths. Historic Directgov and Number 10 IDs and other platforms stay outside the Parliament ID namespace. Evidence preserves the source field, raw reference, canonical URL for recognized IDs, parser version, phrasing classification, and local resolution. Repeated mentions retain their evidence and count once per query-target in metrics.

Positive links require same/similar wording or an explicit sign recommendation in the preceding span. A list can inherit its recommendation wording. Links introduced as informational, uncertain, or merely helpful, and links with no explicit wording, enter review. The heuristic can miss genuine references in terse or unusual comments and can misread mixed phrasing. The three provided examples were re-read from the export and resolved locally. All three cited targets lack a recorded stop and remain unknown under both strict policies. [783344 → 766448 query](https://petition.parliament.uk/petitions/783344) · [766448 target](https://petition.parliament.uk/petitions/766448) · [782110 → 772191 query](https://petition.parliament.uk/petitions/782110) · [772191 target](https://petition.parliament.uk/petitions/772191) · [782064 → 778218 query](https://petition.parliament.uk/petitions/782064) · [778218 target](https://petition.parliament.uk/petitions/778218)

## Historical eligibility and the checker

- **Creation time, primary.** `t = query.created_at` approximates drafting or submission. The export does not record the precise author-edit timestamp.
- **Moderation time, secondary.** `t = query.rejected_at` reconstructs the lookup opportunity at the rejection decision.
- All times use UTC. A candidate must have text and a recorded interval with `opened_at <= t < min(recorded closed_at, recorded rejected_at)`. The stop instant is exclusive. The query itself is excluded. Missing opening or stopping evidence and contradictory intervals are unknown where the available dates cannot establish ineligibility. Current state is used only in the audit.
- The audit found 2,226 opened records without a stop, zero records without draft text, and zero contradictory recorded intervals. The most recent opening and rejection were October 30, 2026 UTC. The most recent update was November 2, 2026 at 04:37:50 UTC. These are record maxima. They do not establish when the export finished or confirm that an individual petition stayed open. The evaluator uses recorded stops and makes no date imputation from the filename, nominal petition lifespan, or Parliament transitions. Unrecorded early closure, transition events, and historical text revisions may affect this reconstruction.
- The application was absent from both branches. [checker.py](checker.py) provides the shared `DraftBundle`, `Candidate`, `BM25Index`, snapshot-selection helper, and local `OllamaPairProvider`. A current snapshot caller can supply its eligible IDs through `select_snapshot_candidates`. The historical CLI builds its pool from recorded intervals and calls the same index and provider. Only the original three text fields and innocuous run ID enter the pair draft. Candidate inputs contain IDs and the original text fields. The corpus selector alone reads dates. The evaluator alone reads comments, reference IDs, and eligibility labels.
- Each BM25 index is built over the exact historically eligible documents before ranking. Document counts, frequencies, and average length are calculated inside that index. The in-memory LRU is limited to four distinct eligible ID sets. Okapi BM25 uses `k1=1.2` and `b=0.75`. The query uses distinct case-folded Unicode alphanumeric words across action, background, and additional details. Candidate terms use the same tokenizer. Positive scores rank descending with ascending numeric petition ID as the tie-break. Only strict ranking is implemented.

| Exclusive cohort across 45,169 duplicate rejections | Creation time | Moderation time |
| --- | ---: | ---: |
| Reachable explicit reference | 12,443 | 19,662 |
| Temporally unreachable explicit references | 7,696 | 107 |
| Eligibility unknown for an explicit reference | 172 | 542 |
| Explicit target unresolved or text unavailable | 32 | 32 |
| Links that require review only | 24,593 | 24,593 |
| No extracted HTTP(S) reference | 233 | 233 |
| **Reachable coverage** | **12,443 / 45,169 (27.55%)** | **19,662 / 45,169 (43.53%)** |

A query with an eligible explicit reference is reachable. Otherwise the cohort uses the first applicable status in this order: unknown eligibility, unresolved target, temporally unreachable, review, or no link. Individual link statuses remain in the case evidence.

## Strict retrieval pilot

Seed 42 ranks IDs by a hash of seed and ID. The first 40 reachable IDs from each policy formed its retrieval sample. The two policies draw from different eligible populations, so the scores describe each pilot separately. Decimal numerators are sums of per-query recalls or reciprocal ranks.

| Reference metric | Creation time | Moderation time |
| --- | ---: | ---: |
| Hit@15 | 33 / 40 (82.5%) | 33 / 40 (82.5%) |
| Hit@20 | 36 / 40 (90.0%) | 35 / 40 (87.5%) |
| Micro known-target recall@15 | 41 / 75 (54.7%) | 46 / 84 (54.8%) |
| Micro known-target recall@20 | 46 / 75 (61.3%) | 51 / 84 (60.7%) |
| Macro known-target recall@15 | 27.7833 / 40 (69.5%) | 28.2381 / 40 (70.6%) |
| Macro known-target recall@20 | 30.9833 / 40 (77.5%) | 30.6071 / 40 (76.5%) |
| MRR@20 | 21.8520 / 40 (0.5463) | 24.1818 / 40 (0.6045) |

Hit counts queries with at least one known reference in range. Micro recall counts recovered targets across the sample. Macro recall averages each query's share of recovered targets. MRR uses the first known reference within 20, with zero for a miss. Both 40-case runs ranked all selected queries with zero pool errors. Ranking averaged 0.099 seconds (3.945 seconds / 40) at creation time and 0.102 seconds (4.073 seconds / 40) at moderation time, including index construction on cache misses. Both pilots recovered three extra cases by rank 50, reaching 39 / 40 at creation time and 38 / 40 at moderation time. A creation-time example is query 249792, whose first reference 241418 ranked 21. [249792 query](https://petition.parliament.uk/petitions/249792) · [241418 target](https://petition.parliament.uk/petitions/241418)

## Local pair pilot

The full runs use the first reachable ID per policy from the same seeded order. They compare the original draft against the first 20 lexical matches. Ollama runs `qwen2.5-coder:7b`, a local GGUF checkpoint with digest `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`. The provider verifies the local digest before sending petition text and validates a decision with a short explanation for every candidate ID. The model receives no label evidence. The pair prompt compares the requested government action and uses four decisions: `same_requested_action`, `related_but_different_action`, `unrelated`, and `uncertain`.

Two preliminary 20-candidate requests hit the 120-second timeout. The pilot uses a 180-second timeout, an 8,192-token context, a 1,200-token generation limit, and concise coded responses with one JSON key per candidate. The provider expands the wire codes into the four decision names and rejects explanations that only repeat a category. An earlier real run returned categories in place of explanations and was excluded from the final pilot. Temperature is zero. All attempts used the same installed checkpoint and strict ranking.

End-to-end reference recovery requires an eligible target both in the first 20 results and returned as `same_requested_action`. The denominator includes assessed reachable cases with valid pair inference or a confirmed top-20 miss. Cases with a top-20 reference and unavailable, invalid, or timed-out inference remain unassessed. The confirmed recovery share over all reachable sampled cases is a lower bound when there are unassessed cases. Conditional pair recovery uses valid responses with at least one reference in the shortlist. The alternative count includes `uncertain` reference returns. The uncertainty rate counts valid responses with any uncertain pair. Provider failure rates count attempted queries. Unlinked same-action returns are flagged for independent manual assessment.

| Reference metric or provider outcome | Creation time | Moderation time |
| --- | ---: | ---: |
| End-to-end reference recovery | 1 / 1 | 1 / 1 |
| Conditional pair-stage recovery | 1 / 1 | 1 / 1 |
| End-to-end recovery including uncertain returns | 1 / 1 | 1 / 1 |
| Conditional recovery including uncertain returns | 1 / 1 | 1 / 1 |
| Queries with any uncertain pair | 0 / 1 | 0 / 1 |
| Provider unavailable | 0 / 1 | 0 / 1 |
| Invalid response | 0 / 1 | 0 / 1 |
| Timeout | 0 / 1 | 0 / 1 |
| Mean pair latency | 25.11 s / 1 | 22.02 s / 1 |

Both policies selected query 246975. The creation-time run recovered 241418 at rank 1 with the reason “both ban another EU referendum.” The moderation-time run recovered 241418 at rank 1, with a less specific explanation that the petitions requested the same government action. It also retrieved cited target 250967 at rank 20 and classified it as unrelated. Each run returned validated decisions for all 20 candidates. This is one distinct query tested at two times, so the pair results establish that the pipeline works on this case. [246975 query](https://petition.parliament.uk/petitions/246975) · [241418 target](https://petition.parliament.uk/petitions/241418) · [250967 target](https://petition.parliament.uk/petitions/250967)

## Verification and next experiments

All 32 tests in this module pass. The unit suite covers modern and archived URL forms, HTML entities, mixed wording, local resolution, missing dates, opening and closing boundaries, self-exclusion, strict statistics, text-only inference inputs, missed-target isolation, Ollama response validation, resume and invalidation, stable sampling, and hand-calculated reference metrics.

Expand the retrieval pilot using the scaling command above. For a direct timing-policy comparison, evaluate a common sample with a target reachable under both policies. Review a stratified sample of bare links, mixed comments, and unlinked model returns independently. If future work tunes thresholds or trains a checker, split by campaign or cited target where possible and keep held-out cases untouched.
