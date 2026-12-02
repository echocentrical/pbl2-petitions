# Duplication checker

Finds open petitions that ask for the same thing as a draft. [checker.py](checker.py) ranks open petitions with one of four rankers (strict BM25, a tuned field-weighted BM25F, nomic-embed-text embeddings, or a hybrid of both), and can either ask a local Ollama model to judge the top 20 or show the top 5 and flag the ones whose full-text embedding cosine clears 0.92 as likely duplicates. The [ranker results](#ranker-experiments-november-2026) show the hybrid recovers far more cited targets than strict BM25. It also has `EmbeddingIndex` and `OllamaEmbedder`, which the [website](../website/) server uses for title-embedding nearest neighbours. [service.py](service.py) is the TCP service that the scheduler calls. `python3 -m duplication_checker` starts it on the `[program_b]` address in `app.config` (127.0.0.1:9002). It returns the `hybrid` top 5 open petitions for each draft and marks a petition `same_requested_action` (likely duplicate) when its full-text cosine to the draft is at least 0.92, otherwise `below_threshold` (see [Confidence gate](#confidence-gate)). It uses no chat model. It reads the open petitions in `website/petitions.json`, which the website server keeps current from the live petitions API, and rebuilds its index when that file changes. [evaluation/](evaluation/) scores the checker against petitions staff rejected as duplicates. Tests are in [tests/](tests/). The [pilot manifest](pilot-manifest.json) records the pilot runs below.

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
- Each BM25 index is built over the exact historically eligible documents before ranking. Document counts, frequencies, and average length are calculated inside that index. The in-memory LRU is limited to four distinct eligible ID sets. Okapi BM25 uses `k1=1.2` and `b=0.75`. The query uses distinct case-folded Unicode alphanumeric words across action, background, and additional details. Candidate terms use the same tokenizer. Positive scores rank descending with ascending numeric petition ID as the tie-break. This paragraph describes `--ranking strict`, kept unchanged for comparison; the other rankers are described under [Ranker experiments](#ranker-experiments-november-2026).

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

## Ranker experiments (November 2026)

The checker now has four rankers, selected with `--ranking`, and a confidence-gated output mode, `--mode gated`. Every ranker sees only the draft's three text fields and the eligible candidates' text fields. Pool statistics and candidate vectors come only from the candidates open at `t`.

| `--ranking` | What it does |
| --- | --- |
| `strict` | The unchanged Okapi BM25 baseline described above. |
| `bm25f` | BM25F (Robertson et al. 2004, as used for duplicate bug reports by REP, Sun et al. 2011). It removes 126 English stopwords and applies Porter stemming. Each field gets its own length normalisation (`b=0.9`), and field term frequencies are weighted 5 for action, 1 for background and 0.5 for additional details before one `k1=1.2` saturation. A query term counts once, with weight 2 if it appears in the draft's action and 1 otherwise. |
| `dense` | Cosine similarity between nomic-embed-text vectors of the draft and each candidate, using all three fields joined and the `clustering: ` prefix on both sides. |
| `hybrid` | Weighted reciprocal rank fusion (Cormack et al. 2009), score = Σ wᵢ / (30 + rankᵢ) over the top 200 of each list. It fuses 0.5 × `bm25f`, 1 × dense full text, and 0.5 × dense action-only. |

Vectors live in a content-addressed cache, `.evaluation/embeddings/nomic-embed-text-<digest>/clustering.f32` (gitignored). The key is SHA-256 of the model digest, prefix and exact text, so the key never depends on dates or labels. An index reads only its eligible candidates' vectors, and a miss calls the local Ollama model. Ollama returned bit-identical vectors for a text embedded alone or in a batch. Fill the cache once with:

```sh
python3 -m duplication_checker.evaluation.sweep embed --prefix 'clustering: ' --view full --controls
python3 -m duplication_checker.evaluation.sweep embed --prefix 'clustering: ' --view action --controls
```

The title view took 14 minutes for 61,679 texts on an Apple M5. Ollama embedded 106–150 texts per second on mains power and as few as 5 per second when the machine throttled on battery.

### Held-out split

`--split dev|test` splits by campaign. The split forms connected components over every duplicate rejection's query ID and every recognized cited ID, whatever its wording classification. Queries that cite the same target, or connect through shared targets, therefore fall on the same side. A component goes to test when `sha256(['campaign-components-v1', 42, root])` falls in the lowest 30%. The seed was fixed before any metric was computed, and both policies share the split. Reachable populations are 9,980 dev and 2,463 test at creation time, and 16,077 dev and 3,585 test at moderation time. All tuning used dev. Each test configuration ran once. Every run below uses `--limit 2000 --seed 42 --top-k 50`.

```sh
python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/final-test-created_at-hybrid --time-policy created_at --ranking hybrid \
  --mode retrieval --top-k 50 --limit 2000 --seed 42 --split test
```

### Retrieval results

| Reference metric | Dev created, strict | Dev created, hybrid | Dev moderation, strict | Dev moderation, hybrid | Test created, strict | Test created, hybrid | Test moderation, strict | Test moderation, hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro known-target recall@20 | 2,187 / 2,942 (74.3%) | **2,779 / 2,942 (94.5%)** | 2,522 / 3,457 (73.0%) | **3,202 / 3,457 (92.6%)** | 2,116 / 3,269 (64.7%) | **2,561 / 3,269 (78.3%)** | 2,416 / 3,673 (65.8%) | **2,838 / 3,673 (77.3%)** |
| Macro known-target recall@20 | 79.0% | **97.2%** | 81.0% | **96.9%** | 78.3% | **90.7%** | 82.5% | **93.2%** |
| Hit@20 | 1,690 / 2,000 (84.5%) | **1,970 / 2,000 (98.5%)** | 1,768 / 2,000 (88.4%) | **1,973 / 2,000 (98.7%)** | 1,764 / 2,000 (88.2%) | **1,972 / 2,000 (98.6%)** | 1,815 / 2,000 (90.8%) | **1,988 / 2,000 (99.4%)** |
| MRR@20 | 0.523 | **0.773** | 0.591 | **0.807** | 0.541 | **0.760** | 0.596 | **0.804** |
| Median ranking latency | 0.16 s | 0.53 s | 0.16 s | 0.52 s | 0.16 s | 0.56 s | 0.16 s | 0.55 s |

Test micro recall sits well below dev because of one campaign. In the creation-time test sample, 328 of the 2,000 queries (16%) belong to the 2016 second-EU-referendum wave and cite the same four petitions: [233104](https://petition.parliament.uk/petitions/233104), [234195](https://petition.parliament.uk/petitions/234195), [234393](https://petition.parliament.uk/petitions/234393) and [241418](https://petition.parliament.uk/petitions/241418). Those 1,312 targets are 40% of the micro denominator. Each of those pools held more near-identical referendum petitions than 20 result slots can show, so about half the targets fall outside the top 20, even though hit@20 stays at 98.6%. Without that campaign, creation-time test micro recall@20 is 1,928 / 1,952 (98.8%) for hybrid against 1,668 / 1,952 (85.5%) for strict. At moderation time it is 2,127 / 2,152 (98.8%) against 1,888 / 2,152 (87.7%). Dev holds no comparable campaign. This is the leakage the grouped split exists to expose, so the full-sample figures above remain the headline.

Latency counts index construction, because every historical query has a different eligible pool (about 1,700 documents). A live service builds the index once. A query then costs about 0.1 s of ranking plus one draft embedding. Porter stemming is memoised; without the memo, index construction took 3.6 s per query.

### Ablation

Dev, creation time, the same 2,000 cases throughout. "Official" rows come from `evaluate-duplicates`. "Sweep" rows come from [evaluation/sweep.py](evaluation/sweep.py), which reuses the evaluator's sample selection, pool selection and `summarize()`. The sweep and the evaluator agreed exactly on the strict and hybrid checks.

| Step | Micro@20 | Macro@20 | Hit@20 | MRR@20 | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Strict BM25 (baseline) | 74.3% | 79.0% | 84.5% | 0.523 | official |
| + stopwords and Porter stemming | 78.6% | 83.3% | 88.2% | 0.554 | sweep |
| + `k1=2`, `b=0.9` | 80.6% | 85.2% | 89.6% | 0.577 | sweep |
| BM25F field weights and draft-title term weight (`bm25f`) | 85.7% | 89.7% | 93.2% | 0.649 | official |
| Dense, action only | 87.2% | 91.1% | 94.0% | 0.696 | sweep |
| Dense, all three fields (`dense`) | 93.8% | 96.9% | 98.5% | 0.780 | official |
| RRF of 0.5 × `bm25f` + dense full text | 94.2% | 97.1% | 98.5% | 0.765 | sweep |
| + 0.5 × dense action (`hybrid`) | **94.5%** | **97.2%** | **98.5%** | 0.773 | official |

At moderation time the official dev runs give 73.0% (strict), 84.2% (`bm25f`), 92.1% (`dense`) and 92.6% (`hybrid`). Full-text embeddings account for most of the gain. Fusion adds 0.7 points over dense alone. A paired McNemar test over cited targets found `hybrid` recovering 41 targets that dense missed, against 21 the other way (p = 0.015).

### Confidence gate

The 20-candidate list is long, so the shipped output is short. The checker always shows the `hybrid` top 5 as similar petitions, and it flags a petition as a likely duplicate only when the full-text cosine between the draft and that petition is at least 0.92. `--mode gated --judge cosine` runs this. It needs no chat model, and it reuses the embedding cache.

```sh
python3 -m duplication_checker.evaluation evaluate-duplicates --cases .evaluation/cases \
  --output .evaluation/final-test-created_at-hybrid-gated-cosine-reachable --time-policy created_at \
  --ranking hybrid --mode gated --judge cosine --shortlist 5 --keep 5 --top-k 50 \
  --limit 2000 --seed 42 --split test --cohort reachable   # then --cohort controls
```

The false-positive guard uses published petitions that were never rejected, judged at their creation time. A flag on a control counts as a false positive, but staff may have missed some real duplicates, so the control flag rate is an upper bound.

**Choosing the gate on dev.** The first 300 dev duplicates and 300 dev controls from the 2,000-case dev sample were each scored on the hybrid top 5 with two signals. The first was full-text cosine. The second was a gemma4 pointwise judge, which reads P(same action) from the A/B/C answer token's log-probabilities (Zhuang et al. 2024). At every matched control flag rate, the two found about the same share of duplicates:

| Gate | Duplicates with a cited target flagged | Controls flagged |
| --- | ---: | ---: |
| gemma4 P(same) ≥ 0.5 | 29.3% | 4.7% |
| cosine ≥ 0.90 | 28.7% | 7.7% |
| gemma4 P(same) ≥ 0.85 | 10.0% | 1.7% |
| cosine ≥ 0.92 | 10.3% | 1.7% |
| gemma4 P(same) ≥ 0.95 | 5.0% | 0.0% |
| cosine ≥ 0.94 | 4.3% | 0.0% |

The judge costs about 1 s per pair on a warm runner, and cosine costs nothing, so cosine became the default judge. `--judge ollama --model gemma4` keeps the LLM judge available. Two practical findings came out of it. First, gemma4 is a thinking model, and without `think: false` the first token is often the thinking marker, so cited duplicates scored a median P(same) of only 0.15. The judge now disables thinking when Ollama reports the capability. Second, the judge's `num_ctx` must match the pair provider's 8192. Otherwise Ollama reloads the model whenever the two alternate, at about 19 s per call. The cut of 0.92 was the strictest that still flagged about a tenth of duplicates on dev, matching the brief's preference for no false positives.

**Official runs.** These are 2,000 duplicates and 2,000 controls per split, at creation time, from the `hybrid` top 5 with cosine ≥ 0.92 and at most 5 flags. Each test configuration ran once.

| Metric | Dev | Test |
| --- | ---: | ---: |
| Top 5 shown contains a cited target | 1,836 / 2,000 (91.8%) | 1,815 / 2,000 (90.8%) |
| End-to-end reference recovery (a cited target flagged) | 267 / 2,000 (13.4%) | 251 / 2,000 (12.6%) |
| Conditional pair reference recovery (cited target in the top 5 judged) | 267 / 1,970 (13.6%) | 251 / 1,972 (12.7%) |
| Duplicates with any flag | 314 / 2,000 (15.7%) | 314 / 2,000 (15.7%) |
| Flags on duplicates that staff did not cite | 84 / 363 (23.1%) | 88 / 341 (25.8%) |
| **Controls flagged (false-positive guard)** | **63 / 1,993 (3.2%)** | **62 / 1,995 (3.1%)** |
| Flags per control | 0.036 | 0.034 |
| Median ranking + gate latency | 0.33 s | 0.30 s |

Seven dev controls and five test controls had no eligible candidate, so they had nothing to judge. The 300-case dev study found 1.7% of controls flagged. The 2,000-case official run found 3.2%, which is within the smaller sample's noise. The gate's reach is the weak point. Staff often cite a broader or differently worded petition as the duplicate, and published petitions often have a close neighbour on the same topic that asks for a different or opposite action. As a result, no similarity threshold, and not the gemma4 judge either, separates the two at a low false-positive rate. The short list does the work: about 91% of drafts see a cited target among the 5 petitions shown. The flag is a high-precision extra for about one in eight drafts.

The original 20-candidate full mode with `qwen2.5-coder:7b` was not rerun. Gated mode replaced it as the output the checker is meant to give.

### What did not work

- **TM2C2 convex fusion** (Bruch et al. 2023) lost to RRF once full-text embeddings were in: 93.8% at its best α = 0.9, against 94.2% for RRF. With title-only vectors it tied RRF at about 92%.
- **Equal-weight lexical fusion.** Weighting `bm25f` 1 instead of 0.5 cost 0.4 points at RRF k = 10 and 1.0 point at k = 60. For the final three-list fusion, k = 10, 30 and 60 differed by 0.1 points.
- **Cross-field lexical views** (title-to-title, body-to-title and similar, as in Dupe and DupPredictor) added nothing. Adding title-to-title lost targets: 8 gained against 46 lost (p < 0.0001).
- **Dense Rocchio pseudo-relevance feedback** gained 0.3–0.5 points. Only one of four settings reached p = 0.03, which does not survive the multiple comparisons, and it costs three to five times the dense scoring. It was not kept.
- **The literature's caution on stemming and stopwords** did not transfer. CQADupStack reported both hurt duplicate-question retrieval. Here they added 4.3 points.
- **Not run.** The nomic `search_query`/`search_document` and `classification` prefix comparison stalled when the machine throttled Ollama on battery to about 5 texts/s. A partial cache exists, and `sweep embed` resumes it. The LLM listwise-style rerank of the top 30 for recall@20 stopped after about 70 of 100 queries, when the target changed to returning only confident matches.

### Next ideas

- **Crowded campaigns.** When an eligible pool holds many near-identical petitions, as in the 2016 referendum wave, staff cite a subset. Grouping near-duplicate open petitions before ranking, and returning one representative per group, would free the remaining slots.
- **Prefix comparison.** Finish the `search_query`/`search_document` run on the full-text view. The cache resumes.
- **A stronger judge for the flag.** gemma4 did no better than cosine. A larger local model, or a trained pair classifier on staff-cited pairs and close but uncited neighbours, might separate same-action pairs from same-topic ones. The 300 + 300 dev set in `.evaluation/sweep-cache/confidence-*.json` is ready to compare against.
- **Audit the flagged controls.** Some of the 3% are probably real duplicates that staff missed. Reading them by hand would put a lower bound on the true false-positive rate.
- **Website follow-up.** The website's similar-petition check still uses title-only embeddings with a 0.25 distance threshold. The `hybrid` ranker with the confidence gate should replace it. That work is out of scope here.

## Verification and next experiments

All 43 tests in this module pass. The unit suite covers Porter stemming, BM25F field weighting and pool statistics, hybrid fusion arithmetic over eligible vectors only, the content-addressed embedding cache, the log-probability judge and the cosine gate, the campaign split and controls, the guard metrics, gated mode, modern and archived URL forms, HTML entities, mixed wording, local resolution, missing dates, opening and closing boundaries, self-exclusion, strict statistics, text-only inference inputs, missed-target isolation, Ollama response validation, resume and invalidation, stable sampling, and hand-calculated reference metrics.

Expand the retrieval pilot using the scaling command above. For a direct timing-policy comparison, evaluate a common sample with a target reachable under both policies. Review a stratified sample of bare links, mixed comments, and unlinked model returns independently. If future work tunes thresholds or trains a checker, split by campaign or cited target where possible and keep held-out cases untouched.
