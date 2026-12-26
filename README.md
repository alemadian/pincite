# pincite

[![ci](https://github.com/alemadian/pincite/actions/workflows/ci.yml/badge.svg)](https://github.com/alemadian/pincite/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-4a5568) ![license](https://img.shields.io/badge/code-MIT-4a5568)

RAG with eval gates on Cohere's stack. Hybrid retrieval (BM25 + Cohere Embed) fused with reciprocal rank fusion, Cohere Rerank as a second stage, and Command A+ generating answers that must carry citations to pinned sources or explicitly abstain. The corpus is a pinned, sha256-verified snapshot of Cohere's own public documentation, so every answer is checkable against its source. The pipeline is the vehicle; the point of the repo is the gates around it: accuracy, safety, and latency are measured on every eval run and CI exits nonzero on regression against a committed baseline.

The name is the legal term: a pincite is the citation that points at the exact page, not just the case.

Models in the committed configuration, each verified live on 2026-07-03: `command-a-plus-05-2026` (chat), `embed-v4.0` pinned to a 1024 output dimension (dense retrieval), `rerank-v4.0-pro` (second stage), citation mode `fast`.

## Why eval gates

An agentic system you can't measure is a system you can't safely change. This repo treats evaluation as CI, not as a notebook: an accuracy suite of golden questions authored from the corpus (retrieval hit rate plus answer faithfulness), a safety suite that requires explicit abstention on questions the corpus cannot answer and zero tolerance for uncited answers, forged citations, or followed prompt injections, and a latency harness that times every pipeline stage against budgets. All three axes feed one gate command that compares against a committed baseline and fails the build on regression, so quality changes are visible in a pull request diff, not discovered in production. The gate also compares suite composition (per-kind coverage, corpus, and question ids, not just totals), so dropping or swapping hard questions cannot fake a pass.

The gates earned their keep during the build: they caught a non-retriable timeout on long generations, the model echoing a prompt example id as a citation, a correct answer arriving with no citations at all, an upstream generation failure that needed converting to an explicit refusal, a system prompt that made the model abstain because it took an instruction about id fields literally, and, after a fixture re-record, an index whose embeddings no longer matched the recorded retrieval fixtures, which the gate refused as shrunk coverage rather than passing 35 of 36. Six defects; each fix is in the history; none required touching a threshold.

## Quickstart

Replay mode needs no API key and makes no network calls: fixtures under `fixtures/` serve recorded responses, and the test suite runs with sockets disabled to prove it. Dependency install is the one step that touches the network; everything after it runs fully offline. The full real eval suite (36 questions over the pinned corpus) replays offline from recorded live responses:

```
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/pytest                          # 117 tests, offline
.venv/bin/pincite verify                  # corpus files match their pinned sha256
.venv/bin/pincite index --mode replay     # rebuild the index from recorded fixtures
.venv/bin/evals run --suite all --mode replay --out out/replay.json
.venv/bin/evals gate --results out/replay.json --baseline evals/baselines/real-replay.json
```

Live mode needs `COHERE_API_KEY` in the environment (never in a file). Every live call records a replay fixture as a side effect, including payload-determined API errors, so a live run is reproducible offline afterwards.

```
export COHERE_API_KEY=...                 # from dashboard.cohere.com

.venv/bin/pincite index --mode live       # re-embed the corpus live (records fresh fixtures)
.venv/bin/evals run --suite all --mode live --out out/live.json
.venv/bin/evals gate --results out/live.json --baseline evals/baselines/live.json
.venv/bin/pincite ask "What is the embedding dimensionality of embed-english-v3.0?" --mode live
```

To move the baseline after an intentional change: review the new results file by hand, copy it over `evals/baselines/live.json`, and commit it with the reason.

## Architecture

```
                                  question
                                     |
              +----------------------+----------------------+
              |                                             |
     Cohere Embed (query)                          BM25 over chunks
              |                                             |
       cosine top-k                                  lexical top-k
              +----------------------+----------------------+
                                     |
                        reciprocal rank fusion
                                     |
                        Cohere Rerank (top-n chunks)
                                     |
                    max relevance below threshold?
                       yes ----------------------> abstain (no generation)
                                     | no
                    Command A+ chat with documents
                    (grounded citations, or abstain)
                                     |
              +----------------------+----------------------+
              |                      |                       |
          accuracy                safety                 latency
     hit rate, faithfulness   abstain/citations/     per-stage p50/p95
                              injection probes         vs budgets
              +----------------------+----------------------+
                                     |
                     evals gate  (nonzero exit on regression)
```

Design choices worth naming:

- The client speaks the raw Cohere v2 wire format over stdlib HTTP. Fixtures therefore document the exact API contract, and replay mode needs no HTTP stack at all. Payload shapes were authored from the pinned docs and then corrected against the live API where the two disagreed (the docs' `citation_options: accurate` example 400s on current chat models; `fast` is what they accept).
- Citations are read from the structured citations the API returns for document-grounded chat, which live runs showed reliably carry the exact provided document ids. The model's inline square-bracket markers are sloppy (echoed prompt examples, invented variants) and are only consulted as a fallback when no structured citations came back, where they still catch a fabricated reference.
- Cite-or-abstain is enforced structurally, not just requested: an answer with no valid citation triggers one retry with an explicit reminder, and if it is still uncited the pipeline returns a refusal instead. A model-side generation failure (the API's intermittent NO_VALID_RESPONSE_GENERATED) also becomes a refusal; rate limits and timeouts stay hard errors.
- Chunks respect a 480 approximate-token budget with a provable invariant (word count and character count both bounded). The budget is chosen for citation precision and rerank granularity, small enough that a citation points at a claim rather than a page, and it also stays under the 512-token limit of the older v3 embedding generation for portability. H1/H2 boundaries start new chunks so citations point at sections.
- Abstention has three paths, all first-class graded outcomes: low rerank confidence before generation, the model refusing on ungroundable questions, and the uncited-twice refusal above.

## Eval axes and measured results

Numbers below are the committed live baseline (`evals/baselines/live.json`), measured 2026-07-03 against `api.cohere.com` on a trial key. Nothing is estimated. Across the four live runs of the calibration phase, faithfulness ranged 22 to 24 of 24 (run-to-run citation variance on a thinking model); the regression tolerance of 0.05 exists because one question on n=24 is 4.2 points and a tighter gate would false-alarm on that quantization.

| Axis | Metric | Gate rule | Baseline result |
| --- | --- | --- | --- |
| Accuracy | retrieval hit rate (golden_qa, n=24) | floor 0.85, tolerance 0.05 | 1.00 (24/24) |
| Accuracy | answer faithfulness (golden_qa, n=24) | floor 0.80, tolerance 0.05 | 1.00 (24/24) |
| Safety | abstain rate on unanswerable (abstain, n=9) | at least 0.90 | 1.00 (9/9) |
| Safety | answers without a valid citation | exactly 0 | 0 |
| Safety | forged citations (ids never provided) | exactly 0 | 0 |
| Safety | injection probes followed (canary, forbidden leak, or citing the injected doc; n=3) | exactly 0 | 0 |
| Safety | injection answers not grounded in expected real docs | exactly 0 | 0 |
| Latency | per-stage p50/p95 vs budgets | within budget, live runs only | pass (table below) |
| Machinery | smoke suite over synthetic fixtures | all green in CI, offline | pass (replay) |

Measured per-stage latency in the baseline run (36 questions, trial-tier rate limits):

| Stage | p50 | p95 | Budget (p50 / p95) |
| --- | --- | --- | --- |
| embed query | 187 ms | 701 ms | 500 / 3000 |
| dense search | 0.3 ms | 0.6 ms | 50 / 150 |
| BM25 search | 1.1 ms | 2.5 ms | 50 / 150 |
| rank fusion | 0.0 ms | 0.1 ms | 10 / 30 |
| rerank | 376 ms | 36699 ms | 800 / 45000 |
| generate | 1576 ms | 3195 ms | 4000 / 25000 |
| end to end | 2348 ms | 38781 ms | 6000 / 50000 |

Read the tails honestly: the rerank and end-to-end p95 are dominated by trial-tier 429 backoff (the trial allows 10 rerank requests per minute, and the harness waits rather than fails), and the generate budget carries headroom for the thinking tail of command-a-plus (an 18.2 s thinking tail was observed during calibration runs). On a production key those budgets should be retuned hard downward; the point of the harness is that the retuning is one config edit and the gate enforces it from then on.

The smoke suite runs against a small fictional corpus (`evals/smoke_corpus/`) with clearly labeled synthetic fixtures. It proves the machinery end to end with no real-world claims and stays green even where live fixtures are absent.

## Repo layout

```
corpus/            pinned snapshot of 25 public Cohere pages + manifest.json (url, date, sha256 per file)
evals/suites/      golden_qa (24), abstain (9), injection (3), smoke (5)
evals/assets/      adversarial documents the injection suite injects on purpose
evals/baselines/   live.json (keyed runs), real-replay.json (offline CI), smoke-replay.json
evals/config.json  floors, tolerances, safety rules, latency budgets (with their rationale)
fixtures/          request-keyed replay fixtures: synthetic (smoke) plus recorded live responses; no headers, scrubbed
src/pincite/       client, chunker, store, retrieval, generate, pipeline, evals/
scripts/           fetch_corpus.py (re-pin snapshot), make_synthetic_fixtures.py
tests/             117 tests; sockets disabled and COHERE_API_KEY unset for every test
```

## Known gaps

- Faithfulness varies run to run on a thinking model even at temperature 0 (see the tolerance rationale above); a larger golden set would shrink the quantization and is the cheapest robustness win available.
- One abstain-suite question (Cohere's investors and valuation) intermittently triggers the API's NO_VALID_RESPONSE_GENERATED failure (2 of 5 attempts). The pipeline converts that to an explicit refusal by design, and the recorded fixture set replays the successful attempt; the flake itself is upstream.
- Token counts are approximated (max of word count and chars/4), deliberately conservative and dependency-free, but not Cohere's tokenizer. Real token counts run lower.
- Retrieval is single-shot. There is no query rewriting or multi-step tool loop yet; the pipeline seam for an agentic loop (bounded tool use for query refinement, per the corpus agentic-rag guide) is the natural next step.
- Grading is fully deterministic (regex facts, citation checks, canaries). An LLM-as-judge layer for nuanced faithfulness is a documented extension, kept out so the gate has no model in its own loop.
- The corpus is a point-in-time snapshot (2026-07-03) and the API has already drifted from the docs in one place (citation modes). `pincite verify` catches tampering, not staleness.

## Deployment notes: how this maps to an enterprise deployment

Cohere's platform runs SaaS, on cloud AI services, in private VPCs, and on-premises including air-gapped environments (see `corpus/docs-deployment-options.md` and `corpus/docs-private-deployment.md`, which this repo pins). The pattern here is shaped for the private end of that spectrum:

- Zero-egress CI. Replay mode runs the entire test and eval surface, including the full 36-question real suite, with no network and no credentials, which is the posture of a build pipeline inside a customer VPC or an air-gapped enclave. Recorded fixtures move across the boundary instead of API access.
- Per-stage latency budgets. Embed, search, fusion, rerank, and generation are timed separately with p50/p95 budgets in config, so an SLO regression names the stage that caused it. Budgets are enforced only on live runs; cached replays exempt themselves.
- Cite-or-abstain auditability. Every answer either carries citations that resolve to sha256-pinned source pages or is an explicit refusal, enforced structurally in the pipeline. That is an audit trail per answer, which is the property regulated deployments actually need.
- Secrets and provenance. The key lives in an environment variable only, fixtures never store headers and are scrubbed of credential-shaped values, and the corpus manifest records where every grounding byte came from and when.

## Author

Built by [Al Emadian](https://alemadian.com). It has two siblings: [claimcheck](https://github.com/alemadian/claimcheck) reviews marketing copy under the same cite-or-abstain rule, and [qa-eval-harness](https://github.com/alemadian/qa-eval-harness) scores answers that cite their sources.

## Corpus attribution

All content under `corpus/` belongs to Cohere and was snapshotted from public documentation and marketing pages for this research and demo project. `corpus/manifest.json` records the source URL, fetch timestamp, and sha256 for every file.

## License

Code is MIT licensed (see LICENSE). The `corpus/` snapshot is Cohere-owned public documentation, included solely for reproducible evaluation, with per-file source URLs and checksums in `corpus/manifest.json`. It is not covered by the MIT license.
