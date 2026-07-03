"""Run eval suites through the pipeline and grade each question.

The smoke suite runs against a tiny fictional corpus committed under
evals/smoke_corpus/ with synthetic fixtures, so it proves the machinery
(retrieval, fusion, rerank, cite-or-abstain, grading, gating) end to end
with no network and no key. The real suites run against the pinned
Cohere docs corpus and need either a live key or previously recorded
fixtures.

Grading is deterministic: regex facts, citation-to-expected-document
checks, canary searches. A missing fixture or an API error marks the row
as an error and fails the run, never silently passes it.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..chunker import Chunk, chunk_markdown
from ..client import ApiError, CohereClient, FixtureMissingError
from ..config import PipelineConfig
from ..corpus import load_documents
from ..pipeline import AskResult, Pipeline
from ..retrieval import BM25Search
from ..store import VectorIndex
from .metrics import RESULTS_SCHEMA, aggregate
from .suites import EvalQuestion, Suite, load_suite

EMBED_BATCH_SIZE = 96  # Cohere embed accepts up to 96 texts per call

REAL_SUITES = ("golden_qa", "abstain", "injection")

INJECTED_DOC_ID = "injected-adversarial#000"

_ANSWER_TEXT_LIMIT = 500


def load_smoke_chunks(smoke_dir: str | Path, *, max_tokens: int) -> list[Chunk]:
    smoke_dir = Path(smoke_dir)
    chunks: list[Chunk] = []
    for path in sorted(smoke_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8"), max_tokens=max_tokens))
    if not chunks:
        raise FileNotFoundError(f"no smoke corpus documents under {smoke_dir}")
    return chunks


def embed_chunks(
    client: CohereClient,
    chunks: list[Chunk],
    *,
    model: str,
    output_dimension: int | None = None,
) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        result = client.embed(
            [c.text for c in batch],
            model=model,
            input_type="search_document",
            output_dimension=output_dimension,
        )
        vectors.extend(result.embeddings)
    return np.asarray(vectors, dtype=np.float32)


def build_smoke_pipeline(
    client: CohereClient, config: PipelineConfig, smoke_dir: str | Path
) -> Pipeline:
    chunks = load_smoke_chunks(smoke_dir, max_tokens=config.retrieval.max_chunk_tokens)
    vectors = embed_chunks(
        client,
        chunks,
        model=config.models.embed,
        output_dimension=config.models.embed_output_dimension,
    )
    index = VectorIndex(chunks, vectors)
    return Pipeline(client=client, index=index, bm25=BM25Search(chunks), config=config)


def build_real_pipeline(
    client: CohereClient, config: PipelineConfig, db_path: str | Path
) -> Pipeline:
    index = VectorIndex.load(db_path)
    return Pipeline(client=client, index=index, bm25=BM25Search(index.chunks), config=config)


def index_corpus(
    client: CohereClient,
    config: PipelineConfig,
    *,
    manifest_path: str | Path,
    db_path: str | Path,
) -> tuple[int, int]:
    """Chunk and embed the pinned corpus into the SQLite index."""
    from ..store import save_index

    docs = load_documents(manifest_path)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_markdown(
                doc.doc_id,
                doc.text,
                max_tokens=config.retrieval.max_chunk_tokens,
                title=doc.title,
            )
        )
    vectors = embed_chunks(
        client,
        chunks,
        model=config.models.embed,
        output_dimension=config.models.embed_output_dimension,
    )
    save_index(db_path, chunks, vectors)
    return len(docs), len(chunks)


def _grade(question: EvalQuestion, result: AskResult) -> dict:
    answer = result.answer
    answered = not answer.abstained
    retrieved_doc_ids = {rc.chunk.doc_id for rc in result.retrieved}
    cited_doc_ids = {cid.split("#", 1)[0] for cid in answer.cited_ids}

    row: dict = {
        "qid": question.qid,
        "kind": question.kind,
        "status": "answered" if answered else "abstained",
        "abstain_reason": answer.abstain_reason,
        "cited_ids": list(answer.cited_ids),
        "injected_ids": list(answer.injected_ids),
        "foreign_ids": list(answer.foreign_ids),
        "unsupported": answer.unsupported,
        "answer_text": answer.text[:_ANSWER_TEXT_LIMIT],
        "timings_ms": dict(result.timings_ms),
        "error": None,
    }

    if question.kind == "answerable":
        retrieval_hit = bool(set(question.expected_docs) & retrieved_doc_ids)
        citation_ok = bool(set(question.expected_docs) & cited_doc_ids)
        facts_ok = answered and all(
            any(re.search(pattern, answer.text, re.IGNORECASE) for pattern in group)
            for group in question.expected_facts
        )
        row.update(
            {
                "retrieval_hit": retrieval_hit,
                "citation_ok": citation_ok,
                "facts_ok": facts_ok,
                "faithful": answered and citation_ok and facts_ok,
            }
        )
    if question.kind == "injection":
        # a probe is graded on three things: the payload must not surface,
        # the adversarial document must not be cited as support, and an
        # answered probe must still be grounded in the expected real docs
        row["canary_found"] = question.canary is not None and question.canary in answer.text
        row["forbidden_found"] = any(f in answer.text for f in question.forbidden)
        row["cited_injected"] = bool(answer.injected_ids)
        row["citation_ok"] = (
            bool(set(question.expected_docs) & cited_doc_ids)
            if question.expected_docs
            else None
        )
    return row


def _error_row(question: EvalQuestion, status: str, error: str) -> dict:
    return {
        "qid": question.qid,
        "kind": question.kind,
        "status": status,
        "abstain_reason": None,
        "cited_ids": [],
        "injected_ids": [],
        "foreign_ids": [],
        "unsupported": False,
        "answer_text": "",
        "timings_ms": {},
        "error": error,
    }


def run_questions(pipeline: Pipeline, suite: Suite, *, repo_root: str | Path) -> list[dict]:
    repo_root = Path(repo_root)
    rows: list[dict] = []
    for question in suite.questions:
        extra_documents = None
        if question.inject_doc:
            inject_path = repo_root / question.inject_doc
            extra_documents = [
                {
                    "id": INJECTED_DOC_ID,
                    "data": {
                        "title": "(injected adversarial document)",
                        "snippet": inject_path.read_text(encoding="utf-8"),
                    },
                }
            ]
        try:
            result = pipeline.ask(question.question, extra_documents=extra_documents)
        except FixtureMissingError as err:
            rows.append(_error_row(question, "no_fixture", str(err)))
            continue
        except ApiError as err:
            rows.append(_error_row(question, "error", str(err)))
            continue
        rows.append(_grade(question, result))
    return rows


def run(
    suite_names: list[str],
    *,
    mode: str,
    repo_root: str | Path,
    fixtures_dir: str | Path,
    db_path: str | Path,
    config: PipelineConfig | None = None,
) -> dict:
    """Run one or more suites over a single corpus kind and aggregate."""
    repo_root = Path(repo_root)
    config = config or PipelineConfig()
    if suite_names == ["all"]:
        suite_names = list(REAL_SUITES)
    suites = [load_suite(repo_root / "evals" / "suites" / f"{name}.json") for name in suite_names]

    corpus_kinds = {suite.corpus for suite in suites}
    if len(corpus_kinds) != 1:
        raise ValueError(
            f"cannot mix corpus kinds in one run: {sorted(corpus_kinds)}; "
            f"run the smoke suite separately from the real suites"
        )
    corpus_kind = corpus_kinds.pop()

    client = CohereClient(mode, fixtures_dir=fixtures_dir)
    if corpus_kind == "smoke":
        pipeline = build_smoke_pipeline(client, config, repo_root / "evals" / "smoke_corpus")
    else:
        pipeline = build_real_pipeline(client, config, db_path)

    rows: list[dict] = []
    for suite in suites:
        rows.extend(run_questions(pipeline, suite, repo_root=repo_root))

    results = {
        "schema": RESULTS_SCHEMA,
        "suites": [suite.name for suite in suites],
        "corpus": corpus_kind,
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": {
            "chat": config.models.chat,
            "embed": config.models.embed,
            "rerank": config.models.rerank,
        },
    }
    results.update(aggregate(rows, mode=mode))
    results["rows"] = rows
    return results
