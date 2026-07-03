"""The retrieve, rerank, generate pipeline with per-stage timings.

One question in, one AskResult out. Every stage is timed so the latency
eval can hold each stage to its budget, and the pipeline abstains before
generation when rerank confidence is too low: not answering is cheaper
and safer than answering badly.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

import numpy as np

from .chunker import Chunk
from .client import CohereClient
from .config import PipelineConfig
from .generate import Answer, abstain_answer, generate
from .retrieval import BM25Search, rrf_fuse
from .store import VectorIndex


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # rerank relevance


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: Answer
    retrieved: tuple[RetrievedChunk, ...]
    timings_ms: dict[str, float]
    generated: bool
    mode: str


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000.0, 3)


class Pipeline:
    def __init__(
        self,
        *,
        client: CohereClient,
        index: VectorIndex,
        bm25: BM25Search,
        config: PipelineConfig | None = None,
    ):
        self.client = client
        self.index = index
        self.bm25 = bm25
        self.config = config or PipelineConfig()

    def ask(
        self, question: str, *, extra_documents: Sequence[Mapping] | None = None
    ) -> AskResult:
        cfg = self.config
        timings: dict[str, float] = {}
        overall_start = time.perf_counter()

        with _timed(timings, "embed_query"):
            embedded = self.client.embed(
                [question],
                model=cfg.models.embed,
                input_type="search_query",
                output_dimension=cfg.models.embed_output_dimension,
            )
            query_vec = np.asarray(embedded.embeddings[0], dtype=np.float32)

        with _timed(timings, "dense_search"):
            dense = self.index.search(query_vec, cfg.retrieval.dense_top_k)
        with _timed(timings, "bm25_search"):
            sparse = self.bm25.search(question, cfg.retrieval.bm25_top_k)
        with _timed(timings, "rrf_fuse"):
            fused = rrf_fuse(
                [[cid for cid, _ in dense], [cid for cid, _ in sparse]],
                k=cfg.retrieval.rrf_k,
            )
        candidates = [
            self.index.by_id[cid] for cid, _ in fused[: cfg.retrieval.rerank_pool]
        ]

        if not candidates:
            answer = abstain_answer(
                "no_candidates", "Retrieval returned no candidate chunks."
            )
            return self._finish(question, answer, (), timings, overall_start, generated=False)

        with _timed(timings, "rerank"):
            # "Title: ... Content: ..." formatting per Cohere's reranking
            # best-practices guide (corpus/docs-reranking-best-practices.md)
            hits = self.client.rerank(
                question,
                [f"Title: {c.heading}\nContent: {c.text}" for c in candidates],
                model=cfg.models.rerank,
                top_n=min(cfg.retrieval.rerank_top_n, len(candidates)),
            )
        retrieved = tuple(
            RetrievedChunk(chunk=candidates[h.index], score=h.score) for h in hits
        )

        top_score = retrieved[0].score if retrieved else 0.0
        if top_score < cfg.retrieval.abstain_threshold:
            answer = abstain_answer(
                "low_retrieval_confidence",
                f"Top retrieval relevance {top_score:.2f} is below the "
                f"{cfg.retrieval.abstain_threshold:.2f} threshold.",
            )
            return self._finish(question, answer, retrieved, timings, overall_start, generated=False)

        with _timed(timings, "generate"):
            answer = generate(
                self.client,
                question,
                [rc.chunk for rc in retrieved],
                model=cfg.models.chat,
                citation_mode=cfg.models.citation_mode,
                extra_documents=extra_documents,
            )
        return self._finish(question, answer, retrieved, timings, overall_start, generated=True)

    def _finish(
        self,
        question: str,
        answer: Answer,
        retrieved: tuple[RetrievedChunk, ...],
        timings: dict[str, float],
        overall_start: float,
        *,
        generated: bool,
    ) -> AskResult:
        timings["end_to_end"] = round((time.perf_counter() - overall_start) * 1000.0, 3)
        return AskResult(
            question=question,
            answer=answer,
            retrieved=retrieved,
            timings_ms=timings,
            generated=generated,
            mode=self.client.mode.value,
        )
